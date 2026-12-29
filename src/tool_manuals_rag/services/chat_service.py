"""Answers a question from the manuals, and refuses when it cannot.

The shape of one exchange:

    question -> retrieve excerpts -> no excerpts?  refuse, no model call
                                  -> prompt the model
                                  -> validate what came back, in code
                                  -> answer plus the excerpts it cited

Knows nothing about HTTP: it takes a string, returns an Answer, and raises
domain errors. That is what makes it testable without a web client and
reusable from the agent in stage 5.
"""

import asyncio
import logging
from dataclasses import dataclass, field
from typing import Literal, Sequence

from tool_manuals_rag.agent.prompts import (
    build_language_retry,
    build_messages,
    is_refusal,
    parse_citations,
    refusal_message,
)
from tool_manuals_rag.errors import (
    InvalidRequestError,
    ModelTimeoutError,
    ModelUnavailableError,
    TransientModelError,
    WrongLanguageError,
)
from tool_manuals_rag.language import (
    Language,
    detect_language,
    is_wrong_language,
    written_in,
)
from tool_manuals_rag.rag.documents import Chunk
from tool_manuals_rag.rag.retriever import RetrievedChunk, Retriever
from tool_manuals_rag.services.chat_model import ChatModel, Message

logger = logging.getLogger(__name__)


#: Why an answer was refused. Three different things, which looked
#: identical from outside because they all produce the same text:
#:
#: * no_excerpts      nothing cleared the relevance floor; no model call
#: * model_declined   the model replied with the no-answer sentinel
#: * invalid_citation the model answered but the citations did not check
#:                    out, either because it cited nothing or because it
#:                    cited an excerpt it was never shown
#:
#: Worth separating because they have different causes and different
#: remedies: the first is retrieval, the second is the model reading the
#: excerpts, the third is the model's bookkeeping.
RefusalReason = Literal["no_excerpts", "model_declined", "invalid_citation"]


@dataclass(frozen=True, slots=True)
class Answer:
    """What one question produced."""

    text: str
    #: The excerpts the answer actually cites, in citation order. Empty when
    #: the question was refused.
    citations: list[Chunk] = field(default_factory=list)
    #: False when the answer is the application's refusal rather than
    #: something the model derived from the manuals.
    grounded: bool = True
    #: Set exactly when grounded is False.
    refusal_reason: RefusalReason | None = None


class ChatService:
    """Orchestrates retrieval, the model call, and validating the result."""

    def __init__(
        self,
        model: ChatModel,
        retriever: Retriever,
        *,
        timeout_seconds: float,
        total_timeout_seconds: float,
        max_attempts: int,
        retry_backoff_seconds: float,
    ) -> None:
        """Take the model and the retriever as constructor arguments.

        The service builds neither, so swapping a fake for the real one is a
        change in the wiring and not in this class.
        """
        self._model = model
        self._retriever = retriever
        self._timeout_seconds = timeout_seconds
        self._total_timeout_seconds = total_timeout_seconds
        self._max_attempts = max_attempts
        self._retry_backoff_seconds = retry_backoff_seconds

    async def answer(self, question: str) -> Answer:
        """Answer one question from the manuals, or say that it cannot."""
        cleaned = question.strip()
        if not cleaned:
            raise InvalidRequestError("The question must not be empty.")

        language = detect_language(cleaned)
        retrieved = await self._retriever.retrieve(cleaned)

        if not retrieved:
            # Nothing cleared the relevance floor. Refuse without paying for
            # a model call: there would be nothing to put in the prompt.
            logger.info("Refusing %r: no excerpt was relevant enough", cleaned)
            return Answer(
                text=refusal_message(language),
                grounded=False,
                refusal_reason="no_excerpts",
            )

        # One deadline for the whole exchange, taken before the first call,
        # so that the language retry below cannot double the time budget.
        deadline = asyncio.get_running_loop().time() + self._total_timeout_seconds

        messages = build_messages(cleaned, retrieved, language)
        raw = await self._complete_within_budget(messages, deadline)
        answer = self._validate(raw, retrieved, language)

        if self._is_wrong_language(answer, language):
            answer = await self._retry_in(
                language, messages, raw, retrieved, deadline
            )
        return answer

    # -- the language of the answer -------------------------------------

    @staticmethod
    def _is_wrong_language(answer: Answer, language: Language) -> bool:
        """Whether a real answer came back in the wrong language.

        Only a grounded answer is checked. The refusal is written by this
        application, in the language it was asked for, so checking it would
        only ever test this code against itself.

        "Clearly wrong", not "not provably right": a retry costs a call and
        a second wrong reading costs the client a 502, so an answer the
        heuristic cannot read either way is left as it is.
        """
        return answer.grounded and is_wrong_language(answer.text, language)

    async def _retry_in(
        self,
        language: Language,
        messages: Sequence[Message],
        previous: str,
        retrieved: Sequence[RetrievedChunk],
        deadline: float,
    ) -> Answer:
        """Ask once more, having shown the model its wrong-language answer.

        Once, not until it works: a model that gets it wrong twice when
        told the language outright and then told it got it wrong is not
        going to get it right on the third try, and every attempt is paid
        for.
        """
        logger.warning(
            "Answer came back in %s, not %s; retrying once",
            "a script this application cannot read"
            if written_in(previous) == "other"
            else written_in(previous),
            language,
        )
        raw = await self._complete_within_budget(
            build_language_retry(messages, previous, language), deadline
        )
        answer = self._validate(raw, retrieved, language)

        if self._is_wrong_language(answer, language):
            logger.error(
                "Answer came back in the wrong language twice; giving up"
            )
            raise WrongLanguageError(
                f"The model did not answer in {language} even after being "
                f"asked again."
            )
        return answer

    # -- validating the model's answer ----------------------------------

    def _validate(
        self, raw: str, retrieved: Sequence[RetrievedChunk], language: Language
    ) -> Answer:
        """Decide in code whether the answer may be returned as grounded.

        Three ways an answer is rejected, all checked here rather than
        trusted to the model:

        * it emitted the no-answer sentinel;
        * it cited nothing, so no claim is traceable to an excerpt;
        * it cited a number that was never shown to it, which means at least
          part of the answer is attributed to something that does not exist.

        A rejected answer becomes the refusal. Returning it with the bad
        citation stripped would leave the rest of the text, which was
        produced by the same confused call, looking trustworthy.
        """


        def refusal(reason: RefusalReason) -> Answer:
            return Answer(
                text=refusal_message(language),
                grounded=False,
                refusal_reason=reason,
            )

        if is_refusal(raw):
            logger.info("Model reported that the excerpts do not answer it")
            return refusal("model_declined")

        cited = parse_citations(raw)
        if not cited:
            logger.warning("Rejecting an answer that cites nothing: %r", raw[:200])
            return refusal("invalid_citation")

        allowed = range(1, len(retrieved) + 1)
        invalid = sorted({number for number in cited if number not in allowed})
        if invalid:
            logger.warning(
                "Rejecting an answer citing excerpts %s, which were never "
                "shown (only 1..%d were): %r",
                invalid,
                len(retrieved),
                raw[:200],
            )
            return refusal("invalid_citation")

        # Keep citation order, drop repeats.
        seen: dict[int, None] = {}
        for number in cited:
            seen.setdefault(number, None)
        return Answer(
            text=raw,
            citations=[retrieved[number - 1].chunk for number in seen],
            grounded=True,
        )

    # -- calling the model ----------------------------------------------

    async def _complete_within_budget(
        self, messages: Sequence[Message], deadline: float
    ) -> str:
        """Call the model, retrying, without ever exceeding the total budget.

        Two limits apply: each attempt gets at most timeout_seconds, and the
        whole exchange gets at most total_timeout_seconds. The deadline is
        passed in, not computed here, because one question can need two
        exchanges - the language retry - and a deadline computed per call
        would give each of them the full budget.

        It is an explicit monotonic deadline rather than an outer
        asyncio.timeout wrapped around the loop: a nested timeout can have
        its CancelledError swallowed by the inner one, which would silently
        drop the total cap. Every wait below is clamped to whatever time is
        left.

        Retries cover only what is worth retrying: a timeout or a
        TransientModelError. Any other exception propagates on the first
        attempt, because retrying a malformed request or a bug only burns
        time and money.
        """
        loop = asyncio.get_running_loop()

        out_of_time = False
        last_detail = ""

        for attempt in range(1, self._max_attempts + 1):
            remaining = deadline - loop.time()
            if remaining <= 0:
                out_of_time = True
                last_detail = (
                    f"total budget of {self._total_timeout_seconds}s exhausted "
                    f"before attempt {attempt}"
                )
                break

            attempt_timeout = min(self._timeout_seconds, remaining)
            try:
                async with asyncio.timeout(attempt_timeout):
                    return await self._model.complete(messages)
            except TimeoutError:
                out_of_time = True
                last_detail = f"attempt timed out after {attempt_timeout:.3f}s"
            except TransientModelError as exc:
                out_of_time = False
                last_detail = str(exc)

            logger.warning(
                "Model call failed (attempt %d/%d): %s",
                attempt,
                self._max_attempts,
                last_detail,
            )

            if attempt < self._max_attempts:
                backoff = self._retry_backoff_seconds * attempt
                if backoff >= deadline - loop.time():
                    out_of_time = True
                    last_detail = "no time left to back off and retry"
                    break
                await asyncio.sleep(backoff)

        logger.warning("Giving up on the model call: %s", last_detail)
        if out_of_time:
            raise ModelTimeoutError("The model did not answer in time.")
        raise ModelUnavailableError("The model is temporarily unavailable.")
