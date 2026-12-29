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
from typing import Sequence

from tool_manuals_rag.agent.prompts import (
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
)
from tool_manuals_rag.language import Language, detect_language
from tool_manuals_rag.rag.documents import Chunk
from tool_manuals_rag.rag.retriever import RetrievedChunk, Retriever
from tool_manuals_rag.services.chat_model import ChatModel, Message

logger = logging.getLogger(__name__)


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
            return Answer(text=refusal_message(language), grounded=False)

        raw = await self._complete_within_budget(build_messages(cleaned, retrieved))
        return self._validate(raw, retrieved, language)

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
        refusal = Answer(text=refusal_message(language), grounded=False)

        if is_refusal(raw):
            logger.info("Model reported that the excerpts do not answer it")
            return refusal

        cited = parse_citations(raw)
        if not cited:
            logger.warning("Rejecting an answer that cites nothing: %r", raw[:200])
            return refusal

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
            return refusal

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

    async def _complete_within_budget(self, messages: Sequence[Message]) -> str:
        """Call the model, retrying, without ever exceeding the total budget.

        Two limits apply: each attempt gets at most timeout_seconds, and the
        whole exchange gets at most total_timeout_seconds. The budget is kept
        as an explicit monotonic deadline rather than an outer asyncio.timeout
        wrapped around the loop: a nested timeout can have its CancelledError
        swallowed by the inner one, which would silently drop the total cap.
        Every wait below is clamped to whatever time is left.

        Retries cover only what is worth retrying: a timeout or a
        TransientModelError. Any other exception propagates on the first
        attempt, because retrying a malformed request or a bug only burns
        time and money.
        """
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self._total_timeout_seconds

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
