"""The real chat model, behind the same port as the fake one.

Satisfies the ChatModel Protocol structurally: nothing here imports it.
Swapping this in is a change in build_chat_model and nowhere else.

The SDK's own retries are turned off. ChatService already owns a retry
budget and a total deadline, and two layers retrying independently would
multiply the wait: three SDK attempts inside three service attempts is
nine calls, and the service's deadline could not account for them.
"""

import logging
from typing import Sequence

from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AsyncOpenAI,
    AuthenticationError,
    InternalServerError,
    NotFoundError,
    PermissionDeniedError,
    RateLimitError,
    omit,
)
from openai.types.shared import ReasoningEffort
from openai.types.chat import (
    ChatCompletion,
    ChatCompletionAssistantMessageParam,
    ChatCompletionMessageParam,
    ChatCompletionSystemMessageParam,
    ChatCompletionUserMessageParam,
)

from tool_manuals_rag.errors import (
    ModelUnavailableError,
    TransientModelError,
    TruncatedAnswerError,
)
from tool_manuals_rag.services.chat_model import Message

logger = logging.getLogger(__name__)

#: Failures that may succeed if the call is made again. Everything else,
#: notably BadRequestError and AuthenticationError, is a mistake in the
#: request or the configuration and is left to propagate on the first try.
RETRYABLE = (RateLimitError, InternalServerError, APITimeoutError, APIConnectionError)

#: Failures that will never succeed by trying again: the key, the project's
#: access, or the model id is wrong. Raised as ModelUnavailableError rather
#: than TransientModelError so ChatService stops instead of retrying three
#: times against a door that is locked.
PERMANENT = (AuthenticationError, PermissionDeniedError, NotFoundError)

#: Cap on the answer length. Answers are two or three sentences by
#: instruction; this is the backstop that bounds what one call can cost.
DEFAULT_MAX_OUTPUT_TOKENS = 600


def _to_param(message: Message) -> ChatCompletionMessageParam:
    """Convert one Message into the SDK's typed message parameter."""
    if message.role == "system":
        return ChatCompletionSystemMessageParam(
            role="system", content=message.content
        )
    if message.role == "assistant":
        return ChatCompletionAssistantMessageParam(
            role="assistant", content=message.content
        )
    return ChatCompletionUserMessageParam(role="user", content=message.content)


class OpenAIChatModel:
    """A chat model served by the OpenAI API."""

    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        timeout_seconds: float,
        max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
        reasoning_effort: ReasoningEffort = None,
        temperature: float | None = None,
    ) -> None:
        self._client = AsyncOpenAI(
            api_key=api_key,
            timeout=timeout_seconds,
            # ChatService retries; see the module docstring.
            max_retries=0,
        )
        self._model = model
        self._max_output_tokens = max_output_tokens
        self._reasoning_effort: ReasoningEffort = reasoning_effort
        self._temperature = temperature

    @property
    def model_id(self) -> str:
        return self._model

    async def complete(self, messages: Sequence[Message], /) -> str:
        try:
            response = await self._client.chat.completions.create(
                model=self._model,
                messages=[_to_param(message) for message in messages],
                max_completion_tokens=self._max_output_tokens,
                # Left out of the request entirely when not configured:
                # `omit` is the SDK's sentinel for "do not send this field",
                # which is not the same as sending null. A model that does
                # not reason rejects the parameter, and the default for one
                # that does is not this adapter's to choose.
                reasoning_effort=self._reasoning_effort or omit,
                # Also omitted rather than sent as null when unset: some
                # reasoning models reject a sampling field outright with a
                # 400 rather than ignoring it.
                temperature=(
                    omit if self._temperature is None else self._temperature
                ),
            )
        except RETRYABLE as exc:
            raise TransientModelError(f"chat call failed: {exc}") from exc
        except PERMANENT as exc:
            logger.error(
                "OpenAI refused the request for model %r with HTTP %s",
                self._model,
                exc.status_code,
            )
            raise ModelUnavailableError(
                f"The chat model {self._model!r} is not available to this key. "
                f"Check which models it can reach with: "
                f"python -m tool_manuals_rag.cli models"
            ) from exc
        except APIStatusError as exc:
            # Some other 4xx, such as a malformed request. Not retryable.
            logger.error(
                "OpenAI rejected the request with HTTP %s: %s",
                exc.status_code,
                exc.message,
            )
            raise ModelUnavailableError(
                f"OpenAI rejected the request with HTTP {exc.status_code}."
            ) from exc

        if not response.choices:
            raise TransientModelError("the model returned no choices")

        choice = response.choices[0]
        self._log_usage(response)

        content: str = choice.message.content or ""
        if choice.finish_reason == "length" or not content.strip():
            # Either the cap cut the answer off mid-sentence, or it was
            # spent before any visible text was produced, which is what
            # happens on a reasoning model with a budget set for prose.
            # Both are the same operator-side problem and neither is worth
            # retrying: the next identical call is cut off in the same place.
            raise TruncatedAnswerError(
                f"The answer was cut off at the {self._max_output_tokens}-token "
                f"output limit (finish_reason={choice.finish_reason}, "
                f"{self._completion_tokens(response)} completion tokens, "
                f"{len(content)} characters of text). Raise "
                f"LLM_MAX_OUTPUT_TOKENS, or lower the reasoning effort."
            )

        return content

    @staticmethod
    def _completion_tokens(response: ChatCompletion) -> int:
        return response.usage.completion_tokens if response.usage else 0

    def _log_usage(self, response: ChatCompletion) -> None:
        """Log what the call cost, truncated or not.

        Logged before the answer is checked, because a truncated call is
        billed exactly like a useful one and a run has to be able to
        account for every token it spent.
        """
        usage = response.usage
        if usage is None:
            return
        details = getattr(usage, "completion_tokens_details", None)
        reasoning = getattr(details, "reasoning_tokens", None)
        logger.info(
            "Chat call to %s: %d prompt + %d completion tokens%s",
            self._model,
            usage.prompt_tokens,
            usage.completion_tokens,
            f" (of which {reasoning} reasoning)" if reasoning else "",
        )
