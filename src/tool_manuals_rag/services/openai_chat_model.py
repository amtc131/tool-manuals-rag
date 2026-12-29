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
)
from openai.types.chat import (
    ChatCompletionAssistantMessageParam,
    ChatCompletionMessageParam,
    ChatCompletionSystemMessageParam,
    ChatCompletionUserMessageParam,
)

from tool_manuals_rag.errors import ModelUnavailableError, TransientModelError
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
    ) -> None:
        self._client = AsyncOpenAI(
            api_key=api_key,
            timeout=timeout_seconds,
            # ChatService retries; see the module docstring.
            max_retries=0,
        )
        self._model = model
        self._max_output_tokens = max_output_tokens

    async def complete(self, messages: Sequence[Message], /) -> str:
        try:
            response = await self._client.chat.completions.create(
                model=self._model,
                messages=[_to_param(message) for message in messages],
                max_completion_tokens=self._max_output_tokens,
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

        content = response.choices[0].message.content
        if content is None:
            # Happens when the answer was cut off before any text, or was
            # filtered. Retrying is reasonable; inventing text is not.
            raise TransientModelError(
                f"the model returned no content "
                f"(finish_reason={response.choices[0].finish_reason})"
            )

        if response.usage is not None:
            logger.info(
                "Chat call to %s: %d prompt + %d completion tokens",
                self._model,
                response.usage.prompt_tokens,
                response.usage.completion_tokens,
            )
        return content
