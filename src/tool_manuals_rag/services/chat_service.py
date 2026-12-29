"""Answers a user's question by calling a chat model.

Knows nothing about HTTP: it takes a string, returns a string, and raises
domain errors. That is what makes it testable without a web client and
reusable from the agent in stage 5.
"""

import asyncio
import logging
from typing import Sequence

from tool_manuals_rag.errors import (
    InvalidRequestError,
    ModelTimeoutError,
    ModelUnavailableError,
    TransientModelError,
)
from tool_manuals_rag.services.chat_model import ChatModel, Message

logger = logging.getLogger(__name__)


class ChatService:
    """Orchestrates a single question/answer exchange with a chat model."""

    def __init__(
        self,
        model: ChatModel,
        *,
        timeout_seconds: float,
        total_timeout_seconds: float,
        max_attempts: int,
        retry_backoff_seconds: float,
    ) -> None:
        """Take the model as a constructor argument.

        The service never builds its own model, so swapping the fake for the
        real one is a change in the wiring, not in this class.
        """
        self._model = model
        self._timeout_seconds = timeout_seconds
        self._total_timeout_seconds = total_timeout_seconds
        self._max_attempts = max_attempts
        self._retry_backoff_seconds = retry_backoff_seconds

    async def answer(self, question: str) -> str:
        """Return the model's answer to a single question."""
        cleaned = question.strip()
        if not cleaned:
            raise InvalidRequestError("The question must not be empty.")

        messages = [Message(role="user", content=cleaned)]
        return await self._complete_within_budget(messages)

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
