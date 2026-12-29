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
        max_attempts: int,
        retry_backoff_seconds: float,
    ) -> None:
        """Take the model as a constructor argument.

        The service never builds its own model, so swapping the fake for the
        real one is a change in the wiring, not in this class.
        """
        self._model = model
        self._timeout_seconds = timeout_seconds
        self._max_attempts = max_attempts
        self._retry_backoff_seconds = retry_backoff_seconds

    async def answer(self, question: str) -> str:
        """Return the model's answer to a single question."""
        cleaned = question.strip()
        if not cleaned:
            raise InvalidRequestError("The question must not be empty.")

        messages = [Message(role="user", content=cleaned)]
        return await self._complete_with_retries(messages)

    async def _complete_with_retries(self, messages: Sequence[Message]) -> str:
        """Call the model, retrying only failures that are worth retrying.

        A timeout or a TransientModelError is retried up to max_attempts.
        Any other exception propagates immediately: retrying a malformed
        request or a bug only burns time and money.
        """
        timed_out = False
        last_detail = ""

        for attempt in range(1, self._max_attempts + 1):
            try:
                async with asyncio.timeout(self._timeout_seconds):
                    return await self._model.complete(messages)
            except TimeoutError:
                timed_out = True
                last_detail = f"timed out after {self._timeout_seconds}s"
            except TransientModelError as exc:
                timed_out = False
                last_detail = str(exc)

            logger.warning(
                "Model call failed (attempt %d/%d): %s",
                attempt,
                self._max_attempts,
                last_detail,
            )
            if attempt < self._max_attempts:
                await asyncio.sleep(self._retry_backoff_seconds * attempt)

        if timed_out:
            raise ModelTimeoutError("The model did not answer in time.")
        raise ModelUnavailableError("The model is temporarily unavailable.")
