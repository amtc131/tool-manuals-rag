"""Test doubles for the ChatModel port.

Each one satisfies the Protocol structurally: none of them imports or
subclasses ChatModel. They also count their calls, which is how the retry
tests check that retries happened the expected number of times.
"""

import asyncio
from typing import Sequence

from tool_manuals_rag.errors import TransientModelError
from tool_manuals_rag.services.chat_model import Message


class RecordingChatModel:
    """Always succeeds, and remembers what it was asked."""

    def __init__(self, answer: str = "an answer") -> None:
        self.answer = answer
        self.calls: list[Sequence[Message]] = []

    async def complete(self, messages: Sequence[Message]) -> str:
        self.calls.append(list(messages))
        return self.answer


class FlakyChatModel:
    """Fails with a transient error, then succeeds.

    `failures` is how many calls fail before the first success.
    """

    def __init__(self, failures: int, answer: str = "an answer") -> None:
        self._failures = failures
        self.answer = answer
        self.call_count = 0

    async def complete(self, messages: Sequence[Message]) -> str:
        self.call_count += 1
        if self.call_count <= self._failures:
            raise TransientModelError(f"temporary glitch {self.call_count}")
        return self.answer


class SlowChatModel:
    """Takes far longer than any timeout the tests configure."""

    def __init__(self, delay_seconds: float = 10.0) -> None:
        self._delay_seconds = delay_seconds
        self.call_count = 0

    async def complete(self, messages: Sequence[Message]) -> str:
        self.call_count += 1
        await asyncio.sleep(self._delay_seconds)
        return "too late"


class BrokenChatModel:
    """Fails with an error that must NOT be retried."""

    def __init__(self) -> None:
        self.call_count = 0

    async def complete(self, messages: Sequence[Message]) -> str:
        self.call_count += 1
        raise ValueError("the adapter has a bug")
