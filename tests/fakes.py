"""Test doubles for the ChatModel and Embeddings ports.

Each one satisfies its Protocol structurally: none of them imports or
subclasses the port. They also count their calls, which is how the retry
and ingestion tests check that work happened the expected number of times.

Every one of them carries a model_id, because the port has one. That is the
checker earning its keep: adding model_id to ChatModel broke these doubles
at type-check time, which is exactly where a port change should be felt.
"""

import asyncio
from typing import Sequence

from tool_manuals_rag.errors import TransientModelError
from tool_manuals_rag.rag.embeddings import FakeEmbeddings
from tool_manuals_rag.services.chat_model import Message


class RecordingChatModel:
    """Always succeeds, and remembers what it was asked."""

    def __init__(self, answer: str = "an answer") -> None:
        self.answer = answer
        self.calls: list[Sequence[Message]] = []

    @property
    def model_id(self) -> str:
        return "test-recording"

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

    @property
    def model_id(self) -> str:
        return "test-flaky"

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

    @property
    def model_id(self) -> str:
        return "test-slow"

    async def complete(self, messages: Sequence[Message]) -> str:
        self.call_count += 1
        await asyncio.sleep(self._delay_seconds)
        return "too late"


class BrokenChatModel:
    """Fails with an error that must NOT be retried."""

    def __init__(self) -> None:
        self.call_count = 0

    @property
    def model_id(self) -> str:
        return "test-broken"

    async def complete(self, messages: Sequence[Message]) -> str:
        self.call_count += 1
        raise ValueError("the adapter has a bug")


class CountingEmbeddings:
    """FakeEmbeddings that records how much work it was asked to do.

    The ingestion tests use the counters to prove that an unchanged manual
    costs nothing: with a real model every embedded text is money.
    """

    def __init__(self, dimensions: int = 32) -> None:
        self._inner = FakeEmbeddings(dimensions=dimensions)
        self.embedded_texts: list[str] = []
        self.query_count = 0

    @property
    def model_id(self) -> str:
        return self._inner.model_id

    @property
    def dimensions(self) -> int:
        return self._inner.dimensions

    async def embed_documents(self, texts: Sequence[str], /) -> list[list[float]]:
        self.embedded_texts.extend(texts)
        return await self._inner.embed_documents(texts)

    async def embed_query(self, text: str, /) -> list[float]:
        self.query_count += 1
        return await self._inner.embed_query(text)


class ScriptedChatModel:
    """Returns whatever the test tells it to, and records the prompt.

    This is how the citation-validation tests put a specific answer in front
    of ChatService: a well-cited one, an uncited one, or one citing an
    excerpt that was never shown.
    """

    def __init__(self, *answers: str) -> None:
        if not answers:
            raise ValueError("give at least one answer")
        self._answers = list(answers)
        self.prompts: list[list[Message]] = []
        self.call_count = 0

    @property
    def model_id(self) -> str:
        return "test-scripted"

    @property
    def last_prompt(self) -> str:
        """Every message of the most recent call, joined."""
        return "\n".join(message.content for message in self.prompts[-1])

    async def complete(self, messages: Sequence[Message], /) -> str:
        self.prompts.append(list(messages))
        self.call_count += 1
        # The last answer repeats, so a retry test does not run out.
        index = min(self.call_count - 1, len(self._answers) - 1)
        return self._answers[index]
