"""The port through which the application talks to a chat model.

ChatModel is a Protocol, not a base class: an implementation satisfies it by
having a matching `complete` method, without importing or subclassing
anything from here. That keeps the real OpenAI adapter and the fake used in
tests interchangeable from the service's point of view.

`complete` is async on purpose. Every implementation is responsible for not
blocking the event loop: an adapter over an async SDK awaits it directly, and
one forced to wrap a blocking SDK must push that call to a worker thread
(asyncio.to_thread) rather than calling it inline.
"""

from dataclasses import dataclass
from typing import Literal, Protocol, Sequence

Role = Literal["system", "user", "assistant"]


@dataclass(frozen=True, slots=True)
class Message:
    """One turn of a conversation, in the shape every chat API expects."""

    role: Role
    content: str


class ChatModel(Protocol):
    """Anything able to turn a list of messages into an answer."""

    @property
    def model_id(self) -> str:
        """Identifies the model, for logs and for evaluation reports.

        Part of the port for the same reason it is part of Embeddings: a
        saved report of what the application answered is worth nothing
        without the name of the model that answered, since the next model
        answers differently. Unlike the embedding model id, this one is not
        written into the index: changing the chat model does not invalidate
        any stored vector.
        """
        ...

    async def complete(self, messages: Sequence[Message], /) -> str:
        """Return the model's answer.

        Implementations raise TransientModelError for failures that may
        succeed on a retry, and let anything else propagate untouched.

        The parameter is positional-only (note the `/`). mypy does not
        report an implementation that renames it, so without this an
        implementation using a different name would look compatible and
        would then break any caller that passed the argument by keyword.
        Positional-only makes the name irrelevant by contract instead of
        relying on the checker to catch the mismatch.
        """
        ...
