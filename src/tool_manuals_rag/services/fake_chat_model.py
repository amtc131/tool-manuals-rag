"""A deterministic stand-in for a real chat model.

This is what the API runs on until stage 4 wires OpenAI in. It makes the
whole HTTP path exercisable, in tests and by hand, with no API key and no
cost. Its answers are obviously synthetic so nobody mistakes them for real
model output.
"""

from typing import Sequence

from tool_manuals_rag.services.chat_model import Message


class FakeChatModel:
    """Echoes the last user message back, prefixed so it reads as fake."""

    async def complete(self, messages: Sequence[Message]) -> str:
        last_user_message = next(
            (message for message in reversed(messages) if message.role == "user"),
            None,
        )
        if last_user_message is None:
            return "[fake model] No question was provided."
        return f"[fake model] You asked: {last_user_message.content}"
