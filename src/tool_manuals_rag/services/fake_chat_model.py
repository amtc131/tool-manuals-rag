"""A deterministic stand-in for a real chat model.

This is what the API runs on when EMBEDDING_BACKEND is "fake". It makes the
whole path exercisable, in tests and by hand, with no API key and no cost.

It does not reason. What it does is take part in the protocol correctly: it
reads the excerpts out of the prompt, quotes the first one, and cites it as
[1]. That is enough to exercise retrieval, citation validation and the
shape of the response, and its answers are prefixed so nobody mistakes them
for real model output.

Reading the prompt back means this fake knows the excerpt format, which is
a coupling a real adapter does not have. That is the point of a fake: it
stands in for the one component that cannot be run for free.
"""

import re
from typing import Sequence

from tool_manuals_rag.services.chat_model import Message

#: Matches the body of the first excerpt in the rendered prompt.
# The header cannot be matched with [^>]*: a heading path contains ">",
# as in "Drill > Maintenance". It is bounded by the end of the line.
_FIRST_EXCERPT = re.compile(
    r"<<<EXCERPT 1 \|[^\n]*\n(?P<body>.*?)\n<<<EXCERPT 1 END>>>",
    re.DOTALL,
)

PREFIX = "[fake model]"


class FakeChatModel:
    """Quotes the first excerpt it is given and cites it."""

    @property
    def model_id(self) -> str:
        """Named so that no report can be mistaken for a real model's."""
        return "fake-first-excerpt"

    async def complete(self, messages: Sequence[Message], /) -> str:
        prompt = "\n".join(
            message.content for message in messages if message.role == "user"
        )

        match = _FIRST_EXCERPT.search(prompt)
        if match is None:
            # No excerpts in the prompt at all. Saying so is better than
            # making something up, and it is also what a real model is
            # instructed to do.
            return f"{PREFIX} NO_ANSWER"

        quoted = " ".join(match.group("body").split())
        if len(quoted) > 300:
            quoted = quoted[:300].rstrip() + "..."
        return f"{PREFIX} According to the manual: {quoted} [1]"
