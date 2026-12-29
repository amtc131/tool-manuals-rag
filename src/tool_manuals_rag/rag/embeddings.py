"""The port through which the application turns text into vectors.

Like ChatModel, Embeddings is a Protocol with async methods: the query side
runs inside a request, so an implementation must not block the event loop.

`model_id` is part of the port because the index records which model built
it. Vectors from two different models are not comparable, so searching an
index with the wrong one returns confident nonsense rather than an error.
"""

import hashlib
import math
import re
from typing import Protocol, Sequence

_TOKEN = re.compile(r"[a-z0-9]+")


class Embeddings(Protocol):
    """Anything able to turn text into vectors of a fixed size."""

    @property
    def model_id(self) -> str:
        """Identifies the model, and is stored alongside the index."""
        ...

    @property
    def dimensions(self) -> int:
        """Length of every vector this model returns."""
        ...

    async def embed_documents(self, texts: Sequence[str], /) -> list[list[float]]:
        """Embed many texts, in the order given."""
        ...

    async def embed_query(self, text: str, /) -> list[float]:
        """Embed a single search query."""
        ...


class FakeEmbeddings:
    """Deterministic embeddings that need no network and no API key.

    Not a random vector: it is a signed hashing bag of words, the same trick
    a HashingVectorizer uses. Each word lands in a bucket chosen by its hash
    and adds +1 or -1 there, then the vector is L2-normalised. Two texts that
    share words therefore get a genuinely high cosine similarity, so the
    retrieval tests check retrieval and not just plumbing.

    It has no idea what words mean. Synonyms look unrelated to it.
    """

    def __init__(self, dimensions: int = 256) -> None:
        if dimensions <= 0:
            raise ValueError("dimensions must be positive")
        self._dimensions = dimensions

    @property
    def model_id(self) -> str:
        return f"fake-hashing-bow-{self._dimensions}"

    @property
    def dimensions(self) -> int:
        return self._dimensions

    async def embed_documents(self, texts: Sequence[str], /) -> list[list[float]]:
        return [self._vector(text) for text in texts]

    async def embed_query(self, text: str, /) -> list[float]:
        return self._vector(text)

    def _vector(self, text: str) -> list[float]:
        vector = [0.0] * self._dimensions
        for token in _TOKEN.findall(text.lower()):
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            bucket = int.from_bytes(digest[:4], "big") % self._dimensions
            # A sign per token keeps unrelated collisions from always adding
            # up in the same direction.
            vector[bucket] += 1.0 if digest[4] % 2 == 0 else -1.0

        norm = math.sqrt(sum(value * value for value in vector))
        if norm == 0.0:
            # Text with no tokens at all. Return a fixed unit vector rather
            # than zeros, which would turn into NaN once normalised.
            vector[0] = 1.0
            return vector
        return [value / norm for value in vector]
