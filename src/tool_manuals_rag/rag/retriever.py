"""Finding the manual excerpts that might answer a question.

The relevance floor matters more than it looks. A vector index always
returns its nearest neighbours, however far away they are: ask about
cooking and it will happily hand back the chuck maintenance section as the
"closest" match. Dropping everything below min_score is what turns "the
nearest chunks" into "the chunks that might actually be relevant", and it
is what lets the service refuse without paying for a model call.
"""

import logging
from dataclasses import dataclass

from tool_manuals_rag.rag.documents import Chunk
from tool_manuals_rag.rag.embeddings import Embeddings
from tool_manuals_rag.rag.index import VectorIndex

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class RetrievedChunk:
    """A chunk and how close it was to the question."""

    chunk: Chunk
    score: float


class Retriever:
    """Turns a question into the excerpts worth showing the model."""

    def __init__(
        self,
        index: VectorIndex,
        embeddings: Embeddings,
        *,
        limit: int,
        min_score: float,
    ) -> None:
        self._index = index
        self._embeddings = embeddings
        self._limit = limit
        self._min_score = min_score

    @property
    def min_score(self) -> float:
        return self._min_score

    async def retrieve(self, question: str) -> list[RetrievedChunk]:
        """Return the relevant excerpts, best first, possibly none.

        An empty list is a normal outcome, not an error: it means nothing in
        the manuals came close enough to be worth quoting.
        """
        vector = await self._embeddings.embed_query(question)
        hits = self._index.search(vector, limit=self._limit)

        kept = [
            RetrievedChunk(chunk=chunk, score=score)
            for chunk, score in hits
            if score >= self._min_score
        ]

        if not kept:
            best = f"{hits[0][1]:.4f}" if hits else "none"
            logger.info(
                "Nothing above the %.4f floor for %r (best was %s)",
                self._min_score,
                question,
                best,
            )
        return kept


def citations_of(retrieved: list[RetrievedChunk]) -> list[Chunk]:
    """The chunks, without their scores."""
    return [item.chunk for item in retrieved]
