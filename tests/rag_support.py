"""Helpers for building a small, real index in a test.

These build an actual VectorIndex with actual FakeEmbeddings rather than
stubbing the retriever out. Retrieval is the part most likely to be wrong,
so the tests of the service above it run against the real thing.
"""

from dataclasses import dataclass
from typing import Sequence

from tool_manuals_rag.rag.documents import Chunk
from tool_manuals_rag.rag.embeddings import FakeEmbeddings
from tool_manuals_rag.rag.index import VectorIndex
from tool_manuals_rag.rag.retriever import Retriever

DIMENSIONS = 256
MODEL = f"fake-hashing-bow-{DIMENSIONS}"


@dataclass(frozen=True, slots=True)
class Excerpt:
    """A chunk to put in a test index."""

    source: str
    location: str
    text: str


MANUAL_EXCERPTS = (
    Excerpt(
        "drill.md",
        "Drill > Maintenance",
        "Clean the chuck jaws every 50 hours of use. Do not oil the chuck.",
    ),
    Excerpt(
        "drill.md",
        "Drill > Safety",
        "Always remove the battery pack before changing a bit.",
    ),
    Excerpt(
        "grinder.md",
        "Grinder > Safety",
        "Set the tool rest no more than 2 mm from the wheel face.",
    ),
    Excerpt(
        "wrench.pdf",
        "page 3",
        "Grease the anvil every 100 hours of use with lithium complex grease.",
    ),
)


async def build_index(
    excerpts: Sequence[Excerpt] = MANUAL_EXCERPTS,
    *,
    dimensions: int = DIMENSIONS,
) -> VectorIndex:
    """An in-memory index holding exactly these excerpts."""
    embeddings = FakeEmbeddings(dimensions=dimensions)
    index = VectorIndex.empty(
        embedding_model=embeddings.model_id, dimensions=dimensions
    )

    by_source: dict[str, list[Excerpt]] = {}
    for excerpt in excerpts:
        by_source.setdefault(excerpt.source, []).append(excerpt)

    for source, items in by_source.items():
        chunks = [
            Chunk(
                source=source,
                location=item.location,
                ordinal=ordinal,
                text=item.text,
            )
            for ordinal, item in enumerate(items)
        ]
        index.replace_source(
            source,
            sha256=f"hash-of-{source}",
            chunks=chunks,
            vectors=await embeddings.embed_documents([c.text for c in chunks]),
        )
    return index


async def build_retriever(
    excerpts: Sequence[Excerpt] = MANUAL_EXCERPTS,
    *,
    limit: int = 4,
    min_score: float = 0.15,
    dimensions: int = DIMENSIONS,
) -> Retriever:
    """A retriever over a small real index."""
    return Retriever(
        await build_index(excerpts, dimensions=dimensions),
        FakeEmbeddings(dimensions=dimensions),
        limit=limit,
        min_score=min_score,
    )
