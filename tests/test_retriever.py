"""Tests for retrieval and the relevance floor."""

import pytest

from tests.rag_support import Excerpt, build_retriever


@pytest.mark.anyio
async def test_the_most_relevant_excerpt_comes_first() -> None:
    retriever = await build_retriever()

    results = await retriever.retrieve("how often do I clean the chuck")

    assert results
    assert "Maintenance" in results[0].chunk.location
    assert results[0].chunk.source == "drill.md"


@pytest.mark.anyio
async def test_results_are_ordered_by_score() -> None:
    retriever = await build_retriever(min_score=-1.0)

    results = await retriever.retrieve("grease the anvil")

    scores = [item.score for item in results]
    assert scores == sorted(scores, reverse=True)


@pytest.mark.anyio
async def test_the_limit_is_respected() -> None:
    retriever = await build_retriever(limit=2, min_score=-1.0)

    assert len(await retriever.retrieve("chuck")) == 2


@pytest.mark.anyio
async def test_everything_below_the_floor_is_dropped() -> None:
    """A vector index always returns its nearest neighbours, however far.

    Without the floor, a question about baking would come back with the
    chuck maintenance section as its "closest" match.
    """
    without_floor = await build_retriever(min_score=-1.0)
    with_floor = await build_retriever(min_score=0.95)

    question = "how do I bake sourdough bread at home"
    assert await without_floor.retrieve(question)  # neighbours exist
    assert await with_floor.retrieve(question) == []  # none are relevant


@pytest.mark.anyio
async def test_a_floor_of_zero_still_filters_unrelated_text() -> None:
    """Signed hashing can give an unrelated excerpt a negative score."""
    retriever = await build_retriever(min_score=0.0)

    results = await retriever.retrieve("sourdough bread baking oven")

    assert all(item.score >= 0.0 for item in results)


@pytest.mark.anyio
async def test_an_empty_index_returns_nothing() -> None:
    retriever = await build_retriever([])

    assert await retriever.retrieve("anything at all") == []


@pytest.mark.anyio
async def test_each_result_carries_its_citation_metadata() -> None:
    retriever = await build_retriever(
        [Excerpt("wrench.pdf", "page 3", "Grease the anvil every 100 hours.")],
        min_score=-1.0,
    )

    (result,) = await retriever.retrieve("grease the anvil")

    assert result.chunk.citation == "wrench.pdf (page 3)"
