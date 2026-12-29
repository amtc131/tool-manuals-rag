"""Tests for the fake embedding model."""

import math

import pytest

from tool_manuals_rag.rag.embeddings import FakeEmbeddings


def _cosine(left: list[float], right: list[float]) -> float:
    return sum(a * b for a, b in zip(left, right, strict=True))


@pytest.mark.anyio
async def test_the_same_text_always_gives_the_same_vector() -> None:
    """Determinism is what lets an index be rebuilt and compared."""
    first = await FakeEmbeddings(dimensions=64).embed_query("clean the chuck")
    second = await FakeEmbeddings(dimensions=64).embed_query("clean the chuck")

    assert first == second


@pytest.mark.anyio
async def test_vectors_are_unit_length() -> None:
    """The index stores inner products, so a unit vector makes it a cosine."""
    vector = await FakeEmbeddings(dimensions=64).embed_query("torque is 62 Nm")

    assert math.isclose(math.sqrt(sum(v * v for v in vector)), 1.0, rel_tol=1e-6)


@pytest.mark.anyio
async def test_the_dimension_count_is_honoured() -> None:
    embeddings = FakeEmbeddings(dimensions=128)

    vector = await embeddings.embed_query("anything")

    assert len(vector) == 128 == embeddings.dimensions


@pytest.mark.anyio
async def test_shared_words_score_higher_than_unrelated_text() -> None:
    """Not a random vector: word overlap has to show up as similarity.

    This is what makes the retrieval tests meaningful rather than a check
    that the plumbing returns something.
    """
    embeddings = FakeEmbeddings(dimensions=512)

    query = await embeddings.embed_query("how often do I clean the chuck")
    related = await embeddings.embed_query("clean the chuck every 50 hours")
    unrelated = await embeddings.embed_query("bolt the grinder to the bench")

    assert _cosine(query, related) > _cosine(query, unrelated)


@pytest.mark.anyio
async def test_embed_documents_keeps_the_input_order() -> None:
    embeddings = FakeEmbeddings(dimensions=32)
    texts = ["first text", "second text", "third text"]

    vectors = await embeddings.embed_documents(texts)

    assert len(vectors) == 3
    for text, vector in zip(texts, vectors, strict=True):
        assert vector == await embeddings.embed_query(text)


@pytest.mark.anyio
async def test_text_with_no_words_still_gives_a_usable_vector() -> None:
    """A zero vector would become NaN once normalised, poisoning the index."""
    vector = await FakeEmbeddings(dimensions=16).embed_query("!!! ???")

    assert all(not math.isnan(value) for value in vector)
    assert math.isclose(math.sqrt(sum(v * v for v in vector)), 1.0, rel_tol=1e-6)


def test_the_model_id_records_the_dimension_count() -> None:
    """Two sizes are two different models as far as an index is concerned."""
    assert FakeEmbeddings(dimensions=64).model_id == "fake-hashing-bow-64"
    assert FakeEmbeddings(dimensions=256).model_id == "fake-hashing-bow-256"


def test_a_non_positive_dimension_count_is_rejected() -> None:
    with pytest.raises(ValueError, match="dimensions must be positive"):
        FakeEmbeddings(dimensions=0)
