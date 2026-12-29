"""Tests for the FAISS index and the manifest that gates loading it."""

import json
from pathlib import Path

import pytest

from tool_manuals_rag.errors import IndexNotFoundError, IndexUnavailableError
from tool_manuals_rag.rag.documents import Chunk
from tool_manuals_rag.rag.embeddings import FakeEmbeddings
from tool_manuals_rag.rag.index import (
    CHUNKS_FILE,
    MANIFEST_FILE,
    VECTORS_FILE,
    VectorIndex,
)

DIMENSIONS = 64
MODEL = f"fake-hashing-bow-{DIMENSIONS}"


def _chunk(ordinal: int, text: str, source: str = "drill.md") -> Chunk:
    return Chunk(source=source, location="Safety", ordinal=ordinal, text=text)


async def _vectors(texts: list[str]) -> list[list[float]]:
    return await FakeEmbeddings(dimensions=DIMENSIONS).embed_documents(texts)


async def _index_with(
    source: str, texts: list[str], *, sha256: str = "hash-1"
) -> VectorIndex:
    index = VectorIndex.empty(embedding_model=MODEL, dimensions=DIMENSIONS)
    chunks = [_chunk(n, text, source) for n, text in enumerate(texts)]
    index.replace_source(
        source, sha256=sha256, chunks=chunks, vectors=await _vectors(texts)
    )
    return index


# -- persistence --------------------------------------------------------


@pytest.mark.anyio
async def test_save_writes_the_three_files(tmp_path: Path) -> None:
    index = await _index_with("drill.md", ["clean the chuck"])

    index.save(tmp_path)

    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(
        [VECTORS_FILE, MANIFEST_FILE, CHUNKS_FILE]
    )


@pytest.mark.anyio
async def test_a_saved_index_round_trips(tmp_path: Path) -> None:
    original = await _index_with("drill.md", ["clean the chuck", "unplug first"])
    original.save(tmp_path)

    loaded = VectorIndex.load(
        tmp_path, embedding_model=MODEL, dimensions=DIMENSIONS
    )

    assert loaded.chunk_count == 2
    assert loaded.sources == ["drill.md"]
    assert loaded.hash_of("drill.md") == "hash-1"
    assert [c.text for c in loaded.chunks_of("drill.md")] == [
        "clean the chuck",
        "unplug first",
    ]


@pytest.mark.anyio
async def test_nothing_is_pickled(tmp_path: Path) -> None:
    """The payload has to stay readable JSON, not a pickle.

    LangChain's FAISS wrapper persists its docstore as a pickle, which is
    why its loader needs allow_dangerous_deserialization=True. This index
    must never acquire that shape.
    """
    index = await _index_with("drill.md", ["clean the chuck"])
    index.save(tmp_path)

    assert not list(tmp_path.glob("*.pkl"))
    json.loads((tmp_path / MANIFEST_FILE).read_text(encoding="utf-8"))
    json.loads((tmp_path / CHUNKS_FILE).read_text(encoding="utf-8"))


# -- refusing to load what we did not write -----------------------------


def test_loading_an_empty_directory_says_there_is_no_index(tmp_path: Path) -> None:
    with pytest.raises(IndexNotFoundError, match="Run the ingest command"):
        VectorIndex.load(tmp_path, embedding_model=MODEL, dimensions=DIMENSIONS)


@pytest.mark.anyio
@pytest.mark.parametrize("missing", [VECTORS_FILE, CHUNKS_FILE])
async def test_an_incomplete_index_is_refused(tmp_path: Path, missing: str) -> None:
    index = await _index_with("drill.md", ["clean the chuck"])
    index.save(tmp_path)
    (tmp_path / missing).unlink()

    with pytest.raises(IndexUnavailableError, match="incomplete"):
        VectorIndex.load(tmp_path, embedding_model=MODEL, dimensions=DIMENSIONS)


@pytest.mark.anyio
async def test_a_foreign_manifest_is_refused(tmp_path: Path) -> None:
    """A manifest from some other tool must not be loaded."""
    index = await _index_with("drill.md", ["clean the chuck"])
    index.save(tmp_path)
    (tmp_path / MANIFEST_FILE).write_text(
        json.dumps({"format": "some-other-vector-store", "dimensions": DIMENSIONS}),
        encoding="utf-8",
    )

    with pytest.raises(
        IndexUnavailableError, match="not an index written by this application"
    ):
        VectorIndex.load(tmp_path, embedding_model=MODEL, dimensions=DIMENSIONS)


@pytest.mark.anyio
async def test_a_future_format_version_is_refused(tmp_path: Path) -> None:
    index = await _index_with("drill.md", ["clean the chuck"])
    index.save(tmp_path)
    manifest_path = tmp_path / MANIFEST_FILE
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["format_version"] = 2
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(IndexUnavailableError):
        VectorIndex.load(tmp_path, embedding_model=MODEL, dimensions=DIMENSIONS)


@pytest.mark.anyio
async def test_a_different_embedding_model_is_refused(tmp_path: Path) -> None:
    """Vectors from two models are not comparable, so this is not loadable."""
    index = await _index_with("drill.md", ["clean the chuck"])
    index.save(tmp_path)

    with pytest.raises(IndexUnavailableError, match="not comparable"):
        VectorIndex.load(
            tmp_path,
            embedding_model="text-embedding-3-small",
            dimensions=DIMENSIONS,
        )


@pytest.mark.anyio
async def test_a_different_dimension_count_is_refused(tmp_path: Path) -> None:
    index = await _index_with("drill.md", ["clean the chuck"])
    index.save(tmp_path)

    with pytest.raises(IndexUnavailableError, match="dimensional vectors"):
        VectorIndex.load(tmp_path, embedding_model=MODEL, dimensions=DIMENSIONS * 2)


@pytest.mark.anyio
async def test_corrupt_chunks_json_is_refused(tmp_path: Path) -> None:
    index = await _index_with("drill.md", ["clean the chuck"])
    index.save(tmp_path)
    (tmp_path / CHUNKS_FILE).write_text(
        json.dumps({"0": {"unexpected": "shape"}}), encoding="utf-8"
    )

    with pytest.raises(IndexUnavailableError, match="not in the format"):
        VectorIndex.load(tmp_path, embedding_model=MODEL, dimensions=DIMENSIONS)


# -- updating without duplicating ---------------------------------------


@pytest.mark.anyio
async def test_replacing_a_source_drops_its_previous_chunks() -> None:
    """Re-ingesting a changed manual must not leave the old text behind."""
    index = await _index_with("drill.md", ["old first", "old second", "old third"])
    assert index.chunk_count == 3

    new_texts = ["new first", "new second"]
    index.replace_source(
        "drill.md",
        sha256="hash-2",
        chunks=[_chunk(n, t) for n, t in enumerate(new_texts)],
        vectors=await _vectors(new_texts),
    )

    assert index.chunk_count == 2
    assert [c.text for c in index.chunks_of("drill.md")] == new_texts
    assert index.hash_of("drill.md") == "hash-2"


@pytest.mark.anyio
async def test_the_old_text_is_no_longer_searchable_after_a_replace() -> None:
    """Dropping the payload is not enough; the vectors must go too."""
    index = await _index_with("drill.md", ["tungsten carbide burr"])
    index.replace_source(
        "drill.md",
        sha256="hash-2",
        chunks=[_chunk(0, "lithium complex grease")],
        vectors=await _vectors(["lithium complex grease"]),
    )

    query = await FakeEmbeddings(dimensions=DIMENSIONS).embed_query(
        "tungsten carbide burr"
    )
    results = index.search(query, limit=10)

    assert [chunk.text for chunk, _ in results] == ["lithium complex grease"]


@pytest.mark.anyio
async def test_replacing_one_source_leaves_the_others_alone() -> None:
    index = await _index_with("drill.md", ["drill text"])
    index.replace_source(
        "grinder.md",
        sha256="hash-g",
        chunks=[_chunk(0, "grinder text", source="grinder.md")],
        vectors=await _vectors(["grinder text"]),
    )

    index.replace_source(
        "drill.md",
        sha256="hash-2",
        chunks=[_chunk(0, "new drill text")],
        vectors=await _vectors(["new drill text"]),
    )

    assert index.sources == ["drill.md", "grinder.md"]
    assert [c.text for c in index.chunks_of("grinder.md")] == ["grinder text"]


@pytest.mark.anyio
async def test_removing_a_source_removes_only_that_source() -> None:
    index = await _index_with("drill.md", ["drill text"])
    index.replace_source(
        "grinder.md",
        sha256="hash-g",
        chunks=[_chunk(0, "grinder text", source="grinder.md")],
        vectors=await _vectors(["grinder text"]),
    )

    removed = index.remove_source("drill.md")

    assert removed == 1
    assert index.sources == ["grinder.md"]
    assert index.chunk_count == 1
    assert index.hash_of("drill.md") is None


def test_removing_an_unknown_source_is_a_no_op() -> None:
    index = VectorIndex.empty(embedding_model=MODEL, dimensions=DIMENSIONS)

    assert index.remove_source("never-seen.md") == 0


# -- search -------------------------------------------------------------


@pytest.mark.anyio
async def test_search_returns_the_closest_chunk_first() -> None:
    texts = [
        "Clean the chuck jaws every 50 hours of use.",
        "Bolt the grinder to the bench before switching it on.",
        "Grease the anvil every 100 hours with lithium complex grease.",
    ]
    index = await _index_with("manual.md", texts)
    query = await FakeEmbeddings(dimensions=DIMENSIONS).embed_query(
        "how often do I clean the chuck"
    )

    results = index.search(query, limit=3)

    assert results[0][0].text == texts[0]
    assert results[0][1] >= results[1][1] >= results[2][1]


@pytest.mark.anyio
async def test_search_respects_the_limit() -> None:
    index = await _index_with("m.md", ["one", "two", "three", "four"])
    query = await FakeEmbeddings(dimensions=DIMENSIONS).embed_query("one")

    assert len(index.search(query, limit=2)) == 2


@pytest.mark.anyio
async def test_search_asked_for_more_than_exists_returns_what_there_is() -> None:
    """FAISS pads short results with -1, which must not reach the caller."""
    index = await _index_with("m.md", ["only one chunk"])
    query = await FakeEmbeddings(dimensions=DIMENSIONS).embed_query("chunk")

    assert len(index.search(query, limit=10)) == 1


@pytest.mark.anyio
async def test_searching_an_empty_index_returns_nothing() -> None:
    index = VectorIndex.empty(embedding_model=MODEL, dimensions=DIMENSIONS)
    query = await FakeEmbeddings(dimensions=DIMENSIONS).embed_query("anything")

    assert index.search(query, limit=5) == []


@pytest.mark.anyio
async def test_a_non_positive_limit_is_rejected() -> None:
    index = await _index_with("m.md", ["text"])
    query = await FakeEmbeddings(dimensions=DIMENSIONS).embed_query("text")

    with pytest.raises(ValueError, match="limit must be positive"):
        index.search(query, limit=0)


@pytest.mark.anyio
async def test_a_wrongly_sized_vector_is_rejected() -> None:
    index = await _index_with("m.md", ["text"])

    with pytest.raises(ValueError, match="expected vectors of 64 dimensions"):
        index.search([0.1, 0.2, 0.3], limit=1)


@pytest.mark.anyio
async def test_mismatched_chunks_and_vectors_are_rejected() -> None:
    index = VectorIndex.empty(embedding_model=MODEL, dimensions=DIMENSIONS)

    with pytest.raises(ValueError, match="same length"):
        index.replace_source(
            "m.md",
            sha256="h",
            chunks=[_chunk(0, "a"), _chunk(1, "b")],
            vectors=await _vectors(["a"]),
        )
