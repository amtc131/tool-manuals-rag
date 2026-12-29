"""Tests for what happens when a save is interrupted part-way through.

An index is three files. Writing them is not one atomic operation, so a
crash between the renames can leave the manifest of one generation beside
the vectors of another. These tests pin down that such a state is refused on
load rather than searched, because searching it fails silently: it returns
nothing, or chunks whose vectors are gone, with no error anywhere.
"""

import json
import shutil
from pathlib import Path

import pytest

from tool_manuals_rag.errors import IndexUnavailableError
from tool_manuals_rag.rag.documents import Chunk
from tool_manuals_rag.rag.embeddings import FakeEmbeddings
from tool_manuals_rag.rag.index import (
    CHUNKS_FILE,
    MANIFEST_FILE,
    VECTORS_FILE,
    VectorIndex,
)

DIMENSIONS = 32
MODEL = f"fake-hashing-bow-{DIMENSIONS}"
ALL_FILES = (VECTORS_FILE, CHUNKS_FILE, MANIFEST_FILE)


async def _write_generation(directory: Path, texts: list[str], sha256: str) -> None:
    """Save an index holding exactly these chunks, over whatever is there."""
    embeddings = FakeEmbeddings(dimensions=DIMENSIONS)
    if (directory / MANIFEST_FILE).is_file():
        index = VectorIndex.load(
            directory, embedding_model=MODEL, dimensions=DIMENSIONS
        )
    else:
        index = VectorIndex.empty(embedding_model=MODEL, dimensions=DIMENSIONS)

    index.replace_source(
        "m.md",
        sha256=sha256,
        chunks=[
            Chunk(source="m.md", location="S", ordinal=n, text=text)
            for n, text in enumerate(texts)
        ],
        vectors=await embeddings.embed_documents(texts),
    )
    index.save(directory)


def _load(directory: Path) -> VectorIndex:
    return VectorIndex.load(
        directory, embedding_model=MODEL, dimensions=DIMENSIONS
    )


@pytest.fixture
def two_generations(tmp_path: Path) -> tuple[Path, Path]:
    """An index directory at generation 2, and a copy of generation 1."""
    return tmp_path / "live", tmp_path / "gen1"


async def _make_two_generations(live: Path, gen1: Path) -> None:
    await _write_generation(live, ["alpha one", "beta two", "gamma three"], "h1")
    gen1.mkdir(parents=True)
    for path in live.iterdir():
        shutil.copy2(path, gen1 / path.name)
    await _write_generation(live, ["delta four", "epsilon five"], "h2")


# -- torn writes ---------------------------------------------------------


@pytest.mark.anyio
@pytest.mark.parametrize("stale", ALL_FILES)
async def test_a_stale_file_from_an_earlier_save_is_refused(
    two_generations: tuple[Path, Path], stale: str
) -> None:
    """Any one of the three lagging behind must be caught, not searched."""
    live, gen1 = two_generations
    await _make_two_generations(live, gen1)

    shutil.copy2(gen1 / stale, live / stale)

    with pytest.raises(IndexUnavailableError, match="inconsistent"):
        _load(live)


@pytest.mark.anyio
async def test_the_error_says_how_to_recover(
    two_generations: tuple[Path, Path],
) -> None:
    live, gen1 = two_generations
    await _make_two_generations(live, gen1)
    shutil.copy2(gen1 / MANIFEST_FILE, live / MANIFEST_FILE)

    with pytest.raises(IndexUnavailableError, match=r"ingest --rebuild"):
        _load(live)


@pytest.mark.anyio
async def test_equal_chunk_counts_do_not_hide_a_torn_write(
    tmp_path: Path,
) -> None:
    """A count check would pass here; comparing ids is what catches it.

    Both generations hold two chunks, so ntotal matches. The ids differ,
    because next_id only ever grows, and that is what gives it away.
    """
    live = tmp_path / "live"
    gen1 = tmp_path / "gen1"
    await _write_generation(live, ["alpha one", "beta two"], "h1")
    gen1.mkdir(parents=True)
    for path in live.iterdir():
        shutil.copy2(path, gen1 / path.name)
    await _write_generation(live, ["gamma three", "delta four"], "h2")

    shutil.copy2(gen1 / VECTORS_FILE, live / VECTORS_FILE)

    with pytest.raises(IndexUnavailableError, match="vectors.faiss disagree"):
        _load(live)


@pytest.mark.anyio
async def test_a_chunk_with_no_vector_is_refused(tmp_path: Path) -> None:
    """chunks.json listing an id the index does not hold."""
    await _write_generation(tmp_path, ["alpha one"], "h1")
    chunks_path = tmp_path / CHUNKS_FILE
    chunks = json.loads(chunks_path.read_text(encoding="utf-8"))
    chunks["999"] = {
        "source": "m.md",
        "location": "S",
        "ordinal": 9,
        "text": "orphan",
    }
    chunks_path.write_text(json.dumps(chunks), encoding="utf-8")

    with pytest.raises(IndexUnavailableError, match="chunks.json disagree"):
        _load(tmp_path)


@pytest.mark.anyio
async def test_a_vector_with_no_chunk_is_refused(tmp_path: Path) -> None:
    """The manifest listing an id chunks.json does not describe."""
    await _write_generation(tmp_path, ["alpha one", "beta two"], "h1")
    chunks_path = tmp_path / CHUNKS_FILE
    chunks = json.loads(chunks_path.read_text(encoding="utf-8"))
    chunks.pop(sorted(chunks)[0])
    chunks_path.write_text(json.dumps(chunks), encoding="utf-8")

    with pytest.raises(IndexUnavailableError, match="chunks.json disagree"):
        _load(tmp_path)


@pytest.mark.anyio
async def test_a_healthy_index_passes_the_check(tmp_path: Path) -> None:
    """The guard must not reject a normal index."""
    await _write_generation(tmp_path, ["alpha one", "beta two"], "h1")
    await _write_generation(tmp_path, ["gamma three"], "h2")

    assert _load(tmp_path).chunk_count == 1


@pytest.mark.anyio
async def test_an_empty_index_passes_the_check(tmp_path: Path) -> None:
    VectorIndex.empty(embedding_model=MODEL, dimensions=DIMENSIONS).save(tmp_path)

    assert _load(tmp_path).chunk_count == 0


# -- the writes themselves ----------------------------------------------


@pytest.mark.anyio
async def test_save_leaves_no_temporary_files_behind(tmp_path: Path) -> None:
    await _write_generation(tmp_path, ["alpha one"], "h1")

    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(ALL_FILES)


@pytest.mark.anyio
async def test_save_overwrites_rather_than_appends(tmp_path: Path) -> None:
    """Renaming into place must not leave the previous bytes around."""
    await _write_generation(tmp_path, ["alpha one", "beta two", "gamma three"], "h1")
    await _write_generation(tmp_path, ["delta four"], "h2")

    index = _load(tmp_path)
    assert index.chunk_count == 1
    assert [c.text for c in index.chunks_of("m.md")] == ["delta four"]
