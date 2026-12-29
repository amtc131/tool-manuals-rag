"""Tests for incremental ingestion."""

from pathlib import Path

import pytest

from tool_manuals_rag.errors import InvalidRequestError, IndexUnavailableError
from tool_manuals_rag.rag.index import VectorIndex
from tool_manuals_rag.services.ingestion_service import IngestionService
from tests.fakes import CountingEmbeddings
from tests.pdf_fixtures import build_pdf

DRILL = """# Drill

## Safety

Unplug before changing a bit.

## Maintenance

Clean the chuck every 50 hours.
"""

GRINDER = """# Grinder

## Safety

Bolt the grinder to the bench.
"""


@pytest.fixture
def manuals_dir(tmp_path: Path) -> Path:
    directory = tmp_path / "manuals"
    directory.mkdir()
    (directory / "drill.md").write_text(DRILL, encoding="utf-8")
    (directory / "grinder.md").write_text(GRINDER, encoding="utf-8")
    return directory


@pytest.fixture
def index_dir(tmp_path: Path) -> Path:
    return tmp_path / "index"


@pytest.fixture
def embeddings() -> CountingEmbeddings:
    return CountingEmbeddings(dimensions=32)


def build_service(embeddings: CountingEmbeddings) -> IngestionService:
    return IngestionService(embeddings, chunk_size=400, chunk_overlap=0)


def _load(index_dir: Path, embeddings: CountingEmbeddings) -> VectorIndex:
    return VectorIndex.load(
        index_dir,
        embedding_model=embeddings.model_id,
        dimensions=embeddings.dimensions,
    )


# -- first run ----------------------------------------------------------


@pytest.mark.anyio
async def test_the_first_run_adds_every_manual(
    manuals_dir: Path, index_dir: Path, embeddings: CountingEmbeddings
) -> None:
    report = await build_service(embeddings).ingest(manuals_dir, index_dir)

    assert report.added == ["drill.md", "grinder.md"]
    assert report.updated == []
    assert report.unchanged == []
    assert report.chunk_count > 0
    assert _load(index_dir, embeddings).sources == ["drill.md", "grinder.md"]


@pytest.mark.anyio
async def test_pdf_and_markdown_are_both_ingested(
    manuals_dir: Path, index_dir: Path, embeddings: CountingEmbeddings
) -> None:
    (manuals_dir / "wrench.pdf").write_bytes(
        build_pdf([["SAFETY", "Use impact sockets only."]])
    )

    await build_service(embeddings).ingest(manuals_dir, index_dir)

    index = _load(index_dir, embeddings)
    assert "wrench.pdf" in index.sources
    assert [c.location for c in index.chunks_of("wrench.pdf")] == ["page 1"]


@pytest.mark.anyio
async def test_unsupported_files_are_ignored(
    manuals_dir: Path, index_dir: Path, embeddings: CountingEmbeddings
) -> None:
    (manuals_dir / "notes.txt").write_text("not a manual", encoding="utf-8")
    (manuals_dir / "photo.jpg").write_bytes(b"\xff\xd8\xff")

    report = await build_service(embeddings).ingest(manuals_dir, index_dir)

    assert report.added == ["drill.md", "grinder.md"]


@pytest.mark.anyio
async def test_a_missing_manuals_directory_is_reported(
    tmp_path: Path, index_dir: Path, embeddings: CountingEmbeddings
) -> None:
    with pytest.raises(InvalidRequestError, match="No manuals directory"):
        await build_service(embeddings).ingest(tmp_path / "nope", index_dir)


# -- re-running ----------------------------------------------------------


@pytest.mark.anyio
async def test_re_running_with_no_changes_embeds_nothing(
    manuals_dir: Path, index_dir: Path, embeddings: CountingEmbeddings
) -> None:
    """The whole point of the content hash: unchanged manuals cost nothing."""
    service = build_service(embeddings)
    first = await service.ingest(manuals_dir, index_dir)
    embedded_on_first_run = len(embeddings.embedded_texts)
    assert embedded_on_first_run > 0

    second = await service.ingest(manuals_dir, index_dir)

    assert second.unchanged == ["drill.md", "grinder.md"]
    assert second.added == []
    assert second.updated == []
    assert second.chunk_count == first.chunk_count
    assert len(embeddings.embedded_texts) == embedded_on_first_run  # no new work


@pytest.mark.anyio
async def test_re_running_does_not_duplicate_chunks(
    manuals_dir: Path, index_dir: Path, embeddings: CountingEmbeddings
) -> None:
    service = build_service(embeddings)
    await service.ingest(manuals_dir, index_dir)
    await service.ingest(manuals_dir, index_dir)
    await service.ingest(manuals_dir, index_dir)

    index = _load(index_dir, embeddings)
    texts = [c.text for c in index.chunks_of("drill.md")]
    assert len(texts) == len(set(texts))


@pytest.mark.anyio
async def test_a_changed_manual_replaces_its_old_chunks(
    manuals_dir: Path, index_dir: Path, embeddings: CountingEmbeddings
) -> None:
    service = build_service(embeddings)
    await service.ingest(manuals_dir, index_dir)

    (manuals_dir / "drill.md").write_text(
        "# Drill\n\n## Maintenance\n\nGrease the anvil every 100 hours.\n",
        encoding="utf-8",
    )
    report = await service.ingest(manuals_dir, index_dir)

    assert report.updated == ["drill.md"]
    assert report.unchanged == ["grinder.md"]

    index = _load(index_dir, embeddings)
    drill_text = " ".join(c.text for c in index.chunks_of("drill.md"))
    assert "Grease the anvil" in drill_text
    assert "Unplug before changing a bit" not in drill_text
    assert "Clean the chuck" not in drill_text


@pytest.mark.anyio
async def test_only_the_changed_manual_is_re_embedded(
    manuals_dir: Path, index_dir: Path, embeddings: CountingEmbeddings
) -> None:
    service = build_service(embeddings)
    await service.ingest(manuals_dir, index_dir)
    embeddings.embedded_texts.clear()

    (manuals_dir / "drill.md").write_text(
        "# Drill\n\n## Maintenance\n\nGrease the anvil.\n", encoding="utf-8"
    )
    await service.ingest(manuals_dir, index_dir)

    assert embeddings.embedded_texts  # the drill was re-embedded
    assert not any("grinder" in text.lower() for text in embeddings.embedded_texts)


@pytest.mark.anyio
async def test_a_deleted_manual_is_removed_from_the_index(
    manuals_dir: Path, index_dir: Path, embeddings: CountingEmbeddings
) -> None:
    service = build_service(embeddings)
    await service.ingest(manuals_dir, index_dir)

    (manuals_dir / "grinder.md").unlink()
    report = await service.ingest(manuals_dir, index_dir)

    assert report.removed == ["grinder.md"]
    index = _load(index_dir, embeddings)
    assert index.sources == ["drill.md"]
    assert index.chunks_of("grinder.md") == []


@pytest.mark.anyio
async def test_touching_a_file_without_changing_it_counts_as_unchanged(
    manuals_dir: Path, index_dir: Path, embeddings: CountingEmbeddings
) -> None:
    """The decision is by content hash, not by modification time."""
    service = build_service(embeddings)
    await service.ingest(manuals_dir, index_dir)

    path = manuals_dir / "drill.md"
    path.write_text(path.read_text(encoding="utf-8"), encoding="utf-8")
    report = await service.ingest(manuals_dir, index_dir)

    assert report.unchanged == ["drill.md", "grinder.md"]


# -- guarding the embedding model ---------------------------------------


@pytest.mark.anyio
async def test_an_index_from_another_model_is_not_silently_rebuilt(
    manuals_dir: Path, index_dir: Path
) -> None:
    """Refusing is the point: a silent rebuild would hide a config mistake."""
    await build_service(CountingEmbeddings(dimensions=32)).ingest(
        manuals_dir, index_dir
    )

    other_service = build_service(CountingEmbeddings(dimensions=64))
    with pytest.raises(IndexUnavailableError, match="not comparable"):
        await other_service.ingest(manuals_dir, index_dir)


@pytest.mark.anyio
async def test_the_report_says_whether_anything_changed(
    manuals_dir: Path, index_dir: Path, embeddings: CountingEmbeddings
) -> None:
    service = build_service(embeddings)

    assert (await service.ingest(manuals_dir, index_dir)).changed is True
    assert (await service.ingest(manuals_dir, index_dir)).changed is False


# -- refusing to run with nothing to ingest ------------------------------


@pytest.mark.anyio
async def test_an_empty_manuals_directory_leaves_the_index_untouched(
    manuals_dir: Path, index_dir: Path, embeddings: CountingEmbeddings
) -> None:
    """A mistyped or emptied directory must not wipe the index.

    Without this guard an empty directory looks exactly like "every manual
    was deleted on purpose", and the run would remove everything.
    """
    service = build_service(embeddings)
    await service.ingest(manuals_dir, index_dir)
    before = _load(index_dir, embeddings).sources

    empty = manuals_dir.parent / "empty"
    empty.mkdir()
    with pytest.raises(InvalidRequestError, match="No supported manuals"):
        await service.ingest(empty, index_dir)

    assert _load(index_dir, embeddings).sources == before


@pytest.mark.anyio
async def test_a_missing_manuals_directory_leaves_the_index_untouched(
    manuals_dir: Path, index_dir: Path, embeddings: CountingEmbeddings
) -> None:
    service = build_service(embeddings)
    await service.ingest(manuals_dir, index_dir)
    before = _load(index_dir, embeddings).sources

    with pytest.raises(InvalidRequestError, match="No manuals directory"):
        await service.ingest(manuals_dir.parent / "typo", index_dir)

    assert _load(index_dir, embeddings).sources == before


@pytest.mark.anyio
async def test_a_directory_with_only_unsupported_files_is_refused(
    tmp_path: Path, index_dir: Path, embeddings: CountingEmbeddings
) -> None:
    directory = tmp_path / "docs"
    directory.mkdir()
    (directory / "manual.docx").write_bytes(b"not readable here")

    with pytest.raises(InvalidRequestError, match="No supported manuals"):
        await build_service(embeddings).ingest(directory, index_dir)


@pytest.mark.anyio
async def test_the_error_names_the_option_that_overrides_it(
    tmp_path: Path, index_dir: Path, embeddings: CountingEmbeddings
) -> None:
    empty = tmp_path / "empty"
    empty.mkdir()

    with pytest.raises(InvalidRequestError, match="--allow-empty"):
        await build_service(embeddings).ingest(empty, index_dir)


@pytest.mark.anyio
async def test_allow_empty_clears_the_index_on_purpose(
    manuals_dir: Path, index_dir: Path, embeddings: CountingEmbeddings
) -> None:
    service = build_service(embeddings)
    await service.ingest(manuals_dir, index_dir)

    empty = manuals_dir.parent / "empty"
    empty.mkdir()
    report = await service.ingest(empty, index_dir, allow_empty=True)

    assert sorted(report.removed) == ["drill.md", "grinder.md"]
    assert _load(index_dir, embeddings).chunk_count == 0


@pytest.mark.anyio
async def test_allow_empty_also_covers_a_missing_directory(
    manuals_dir: Path, index_dir: Path, embeddings: CountingEmbeddings
) -> None:
    service = build_service(embeddings)
    await service.ingest(manuals_dir, index_dir)

    report = await service.ingest(
        manuals_dir.parent / "gone", index_dir, allow_empty=True
    )

    assert sorted(report.removed) == ["drill.md", "grinder.md"]


# -- rebuilding ----------------------------------------------------------


@pytest.mark.anyio
async def test_rebuild_starts_from_an_empty_index(
    manuals_dir: Path, index_dir: Path, embeddings: CountingEmbeddings
) -> None:
    service = build_service(embeddings)
    await service.ingest(manuals_dir, index_dir)

    report = await service.ingest(manuals_dir, index_dir, rebuild=True)

    # Nothing is "unchanged" after a rebuild: there is no hash to compare to.
    assert report.added == ["drill.md", "grinder.md"]
    assert report.unchanged == []


@pytest.mark.anyio
async def test_rebuild_is_the_way_out_of_an_index_from_another_model(
    manuals_dir: Path, index_dir: Path
) -> None:
    """Without rebuild a mismatched index would need deleting by hand."""
    await build_service(CountingEmbeddings(dimensions=32)).ingest(
        manuals_dir, index_dir
    )
    other = CountingEmbeddings(dimensions=64)

    report = await build_service(other).ingest(manuals_dir, index_dir, rebuild=True)

    assert report.added == ["drill.md", "grinder.md"]
    assert _load(index_dir, other).embedding_model == other.model_id
