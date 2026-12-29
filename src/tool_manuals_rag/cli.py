"""Command line for building and inspecting the manual index.

Ingestion is a command, not an endpoint. It reads files from disk and, once
a real embedding model is wired in, spends money per call; exposing that
over HTTP without authentication would let anyone fill the index and run up
the bill.

    uv run python -m tool_manuals_rag.cli ingest
    uv run python -m tool_manuals_rag.cli inspect --limit 3
    uv run python -m tool_manuals_rag.cli search "how often do I clean the chuck"
"""

import argparse
import asyncio
import logging
import sys
from pathlib import Path

from tool_manuals_rag.config import Settings, get_settings
from tool_manuals_rag.errors import AppError
from tool_manuals_rag.rag.documents import Chunk
from tool_manuals_rag.rag.embeddings import Embeddings, FakeEmbeddings
from tool_manuals_rag.rag.index import VectorIndex
from tool_manuals_rag.services.ingestion_service import IngestionService

logger = logging.getLogger(__name__)


def build_embeddings(settings: Settings) -> Embeddings:
    """Pick the embedding model the commands run on.

    Stage 3 has only the fake. The real adapter plugs in here, and the index
    manifest records which one built it, so the two can never be mixed.
    """
    return FakeEmbeddings(dimensions=settings.embedding_dimensions)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m tool_manuals_rag.cli",
        description="Build and inspect the tool manual index.",
    )

    # Shared options live on a parent parser rather than on the top-level
    # one, so they are written after the command (`ingest --index ...`),
    # the way git and docker do it, instead of before it.
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--manuals", type=Path, default=None, help="Directory holding the manuals."
    )
    common.add_argument(
        "--index", type=Path, default=None, help="Directory holding the index."
    )
    common.add_argument(
        "--log-level", default=None, help="DEBUG, INFO, WARNING, ERROR."
    )

    commands = parser.add_subparsers(dest="command", required=True)
    ingest_command = commands.add_parser(
        "ingest", parents=[common], help="Build or update the index."
    )
    ingest_command.add_argument(
        "--allow-empty",
        action="store_true",
        help="Ingest even with no manuals, removing every manual from the index.",
    )
    ingest_command.add_argument(
        "--rebuild",
        action="store_true",
        help="Discard the existing index and build it from scratch.",
    )

    inspect_command = commands.add_parser(
        "inspect", parents=[common], help="Print chunks and their metadata."
    )
    inspect_command.add_argument("--limit", type=int, default=3)
    inspect_command.add_argument(
        "--source", default=None, help="Only chunks from this manual."
    )

    search_command = commands.add_parser(
        "search", parents=[common], help="Search the index."
    )
    search_command.add_argument("query")
    search_command.add_argument("--limit", type=int, default=3)

    return parser


def main(argv: list[str] | None = None) -> int:
    """Entry point. Returns the process exit code."""
    args = _parser().parse_args(argv)
    settings = get_settings()

    logging.basicConfig(
        level=(args.log_level or settings.log_level).upper(),
        format="%(levelname)s %(name)s - %(message)s",
    )

    manuals_dir = args.manuals or settings.manuals_dir
    index_dir = args.index or settings.index_dir

    try:
        if args.command == "ingest":
            return asyncio.run(
                _ingest(
                    settings,
                    manuals_dir,
                    index_dir,
                    allow_empty=args.allow_empty,
                    rebuild=args.rebuild,
                )
            )
        if args.command == "inspect":
            return _inspect(settings, index_dir, args.limit, args.source)
        if args.command == "search":
            return asyncio.run(_search(settings, index_dir, args.query, args.limit))
    except AppError as exc:
        # A domain error is an expected outcome here, not a crash: report it
        # on stderr and exit non-zero so a script can react.
        print(f"error: {exc.message}", file=sys.stderr)
        return 1

    raise AssertionError(f"unhandled command {args.command!r}")


async def _ingest(
    settings: Settings,
    manuals_dir: Path,
    index_dir: Path,
    *,
    allow_empty: bool = False,
    rebuild: bool = False,
) -> int:
    embeddings = build_embeddings(settings)
    service = IngestionService(
        embeddings,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )

    print(f"Embedding model: {embeddings.model_id}")
    print(f"Manuals: {manuals_dir}")
    print(f"Index:   {index_dir}")
    print()

    report = await service.ingest(
        manuals_dir, index_dir, allow_empty=allow_empty, rebuild=rebuild
    )

    for label, names in (
        ("added", report.added),
        ("updated", report.updated),
        ("unchanged", report.unchanged),
        ("removed", report.removed),
    ):
        print(f"{label:>10}: {', '.join(names) if names else '-'}")
    print(f"{'chunks':>10}: {report.chunk_count}")
    if not report.changed:
        print("\nNothing changed; no embeddings were computed.")
    return 0


def _open_index(settings: Settings, index_dir: Path) -> tuple[VectorIndex, Embeddings]:
    embeddings = build_embeddings(settings)
    index = VectorIndex.load(
        index_dir,
        embedding_model=embeddings.model_id,
        dimensions=embeddings.dimensions,
    )
    return index, embeddings


def _inspect(
    settings: Settings, index_dir: Path, limit: int, source: str | None
) -> int:
    index, _ = _open_index(settings, index_dir)

    print(f"Embedding model: {index.embedding_model}")
    print(f"Sources: {', '.join(index.sources) or '-'}")
    print(f"Chunks:  {index.chunk_count}")
    print()

    names = [source] if source else index.sources
    shown = 0
    for name in names:
        for chunk in index.chunks_of(name):
            if shown >= limit:
                return 0
            _print_chunk(chunk)
            shown += 1
    return 0


async def _search(
    settings: Settings, index_dir: Path, query: str, limit: int
) -> int:
    index, embeddings = _open_index(settings, index_dir)
    vector = await embeddings.embed_query(query)

    results = index.search(vector, limit=limit)
    if not results:
        print("No results.")
        return 0

    print(f"Query: {query!r}\n")
    for chunk, score in results:
        print(f"score {score:.4f}")
        _print_chunk(chunk)
    return 0


def _print_chunk(chunk: Chunk) -> None:
    """Print one chunk with its metadata, text last."""
    print(f"  source   : {chunk.source}")
    print(f"  location : {chunk.location}")
    print(f"  ordinal  : {chunk.ordinal}")
    print(f"  citation : {chunk.citation}")
    print(f"  chars    : {len(chunk.text)}")
    print("  text     : |")
    for line in chunk.text.splitlines():
        print(f"    {line}")
    print()


if __name__ == "__main__":
    raise SystemExit(main())
