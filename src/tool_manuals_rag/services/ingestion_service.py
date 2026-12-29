"""Builds and updates the manual index.

Incremental by content hash: a manual whose bytes have not changed since the
last run is skipped entirely, so no embeddings are computed and nothing is
written for it. A manual that has changed has its previous chunks removed
and its new ones added, which is why re-ingesting never leaves two copies of
the same text in the index.

Like ChatService, this knows nothing about HTTP. It is driven from the
command line on purpose: ingestion reads files from disk and spends money on
embeddings, and neither belongs behind an unauthenticated endpoint.
"""

import hashlib
import logging
from dataclasses import dataclass, field
from pathlib import Path

from tool_manuals_rag.errors import InvalidRequestError
from tool_manuals_rag.rag.chunking import chunk_sections
from tool_manuals_rag.rag.embeddings import Embeddings
from tool_manuals_rag.rag.index import MANIFEST_FILE, VectorIndex
from tool_manuals_rag.rag.loaders import SUPPORTED_SUFFIXES, load_sections

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class IngestionReport:
    """What one ingest run did, for the command line to print."""

    added: list[str] = field(default_factory=list)
    updated: list[str] = field(default_factory=list)
    unchanged: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    chunk_count: int = 0

    @property
    def changed(self) -> bool:
        return bool(self.added or self.updated or self.removed)


class IngestionService:
    """Turns a directory of manuals into a searchable index on disk."""

    def __init__(
        self,
        embeddings: Embeddings,
        *,
        chunk_size: int,
        chunk_overlap: int,
    ) -> None:
        self._embeddings = embeddings
        self._chunk_size = chunk_size
        self._chunk_overlap = chunk_overlap

    async def ingest(
        self,
        manuals_dir: Path,
        index_dir: Path,
        *,
        allow_empty: bool = False,
        rebuild: bool = False,
    ) -> IngestionReport:
        """Bring the index at index_dir up to date with manuals_dir.

        With no manuals to ingest the run is refused before the index is
        opened, let alone written. A missing or mistyped directory would
        otherwise look exactly like "the user deleted every manual" and
        would empty the index. allow_empty is how that is asked for on
        purpose; rebuild discards whatever is there and starts fresh.
        """
        on_disk = self._discover(manuals_dir, allow_empty=allow_empty)

        # Nothing above this line touches the index.
        index = self._open_or_create(index_dir, rebuild=rebuild)

        added: list[str] = []
        updated: list[str] = []
        unchanged: list[str] = []

        for name, path in sorted(on_disk.items()):
            digest = _sha256_of(path)
            known = index.hash_of(name)

            if known == digest:
                unchanged.append(name)
                logger.info("Unchanged, skipping: %s", name)
                continue

            chunks = chunk_sections(
                name,
                load_sections(path),
                chunk_size=self._chunk_size,
                chunk_overlap=self._chunk_overlap,
            )
            if not chunks:
                logger.warning("No text extracted from %s; skipping", name)
                continue

            vectors = await self._embeddings.embed_documents(
                [chunk.text for chunk in chunks]
            )
            index.replace_source(
                name, sha256=digest, chunks=chunks, vectors=vectors
            )

            (updated if known is not None else added).append(name)
            logger.info(
                "%s %s: %d chunks",
                "Updated" if known is not None else "Added",
                name,
                len(chunks),
            )

        removed = [name for name in index.sources if name not in on_disk]
        for name in removed:
            index.remove_source(name)
            logger.info("Removed, file is gone: %s", name)

        index.save(index_dir)

        return IngestionReport(
            added=added,
            updated=updated,
            unchanged=unchanged,
            removed=removed,
            chunk_count=index.chunk_count,
        )

    def _discover(self, manuals_dir: Path, *, allow_empty: bool) -> dict[str, Path]:
        """Find the manuals, refusing to proceed if there are none."""
        if not manuals_dir.is_dir():
            if not allow_empty:
                raise InvalidRequestError(
                    f"No manuals directory at {manuals_dir}. The index was "
                    f"left untouched. Pass --allow-empty to ingest anyway, "
                    f"which removes every manual from the index."
                )
            logger.warning("No manuals directory at %s; treating as empty", manuals_dir)
            return {}

        found = _discover_manuals(manuals_dir)
        if not found and not allow_empty:
            raise InvalidRequestError(
                f"No supported manuals in {manuals_dir} "
                f"({', '.join(sorted(SUPPORTED_SUFFIXES))}). The index was "
                f"left untouched. Pass --allow-empty to ingest anyway, which "
                f"removes every manual from the index."
            )
        return found

    def _open_or_create(self, index_dir: Path, *, rebuild: bool) -> VectorIndex:
        """Load the existing index, or start a new one.

        A mismatched, foreign or torn index is not silently replaced: load
        raises and the caller has to decide. rebuild is how that decision is
        expressed, and it is also the way out of an index that load refuses.
        """
        if rebuild:
            logger.warning("Rebuilding the index at %s from scratch", index_dir)
            return self._empty_index()
        if not (index_dir / MANIFEST_FILE).is_file():
            logger.info("No index at %s yet; creating one", index_dir)
            return self._empty_index()
        return VectorIndex.load(
            index_dir,
            embedding_model=self._embeddings.model_id,
            dimensions=self._embeddings.dimensions,
        )

    def _empty_index(self) -> VectorIndex:
        return VectorIndex.empty(
            embedding_model=self._embeddings.model_id,
            dimensions=self._embeddings.dimensions,
        )


def _discover_manuals(manuals_dir: Path) -> dict[str, Path]:
    """Map every supported manual to its path, keyed by relative name."""
    found: dict[str, Path] = {}
    for path in sorted(manuals_dir.rglob("*")):
        if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES:
            found[path.relative_to(manuals_dir).as_posix()] = path
    return found


def _sha256_of(path: Path) -> str:
    """Hash a file's bytes, which is what decides whether it changed.

    Hashing bytes rather than extracted text means a re-saved PDF with
    identical text counts as changed. That is the safe direction: it costs
    one re-embed, where the opposite would silently serve stale content.
    """
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(65536), b""):
            digest.update(block)
    return digest.hexdigest()
