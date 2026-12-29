"""The FAISS index on disk, plus the manifest that describes it.

Three files make up an index directory:

    vectors.faiss   the FAISS index itself, written by faiss.write_index
    manifest.json   format, embedding model, and a hash per source file
    chunks.json     the chunk text and metadata, keyed by FAISS id

Nothing here is pickled. LangChain's own FAISS wrapper stores its docstore
as a pickle and its loader requires allow_dangerous_deserialization=True,
which is remote code execution if the file came from anywhere else
(CVE-2024-5998). Keeping the payload in JSON, validated by pydantic on the
way in, is why this application can load only indexes it wrote itself: a
file that is not this exact format fails validation instead of executing.

The manifest also records the embedding model. Vectors from two models are
not comparable, so loading with the wrong one is refused rather than
answered with confident nonsense.
"""

import json
import logging
import os
from pathlib import Path
from typing import Any, Final, Literal, Sequence

import faiss
import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from tool_manuals_rag.errors import IndexNotFoundError, IndexUnavailableError
from tool_manuals_rag.rag.documents import Chunk

logger = logging.getLogger(__name__)

# Final so the checker keeps the literal type: these are the values the
# manifest's Literal fields are declared with.
INDEX_FORMAT: Final = "tool-manuals-rag-faiss"
INDEX_FORMAT_VERSION: Final = 1

VECTORS_FILE = "vectors.faiss"
MANIFEST_FILE = "manifest.json"
CHUNKS_FILE = "chunks.json"


class SourceRecord(BaseModel):
    """What the index remembers about one manual file."""

    model_config = ConfigDict(extra="forbid")

    sha256: str
    faiss_ids: list[int]


class StoredChunk(BaseModel):
    """A chunk as it is written to chunks.json."""

    model_config = ConfigDict(extra="forbid")

    source: str
    location: str
    ordinal: int
    text: str

    @classmethod
    def of(cls, chunk: Chunk) -> "StoredChunk":
        return cls(
            source=chunk.source,
            location=chunk.location,
            ordinal=chunk.ordinal,
            text=chunk.text,
        )

    def to_chunk(self) -> Chunk:
        return Chunk(
            source=self.source,
            location=self.location,
            ordinal=self.ordinal,
            text=self.text,
        )


class IndexManifest(BaseModel):
    """Describes an index directory, and gates loading it.

    `format` and `format_version` are Literal on purpose: any other value
    fails validation, which is what makes "only load an index this
    application built" a check rather than a hope.
    """

    model_config = ConfigDict(extra="forbid")

    format: Literal["tool-manuals-rag-faiss"] = INDEX_FORMAT
    format_version: Literal[1] = INDEX_FORMAT_VERSION
    embedding_model: str
    dimensions: int = Field(gt=0)
    next_id: int = Field(ge=0, default=0)
    sources: dict[str, SourceRecord] = Field(default_factory=dict)


class VectorIndex:
    """A searchable set of chunks, backed by FAISS, persisted as files.

    Vectors are L2-normalised and stored in an inner-product index, which
    makes the score a cosine similarity in [-1, 1]. Normalising here rather
    than in the embedding adapter keeps the choice of metric in one place.
    """

    def __init__(
        self,
        index: Any,
        manifest: IndexManifest,
        chunks: dict[int, StoredChunk],
    ) -> None:
        # faiss ships no type stubs, so the index stays Any at this seam
        # and every use of it below is wrapped by a typed method.
        self._index = index
        self._manifest = manifest
        self._chunks = chunks

    # -- construction ---------------------------------------------------

    @classmethod
    def empty(cls, *, embedding_model: str, dimensions: int) -> "VectorIndex":
        """A new, empty index for the given embedding model."""
        return cls(
            index=_new_faiss_index(dimensions),
            manifest=IndexManifest(
                embedding_model=embedding_model, dimensions=dimensions
            ),
            chunks={},
        )

    @classmethod
    def load(
        cls, directory: Path, *, embedding_model: str, dimensions: int
    ) -> "VectorIndex":
        """Read an index from disk, refusing anything this app did not write.

        Raises IndexNotFoundError if there is nothing there, and
        IndexUnavailableError if the files are present but are not a
        matching index.
        """
        manifest_path = directory / MANIFEST_FILE
        vectors_path = directory / VECTORS_FILE
        chunks_path = directory / CHUNKS_FILE

        if not manifest_path.is_file():
            raise IndexNotFoundError(
                f"No index manifest at {manifest_path}. Run the ingest command first."
            )
        for required in (vectors_path, chunks_path):
            if not required.is_file():
                raise IndexUnavailableError(
                    f"Index at {directory} is incomplete: {required.name} is missing."
                )

        try:
            manifest = IndexManifest.model_validate_json(
                manifest_path.read_text(encoding="utf-8")
            )
        except ValidationError as exc:
            raise IndexUnavailableError(
                f"{manifest_path} is not an index written by this application."
            ) from exc

        if manifest.embedding_model != embedding_model:
            raise IndexUnavailableError(
                f"Index at {directory} was built with embedding model "
                f"{manifest.embedding_model!r}, but this application is "
                f"configured for {embedding_model!r}. Vectors from different "
                f"models are not comparable; re-run the ingest command."
            )
        if manifest.dimensions != dimensions:
            raise IndexUnavailableError(
                f"Index at {directory} holds {manifest.dimensions}-dimensional "
                f"vectors, but {embedding_model!r} produces {dimensions}."
            )

        index = faiss.read_index(str(vectors_path))
        if int(index.d) != manifest.dimensions:
            raise IndexUnavailableError(
                f"{vectors_path.name} holds {index.d}-dimensional vectors but "
                f"the manifest says {manifest.dimensions}."
            )

        chunks = _load_chunks(chunks_path)
        _check_consistency(directory, manifest, index, chunks)

        logger.info(
            "Loaded index from %s: %d chunks from %d sources",
            directory,
            len(chunks),
            len(manifest.sources),
        )
        return cls(index=index, manifest=manifest, chunks=chunks)

    # -- persistence ----------------------------------------------------

    def save(self, directory: Path) -> None:
        """Write the three files, as close to atomically as three files get.

        Every file is written to a sibling .tmp path first; only once all
        three exist are they renamed into place. os.replace is atomic per
        file on POSIX and on Windows, so no reader ever sees a half-written
        file, and the window in which the three could disagree is three
        renames with no I/O between them.

        That window is not zero, so it is load() that provides the actual
        guarantee: it cross-checks the three and refuses a torn index
        rather than searching it. See _check_consistency.
        """
        directory.mkdir(parents=True, exist_ok=True)

        vectors_tmp = directory / (VECTORS_FILE + ".tmp")
        chunks_tmp = directory / (CHUNKS_FILE + ".tmp")
        manifest_tmp = directory / (MANIFEST_FILE + ".tmp")

        faiss.write_index(self._index, str(vectors_tmp))
        chunks_tmp.write_text(
            json.dumps(
                {
                    str(key): value.model_dump()
                    for key, value in sorted(self._chunks.items())
                },
                indent=2,
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )
        manifest_tmp.write_text(
            self._manifest.model_dump_json(indent=2) + "\n", encoding="utf-8"
        )

        # The manifest lands last: it is the descriptor the other two are
        # checked against, so it is the closest thing to a commit record.
        os.replace(vectors_tmp, directory / VECTORS_FILE)
        os.replace(chunks_tmp, directory / CHUNKS_FILE)
        os.replace(manifest_tmp, directory / MANIFEST_FILE)

        logger.info("Wrote index to %s", directory)

    # -- inspection -----------------------------------------------------

    @property
    def embedding_model(self) -> str:
        return self._manifest.embedding_model

    @property
    def chunk_count(self) -> int:
        return len(self._chunks)

    @property
    def sources(self) -> list[str]:
        return sorted(self._manifest.sources)

    def hash_of(self, source: str) -> str | None:
        """The content hash recorded for a source, or None if unknown."""
        record = self._manifest.sources.get(source)
        return record.sha256 if record else None

    def chunks_of(self, source: str) -> list[Chunk]:
        """Every chunk of one source, in ordinal order."""
        record = self._manifest.sources.get(source)
        if record is None:
            return []
        stored = [
            self._chunks[faiss_id]
            for faiss_id in record.faiss_ids
            if faiss_id in self._chunks
        ]
        return [item.to_chunk() for item in sorted(stored, key=lambda c: c.ordinal)]

    # -- mutation -------------------------------------------------------

    def replace_source(
        self,
        source: str,
        *,
        sha256: str,
        chunks: Sequence[Chunk],
        vectors: Sequence[Sequence[float]],
    ) -> None:
        """Put this source's chunks in the index, dropping any previous ones.

        Replacing rather than appending is what keeps re-ingesting a changed
        manual from leaving its old text in the index alongside the new.
        """
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors must be the same length")

        self.remove_source(source)

        first_id = self._manifest.next_id
        ids = list(range(first_id, first_id + len(chunks)))
        if ids:
            self._index.add_with_ids(
                _as_normalised_matrix(vectors, self._manifest.dimensions),
                np.asarray(ids, dtype="int64"),
            )
        for faiss_id, chunk in zip(ids, chunks, strict=True):
            self._chunks[faiss_id] = StoredChunk.of(chunk)

        self._manifest.next_id = first_id + len(chunks)
        self._manifest.sources[source] = SourceRecord(sha256=sha256, faiss_ids=ids)

    def remove_source(self, source: str) -> int:
        """Drop everything the index holds for one source."""
        record = self._manifest.sources.pop(source, None)
        if record is None:
            return 0
        if record.faiss_ids:
            self._index.remove_ids(np.asarray(record.faiss_ids, dtype="int64"))
        for faiss_id in record.faiss_ids:
            self._chunks.pop(faiss_id, None)
        return len(record.faiss_ids)

    # -- search ---------------------------------------------------------

    def search(
        self, vector: Sequence[float], *, limit: int
    ) -> list[tuple[Chunk, float]]:
        """Return the closest chunks and their cosine similarity, best first."""
        if limit <= 0:
            raise ValueError("limit must be positive")
        total = int(self._index.ntotal)
        if total == 0:
            return []

        query = _as_normalised_matrix([vector], self._manifest.dimensions)
        scores, ids = self._index.search(query, min(limit, total))

        results: list[tuple[Chunk, float]] = []
        for faiss_id, score in zip(ids[0].tolist(), scores[0].tolist(), strict=True):
            # FAISS pads with -1 when it finds fewer neighbours than asked.
            if faiss_id == -1:
                continue
            stored = self._chunks.get(int(faiss_id))
            if stored is None:
                logger.warning("Index holds id %d with no chunk payload", faiss_id)
                continue
            results.append((stored.to_chunk(), float(score)))
        return results


def _check_consistency(
    directory: Path,
    manifest: IndexManifest,
    index: Any,
    chunks: dict[int, StoredChunk],
) -> None:
    """Refuse an index whose three files do not describe the same thing.

    This is what catches a save interrupted part-way through: the manifest
    from one generation next to the vectors of another. Without it, such an
    index loads happily and then returns nothing, or returns chunks whose
    vectors are gone, which is a silent wrong answer rather than an error.

    Comparing id sets, not counts, is what makes the check airtight here:
    next_id only ever grows, so two generations never reuse an id. Two
    generations that happen to hold the same number of chunks are still
    caught.
    """
    manifest_ids = [
        faiss_id
        for record in manifest.sources.values()
        for faiss_id in record.faiss_ids
    ]
    unique_manifest_ids = set(manifest_ids)
    if len(manifest_ids) != len(unique_manifest_ids):
        raise IndexUnavailableError(
            f"Index at {directory} lists the same chunk id under more than "
            f"one source."
        )

    if not hasattr(index, "id_map"):
        raise IndexUnavailableError(
            f"{directory / VECTORS_FILE} is not an id-mapped FAISS index, so "
            f"it was not written by this application."
        )
    index_ids = set(faiss.vector_to_array(index.id_map).tolist())

    if unique_manifest_ids != set(chunks):
        raise _torn(directory, "manifest.json and chunks.json disagree")
    if unique_manifest_ids != index_ids:
        raise _torn(directory, "manifest.json and vectors.faiss disagree")


def _torn(directory: Path, what: str) -> IndexUnavailableError:
    return IndexUnavailableError(
        f"Index at {directory} is inconsistent: {what}. This happens when a "
        f"save was interrupted. Rebuild it with: ingest --rebuild"
    )


def _load_chunks(path: Path) -> dict[int, StoredChunk]:
    """Read chunks.json, rejecting anything that is not our shape."""
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise IndexUnavailableError(f"{path} is not valid JSON.") from exc

    if not isinstance(raw, dict):
        raise IndexUnavailableError(f"{path} should hold a JSON object.")

    chunks: dict[int, StoredChunk] = {}
    for key, value in raw.items():
        try:
            chunks[int(key)] = StoredChunk.model_validate(value)
        except (ValidationError, ValueError) as exc:
            raise IndexUnavailableError(
                f"{path} is not in the format this application writes."
            ) from exc
    return chunks


def _new_faiss_index(dimensions: int) -> Any:
    """An inner-product index that remembers the id given to each vector.

    IndexIDMap2 is what makes remove_ids possible, and removal is what lets
    one manual be replaced without rebuilding the whole index.
    """
    return faiss.IndexIDMap2(faiss.IndexFlatIP(dimensions))


def _as_normalised_matrix(
    vectors: Sequence[Sequence[float]], dimensions: int
) -> NDArray[np.float32]:
    matrix = np.asarray(vectors, dtype="float32")
    if matrix.ndim != 2 or matrix.shape[1] != dimensions:
        raise ValueError(
            f"expected vectors of {dimensions} dimensions, got shape {matrix.shape}"
        )
    matrix = np.ascontiguousarray(matrix)
    faiss.normalize_L2(matrix)
    return matrix
