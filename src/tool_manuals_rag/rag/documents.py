"""The two data shapes the ingestion pipeline passes around."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Section:
    """A contiguous piece of a manual, with where it came from.

    A loader produces these: one per PDF page, or one per Markdown heading.
    `location` is already human-readable because it ends up in a citation.
    """

    location: str
    text: str


@dataclass(frozen=True, slots=True)
class Chunk:
    """A section cut down to something an embedding model can handle.

    `source` is the manual's file name and `location` the page or section,
    which together are what an answer cites. `ordinal` is the position
    within its source and makes the chunk addressable.
    """

    source: str
    location: str
    ordinal: int
    text: str

    @property
    def citation(self) -> str:
        """How this chunk is referred to in an answer."""
        return f"{self.source} ({self.location})"
