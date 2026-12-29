"""Turning a manual file into sections of clean text.

Markdown is split on its headings, so a section carries the heading path it
came from. A PDF is split per page, because a page number is what a reader
can actually look up. Either way the result is a list of Section.
"""

import logging
import re
from pathlib import Path

from langchain_text_splitters import MarkdownHeaderTextSplitter
from pypdf import PdfReader

from tool_manuals_rag.errors import InvalidRequestError
from tool_manuals_rag.rag.documents import Section

logger = logging.getLogger(__name__)

MARKDOWN_SUFFIXES = frozenset({".md", ".markdown"})
PDF_SUFFIXES = frozenset({".pdf"})
SUPPORTED_SUFFIXES = MARKDOWN_SUFFIXES | PDF_SUFFIXES

# Heading levels that start a new section, and the metadata key each one
# gets. Anything deeper stays inside its parent section.
_HEADERS_TO_SPLIT_ON = [("#", "h1"), ("##", "h2"), ("###", "h3")]
_HEADER_KEYS = ("h1", "h2", "h3")

_WHITESPACE_RUN = re.compile(r"[ \t\f\v]+")
_BLANK_LINES = re.compile(r"\n{3,}")


def clean_text(text: str) -> str:
    """Normalise whitespace without altering the wording.

    PDF extraction leaves ragged spacing and page-break artefacts. The text
    itself is left verbatim: a manual's exact wording is the thing being
    indexed, and rewriting it would change what gets cited.
    """
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace(" ", " ").replace("\x0c", "\n")
    text = _WHITESPACE_RUN.sub(" ", text)
    text = "\n".join(line.strip() for line in text.split("\n"))
    return _BLANK_LINES.sub("\n\n", text).strip()


def load_sections(path: Path) -> list[Section]:
    """Read one manual and return its sections, in document order."""
    suffix = path.suffix.lower()
    if suffix in MARKDOWN_SUFFIXES:
        return _load_markdown(path)
    if suffix in PDF_SUFFIXES:
        return _load_pdf(path)
    raise InvalidRequestError(
        f"Unsupported manual format {path.suffix!r}. "
        f"Supported: {', '.join(sorted(SUPPORTED_SUFFIXES))}."
    )


def _load_markdown(path: Path) -> list[Section]:
    raw = path.read_text(encoding="utf-8")
    splitter = MarkdownHeaderTextSplitter(headers_to_split_on=_HEADERS_TO_SPLIT_ON)

    sections: list[Section] = []
    for document in splitter.split_text(raw):
        text = clean_text(document.page_content)
        if not text:
            continue
        trail = [
            str(document.metadata[key])
            for key in _HEADER_KEYS
            if key in document.metadata
        ]
        sections.append(
            Section(location=" > ".join(trail) if trail else "introduction", text=text)
        )
    return sections


def _load_pdf(path: Path) -> list[Section]:
    reader = PdfReader(path)

    sections: list[Section] = []
    for number, page in enumerate(reader.pages, start=1):
        text = clean_text(page.extract_text() or "")
        if not text:
            logger.info("Skipping empty page %d of %s", number, path.name)
            continue
        sections.append(Section(location=f"page {number}", text=text))
    return sections
