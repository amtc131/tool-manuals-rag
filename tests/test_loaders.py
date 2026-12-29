"""Tests for turning manual files into sections."""

from pathlib import Path

import pytest

from tool_manuals_rag.errors import InvalidRequestError
from tool_manuals_rag.rag.loaders import clean_text, load_sections
from tests.pdf_fixtures import build_pdf

MARKDOWN = """# Northwind VX-200

Intro paragraph.

## Safety

Unplug before changing a bit.

### Battery safety

Do not charge below zero degrees.

## Maintenance

Clean the chuck every 50 hours.
"""


def test_markdown_sections_carry_their_heading_path(tmp_path: Path) -> None:
    path = tmp_path / "drill.md"
    path.write_text(MARKDOWN, encoding="utf-8")

    sections = load_sections(path)

    assert [section.location for section in sections] == [
        "Northwind VX-200",
        "Northwind VX-200 > Safety",
        "Northwind VX-200 > Safety > Battery safety",
        "Northwind VX-200 > Maintenance",
    ]
    assert sections[1].text == "Unplug before changing a bit."


def test_markdown_without_headings_gets_a_placeholder_location(
    tmp_path: Path,
) -> None:
    path = tmp_path / "notes.md"
    path.write_text("Just a loose paragraph.\n", encoding="utf-8")

    sections = load_sections(path)

    assert [(s.location, s.text) for s in sections] == [
        ("introduction", "Just a loose paragraph.")
    ]


def test_pdf_sections_are_numbered_pages(tmp_path: Path) -> None:
    path = tmp_path / "wrench.pdf"
    path.write_bytes(
        build_pdf(
            [
                ["SAFETY", "Use impact sockets only."],
                ["MAINTENANCE", "Grease the anvil every 100 hours."],
            ]
        )
    )

    sections = load_sections(path)

    assert [section.location for section in sections] == ["page 1", "page 2"]
    assert "impact sockets" in sections[0].text
    assert "Grease the anvil" in sections[1].text


def test_an_empty_pdf_page_is_skipped(tmp_path: Path) -> None:
    """A blank page must not become a chunk with no content."""
    path = tmp_path / "gappy.pdf"
    path.write_bytes(build_pdf([["Page one text."], [], ["Page three text."]]))

    sections = load_sections(path)

    assert [section.location for section in sections] == ["page 1", "page 3"]


def test_an_unsupported_format_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "manual.docx"
    path.write_bytes(b"not a manual this app can read")

    with pytest.raises(InvalidRequestError, match="Unsupported manual format"):
        load_sections(path)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("line  with   gaps", "line with gaps"),
        ("windows\r\nnewlines", "windows\nnewlines"),
        ("page\x0cbreak", "page\nbreak"),
        ("non breaking", "non breaking"),
        ("too\n\n\n\n\nmany\nblanks", "too\n\nmany\nblanks"),
        ("  padded  ", "padded"),
    ],
)
def test_clean_text_normalises_whitespace_only(raw: str, expected: str) -> None:
    assert clean_text(raw) == expected


def test_clean_text_leaves_the_wording_alone() -> None:
    """The exact wording is what gets indexed and cited, so it is verbatim."""
    original = "Torque: 62 Nm. Do NOT use as a mixer (see 3.1)."

    assert clean_text(original) == original
