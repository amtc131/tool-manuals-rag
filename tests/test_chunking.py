"""Tests for cutting sections into chunks."""

from tool_manuals_rag.rag.chunking import chunk_sections
from tool_manuals_rag.rag.documents import Section


def test_each_chunk_keeps_its_source_and_location() -> None:
    sections = [
        Section(location="Safety", text="Unplug before changing a bit."),
        Section(location="Maintenance", text="Clean the chuck every 50 hours."),
    ]

    chunks = chunk_sections(
        "drill.md", sections, chunk_size=200, chunk_overlap=0
    )

    assert [(c.source, c.location) for c in chunks] == [
        ("drill.md", "Safety"),
        ("drill.md", "Maintenance"),
    ]


def test_a_chunk_never_spans_two_sections() -> None:
    """Mixing two sections would make the citation wrong for part of it."""
    sections = [
        Section(location="page 1", text="Alpha text."),
        Section(location="page 2", text="Beta text."),
    ]

    chunks = chunk_sections(
        # A chunk_size far larger than both sections together: even then the
        # splitter is only ever given one section at a time.
        "manual.pdf",
        sections,
        chunk_size=5000,
        chunk_overlap=0,
    )

    assert len(chunks) == 2
    assert chunks[0].text == "Alpha text."
    assert chunks[1].text == "Beta text."


def test_a_long_section_is_split_and_ordinals_stay_unique() -> None:
    long_text = "\n\n".join(f"Paragraph number {n} of the section." for n in range(20))
    sections = [Section(location="Operation", text=long_text)]

    chunks = chunk_sections(
        "drill.md", sections, chunk_size=100, chunk_overlap=0
    )

    assert len(chunks) > 1
    assert [c.ordinal for c in chunks] == list(range(len(chunks)))
    assert all(c.location == "Operation" for c in chunks)


def test_ordinals_run_across_the_whole_file_not_per_section() -> None:
    """(source, ordinal) has to be unique, so the counter cannot restart."""
    sections = [
        Section(location="A", text="first"),
        Section(location="B", text="second"),
        Section(location="C", text="third"),
    ]

    chunks = chunk_sections("m.md", sections, chunk_size=50, chunk_overlap=0)

    assert [c.ordinal for c in chunks] == [0, 1, 2]


def test_blank_sections_produce_no_chunks() -> None:
    sections = [Section(location="Empty", text="   ")]

    assert chunk_sections("m.md", sections, chunk_size=50, chunk_overlap=0) == []


def test_citation_combines_source_and_location() -> None:
    sections = [Section(location="page 3", text="Grease the anvil.")]

    (chunk,) = chunk_sections("wrench.pdf", sections, chunk_size=50, chunk_overlap=0)

    assert chunk.citation == "wrench.pdf (page 3)"
