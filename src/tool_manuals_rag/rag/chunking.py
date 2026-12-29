"""Cutting sections into chunks small enough to embed.

Each chunk keeps its source file and its page or heading, because that is
what an answer has to cite. Splitting happens inside a section, never across
two, so a chunk never mixes the safety page with the maintenance page.
"""

from typing import Sequence

from langchain_text_splitters import RecursiveCharacterTextSplitter

from tool_manuals_rag.rag.documents import Chunk, Section


def chunk_sections(
    source: str,
    sections: Sequence[Section],
    *,
    chunk_size: int,
    chunk_overlap: int,
) -> list[Chunk]:
    """Split every section and number the results across the whole file.

    The ordinal runs over the file, not over the section, so that a chunk is
    uniquely addressable by (source, ordinal).
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        # Prefer to break at a blank line, then a line, then a sentence.
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks: list[Chunk] = []
    for section in sections:
        for piece in splitter.split_text(section.text):
            text = piece.strip()
            if not text:
                continue
            chunks.append(
                Chunk(
                    source=source,
                    location=section.location,
                    ordinal=len(chunks),
                    text=text,
                )
            )
    return chunks
