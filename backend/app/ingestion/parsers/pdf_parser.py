"""PDF parser implementation."""

from pathlib import Path

from pypdf import PdfReader


def parse_pdf(path: Path) -> list[tuple[int | None, str]]:
    """Parse PDF into page-indexed text blocks."""
    reader = PdfReader(str(path))
    blocks: list[tuple[int | None, str]] = []
    for page_index, page in enumerate(reader.pages, start=1):
        blocks.append((page_index, page.extract_text() or ""))
    return blocks
