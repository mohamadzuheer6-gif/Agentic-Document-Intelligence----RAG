"""DOCX parser implementation."""

from pathlib import Path

from docx import Document


def parse_docx(path: Path) -> list[tuple[int | None, str]]:
    """Parse DOCX into one page-like text block."""
    document = Document(str(path))
    joined = "\n".join(paragraph.text for paragraph in document.paragraphs if paragraph.text.strip())
    return [(None, joined)]
