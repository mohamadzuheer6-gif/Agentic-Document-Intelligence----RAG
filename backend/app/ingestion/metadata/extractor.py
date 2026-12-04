"""Metadata extraction helpers."""

from pathlib import Path


def extract_metadata(path: Path, page_blocks: list[tuple[int | None, str]]) -> dict[str, object]:
    """Extract evidence-ready document metadata from parsed content."""
    non_empty_pages = [page for page, text in page_blocks if text.strip()]
    total_chars = sum(len(text) for _, text in page_blocks)
    return {
        "source_name": path.name,
        "file_extension": path.suffix.lower(),
        "page_count": len(page_blocks),
        "non_empty_page_count": len(non_empty_pages),
        "total_characters": total_chars,
    }
