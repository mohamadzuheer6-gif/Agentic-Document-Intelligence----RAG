"""TXT parser implementation."""

from pathlib import Path


def parse_txt(path: Path) -> list[tuple[int | None, str]]:
    """Parse TXT file into one page-like block."""
    content = path.read_text(encoding="utf-8", errors="ignore")
    return [(None, content)]
