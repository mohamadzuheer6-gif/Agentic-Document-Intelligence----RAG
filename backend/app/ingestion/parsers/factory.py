"""Parser selection by content type and extension."""

from collections.abc import Callable
from pathlib import Path

from app.ingestion.parsers.docx_parser import parse_docx
from app.ingestion.parsers.pdf_parser import parse_pdf
from app.ingestion.parsers.txt_parser import parse_txt
from app.ingestion.parsers.xlsx_parser import parse_xlsx

ParserCallable = Callable[[Path], list[tuple[int | None, str]]]

_PARSERS: dict[str, tuple[str, ParserCallable]] = {
    ".pdf": ("pdf", parse_pdf),
    ".docx": ("docx", parse_docx),
    ".txt": ("txt", parse_txt),
    ".xlsx": ("xlsx", parse_xlsx),
}


def resolve_parser(path: Path) -> tuple[str, ParserCallable]:
    """Resolve parser by file suffix."""
    suffix = path.suffix.lower()
    parser_info = _PARSERS.get(suffix)
    if parser_info is None:
        raise ValueError(f"Unsupported document type: {suffix}")
    return parser_info
