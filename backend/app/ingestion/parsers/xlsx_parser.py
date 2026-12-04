"""XLSX parser implementation."""

from pathlib import Path

from openpyxl import load_workbook


def parse_xlsx(path: Path) -> list[tuple[int | None, str]]:
    """Parse XLSX rows into sheet-indexed text blocks."""
    workbook = load_workbook(filename=str(path), read_only=True, data_only=True)
    blocks: list[tuple[int | None, str]] = []
    for sheet_index, sheet in enumerate(workbook.worksheets, start=1):
        lines: list[str] = []
        for row in sheet.iter_rows(values_only=True):
            cell_values = [str(cell) for cell in row if cell is not None]
            if cell_values:
                lines.append(" | ".join(cell_values))
        blocks.append((sheet_index, "\n".join(lines)))
    return blocks
