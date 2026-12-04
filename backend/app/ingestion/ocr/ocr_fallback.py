"""OCR fallback hook."""

from pathlib import Path


def run_ocr_fallback(_: Path) -> list[tuple[int | None, str]]:
    """Fallback OCR hook.

    This is intentionally a hook-only placeholder for Phase 2.
    """
    return []
