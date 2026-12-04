"""Text chunking primitives."""

from dataclasses import dataclass


@dataclass(slots=True)
class ChunkResult:
    """Chunk output with citation metadata."""

    chunk_index: int
    content: str
    source_name: str
    page_number: int | None
    start_char: int
    end_char: int
    metadata: dict[str, object]


def chunk_page_blocks(
    page_blocks: list[tuple[int | None, str]],
    source_name: str,
    chunk_size: int,
    chunk_overlap: int,
) -> list[ChunkResult]:
    """Split page blocks into overlapping chunks."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and < chunk_size")

    chunks: list[ChunkResult] = []
    step = chunk_size - chunk_overlap
    chunk_index = 0
    for page_number, text in page_blocks:
        if not text.strip():
            continue
        cursor = 0
        while cursor < len(text):
            end = min(len(text), cursor + chunk_size)
            content = text[cursor:end]
            chunks.append(
                ChunkResult(
                    chunk_index=chunk_index,
                    content=content,
                    source_name=source_name,
                    page_number=page_number,
                    start_char=cursor,
                    end_char=end,
                    metadata={
                        "source_name": source_name,
                        "page_number": page_number,
                        "chunk_index": chunk_index,
                        "char_range": [cursor, end],
                    },
                )
            )
            chunk_index += 1
            if end == len(text):
                break
            cursor += step
    return chunks
