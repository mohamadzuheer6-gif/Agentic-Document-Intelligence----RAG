"""Reusable retrieval fixture data."""

from app.retrieval.schemas import RetrievedChunk


def sample_retrieved_chunks() -> list[RetrievedChunk]:
    """Build deterministic retrieved chunks for tests."""
    return [
        RetrievedChunk(
            document_id="doc-1",
            chunk_id="chunk-1",
            source="report_a.pdf",
            page=2,
            chunk_index=0,
            content="Quarterly revenue increased by 20 percent.",
            retrieval_score=0.72,
            metadata={"source_name": "report_a.pdf", "page_number": 2, "chunk_index": 0},
        ),
        RetrievedChunk(
            document_id="doc-2",
            chunk_id="chunk-2",
            source="report_b.pdf",
            page=5,
            chunk_index=1,
            content="Operating margin decreased due to infrastructure costs.",
            retrieval_score=0.63,
            metadata={"source_name": "report_b.pdf", "page_number": 5, "chunk_index": 1},
        ),
    ]
