"""Evidence assembly utilities."""

from app.retrieval.schemas import Citation, EvidenceObject, RetrievedChunk


def build_evidence(chunks: list[RetrievedChunk]) -> EvidenceObject:
    """Assemble evidence object with citations and retrieved chunks."""
    citations = [
        Citation(
            source=chunk.source,
            page=chunk.page,
            chunk_id=chunk.chunk_id,
            score=chunk.rerank_score if chunk.rerank_score is not None else chunk.retrieval_score,
        )
        for chunk in chunks
    ]
    return EvidenceObject(citations=citations, retrieved_chunks=chunks)
