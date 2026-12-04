"""Retrieval contracts for chunks, citations, and evidence."""

from pydantic import BaseModel, Field


class Citation(BaseModel):
    """Citation contract for evidence references."""

    source: str
    page: int | None = None
    chunk_id: str
    score: float


class RetrievedChunk(BaseModel):
    """Retrieved chunk enriched with ranking metadata."""

    document_id: str
    chunk_id: str
    source: str
    page: int | None = None
    chunk_index: int
    content: str
    retrieval_score: float
    rerank_score: float | None = None
    metadata: dict[str, object] = Field(default_factory=dict)


class EvidenceObject(BaseModel):
    """Evidence payload consumed by answer-generation layers."""

    citations: list[Citation]
    retrieved_chunks: list[RetrievedChunk]


class RetrievalResult(BaseModel):
    """Retrieval output with evidence-rich references."""

    query: str
    top_chunks: list[RetrievedChunk]
    evidence: EvidenceObject
