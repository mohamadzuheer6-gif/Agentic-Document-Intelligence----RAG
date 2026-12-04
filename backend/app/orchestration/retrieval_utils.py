"""Shared post-retrieval filtering for LangGraph search node and API responses."""

from __future__ import annotations

from app.retrieval.evidence_builder import build_evidence
from app.retrieval.schemas import RetrievalResult


def filter_retrieval_by_document_ids(
    retrieval: RetrievalResult,
    document_ids: list[str],
) -> RetrievalResult:
    """Restrict chunks to selected document IDs (same behavior as legacy execute_query)."""
    if not document_ids:
        return retrieval
    selected = [chunk for chunk in retrieval.top_chunks if chunk.document_id in set(document_ids)]
    return RetrievalResult(
        query=retrieval.query,
        top_chunks=selected,
        evidence=build_evidence(selected),
    )
