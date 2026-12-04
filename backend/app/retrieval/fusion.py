"""Reciprocal rank fusion for hybrid retrieval candidate lists."""

from __future__ import annotations

from app.retrieval.schemas import RetrievedChunk

# Standard RRF constant (Cormack et al. style); fixed for deterministic fusion.
RRF_K: int = 60


def reciprocal_rank_fusion(
    ranked_lists: list[list[RetrievedChunk]],
    *,
    max_candidates: int,
    k: int = RRF_K,
) -> list[RetrievedChunk]:
    """
    Merge ranked chunk lists with RRF; assign normalized ``retrieval_score`` on each chunk (max=1.0).

    Ties broken by ``chunk_id`` ascending for stability.
    """
    scores: dict[str, float] = {}
    chunks_by_id: dict[str, RetrievedChunk] = {}
    for lst in ranked_lists:
        for rank, chunk in enumerate(lst, start=1):
            cid = chunk.chunk_id
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
            if cid not in chunks_by_id:
                chunks_by_id[cid] = chunk

    if not scores:
        return []

    sorted_ids = sorted(scores.keys(), key=lambda x: (-scores[x], x))[:max_candidates]
    mx = max(scores[cid] for cid in sorted_ids)
    out: list[RetrievedChunk] = []
    for cid in sorted_ids:
        base = chunks_by_id[cid]
        norm = scores[cid] / mx if mx > 0 else 0.0
        out.append(
            base.model_copy(
                update={
                    "retrieval_score": norm,
                    "rerank_score": None,
                }
            )
        )
    return out
