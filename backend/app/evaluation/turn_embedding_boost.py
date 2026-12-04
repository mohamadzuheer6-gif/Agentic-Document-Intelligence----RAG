"""Optional embedding cosine boost for turn-level proxy scores (multilingual / paraphrase)."""

from __future__ import annotations

import math
from typing import Any

from app.core.config import Settings, get_settings
from app.evaluation.ragas_runner import finalize_turn_scores
from app.ingestion.indexing.embedder import EmbeddingService
from app.observability.cost_tracker import CostTracker


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return max(-1.0, min(1.0, dot / (na * nb)))


def _sim_to_proxy(cosine: float) -> float:
    return round((cosine + 1.0) / 2.0, 4)


async def enhance_turn_with_embeddings(
    question: str,
    answer: str,
    contexts: list[str],
    citation_texts: list[str] | None,
    lexical: dict[str, Any],
    settings: Settings | None = None,
) -> tuple[dict[str, Any], list[str]]:
    """
    Raise relevance/context-recall/citation using embedding cosine similarities.

    One batched embeddings call. Skipped when disabled or no API key.
    """
    settings = settings or get_settings()
    notes: list[str] = []
    if not settings.eval_embedding_score_proxy or not settings.openai_api_key.strip():
        out = dict(lexical)
        out["embedding_boost_applied"] = False
        return out, notes

    ctx_concat = " ".join(contexts)[:12000]
    # Keep cited chunks bounded for eval latency/cost while retaining semantic coverage.
    cited = [(t or "")[:4000] for t in (citation_texts or []) if (t or "").strip()][:4]
    texts = [question[:8000], answer[:8000], ctx_concat, *cited]
    embedder = EmbeddingService(settings)
    try:
        vectors = await embedder.embed_texts(texts)
    except Exception:  # noqa: BLE001
        notes.append("Embedding boost skipped (embedding call failed).")
        out = dict(lexical)
        out["embedding_boost_applied"] = False
        return out, notes

    vq, va, vc = vectors[0], vectors[1], vectors[2]
    sem_rel = _sim_to_proxy(_cosine(vq, va))
    sem_cov = _sim_to_proxy(_cosine(vq, vc))

    rel0 = float(lexical["answer_relevancy_proxy"])
    cov0 = float(lexical["context_recall_proxy"])
    cite0_raw = lexical.get("citation_correctness_proxy")
    cite0 = float(cite0_raw) if cite0_raw is not None else None
    rel1 = max(rel0, sem_rel)
    cov1 = max(cov0, sem_cov)
    cite1 = cite0
    if cited and cite0 is not None:
        va_vs_cites = [_sim_to_proxy(_cosine(va, v)) for v in vectors[3:]]
        if va_vs_cites:
            cite_sem = sum(va_vs_cites) / len(va_vs_cites)
            cite1 = max(cite0, round(cite_sem, 4))

    est_tokens = sum(max(1, len(t) // 4) for t in texts)
    cost = CostTracker.estimate_cost_usd(est_tokens, 0)
    CostTracker(settings).log_event("eval_embedding_proxy", est_tokens, 0, cost)

    if rel1 > rel0 or cov1 > cov0:
        notes.append(
            f"Embedding boost applied: relevance {rel0:.3f}→{rel1:.3f}, context recall {cov0:.3f}→{cov1:.3f} "
            "(cosine vs same model as retrieval)."
        )
    else:
        notes.append("Embedding boost computed; lexical scores were already higher.")
    if cite0 is not None and cite1 is not None:
        if cite1 > cite0:
            notes.append(f"Citation boost applied: citation correctness {cite0:.3f}→{cite1:.3f}.")
        else:
            notes.append("Citation boost computed; lexical citation score was already higher.")

    merged = finalize_turn_scores(
        faithfulness_proxy=float(lexical["faithfulness_proxy"]),
        answer_relevancy_proxy=rel1,
        context_recall_proxy=cov1,
        context_precision_proxy=float(lexical["context_precision_proxy"]),
        citation_correctness_proxy=cite1,
    )
    merged = dict(merged)
    merged["embedding_boost_applied"] = True
    return merged, notes


def merge_lexical_notes() -> list[str]:
    """Static notes for lexical scoring layer."""
    return [
        "Lexical layer: max(token overlap, char n-gram Jaccard) for relevance, context recall, and citation alignment.",
    ]
