"""Ragas evaluation harness."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from app.evaluation.baseline_suite import RagTestCase


def _tokens(text: str) -> set[str]:
    return {t for t in re.findall(r"[A-Za-z0-9\u0590-\u05FF]{3,}", text.lower())}


def _normalize_unicode(text: str) -> str:
    return unicodedata.normalize("NFC", text).lower()


def _char_ngram_jaccard(a: str, b: str, n: int, *, max_chars: int = 8000) -> float:
    """Character n-gram Jaccard on normalized text; helps short questions and paraphrase."""
    a = _normalize_unicode(a)[:max_chars]
    b = _normalize_unicode(b)[:max_chars]
    if len(a) < n or len(b) < n:
        return 0.0

    def ngrams(s: str) -> set[str]:
        return {s[i : i + n] for i in range(len(s) - n + 1)}

    A, B = ngrams(a), ngrams(b)
    if not A or not B:
        return 0.0
    inter = len(A & B)
    union = len(A | B)
    return inter / union if union else 0.0


def _char_overlap_boost(a: str, b: str) -> float:
    """Max of bigram and trigram Jaccard (cheap; no API)."""
    return max(_char_ngram_jaccard(a, b, 2), _char_ngram_jaccard(a, b, 3))


def _ratio(num: int, den: int) -> float:
    return (num / den) if den > 0 else 0.0


def _avg(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


TH_REL = 0.6
TH_FAITH = 0.6
TH_COV = 0.55
TH_PREC = 0.45
TH_CITE = 0.5


def context_precision_proxy(answer: str, contexts: list[str]) -> float:
    """Share of answer overlap concentrated in the top reranked chunk vs all retrieved chunks."""
    if not contexts:
        return 0.0
    a_tokens = _tokens(answer)
    top_tokens = _tokens(contexts[0])
    all_union: set[str] = set()
    for c in contexts:
        all_union |= _tokens(c)
    in_top = len(a_tokens & top_tokens)
    in_all = len(a_tokens & all_union)
    if in_all == 0:
        return 0.0
    return round(in_top / in_all, 4)


def citation_correctness_proxy(answer: str, citation_texts: list[str]) -> float | None:
    """Overlap of answer with cited chunk bodies: max(token ratio, char n-gram) per citation."""
    if not citation_texts:
        return None
    a_tokens = _tokens(answer)
    if not a_tokens:
        return 0.0
    scores: list[float] = []
    for ct in citation_texts:
        tok = _ratio(len(a_tokens & _tokens(ct)), len(a_tokens))
        char_b = _char_overlap_boost(answer, ct)
        scores.append(max(tok, char_b))
    return round(sum(scores) / len(scores), 4)


def finalize_turn_scores(
    *,
    faithfulness_proxy: float,
    answer_relevancy_proxy: float,
    context_recall_proxy: float,
    context_precision_proxy: float,
    citation_correctness_proxy: float | None,
) -> dict[str, object]:
    """Build metric cards and overall_pass from scalar proxies."""
    pass_rel = float(answer_relevancy_proxy) >= TH_REL
    pass_faith = float(faithfulness_proxy) >= TH_FAITH
    pass_cov = float(context_recall_proxy) >= TH_COV
    pass_prec = float(context_precision_proxy) >= TH_PREC
    pass_cite = True if citation_correctness_proxy is None else (float(citation_correctness_proxy) >= TH_CITE)

    core_three = pass_rel and pass_faith and pass_cov
    overall = core_three and pass_prec and pass_cite

    cards: list[dict[str, object]] = [
        {
            "key": "faithfulness",
            "label": "Faithfulness",
            "score": faithfulness_proxy,
            "threshold": TH_FAITH,
            "passed": pass_faith,
        },
        {
            "key": "answer_relevance",
            "label": "Answer relevance",
            "score": answer_relevancy_proxy,
            "threshold": TH_REL,
            "passed": pass_rel,
        },
        {
            "key": "context_recall",
            "label": "Context recall",
            "score": context_recall_proxy,
            "threshold": TH_COV,
            "passed": pass_cov,
        },
        {
            "key": "context_precision",
            "label": "Context precision",
            "score": context_precision_proxy,
            "threshold": TH_PREC,
            "passed": pass_prec,
        },
    ]
    if citation_correctness_proxy is not None:
        cards.append(
            {
                "key": "citation_correctness",
                "label": "Citation correctness",
                "score": citation_correctness_proxy,
                "threshold": TH_CITE,
                "passed": pass_cite,
            }
        )

    return {
        "faithfulness_proxy": faithfulness_proxy,
        "answer_relevancy_proxy": answer_relevancy_proxy,
        "context_recall_proxy": context_recall_proxy,
        "context_precision_proxy": context_precision_proxy,
        "citation_correctness_proxy": citation_correctness_proxy,
        "overall_pass": overall,
        "metric_cards": cards,
    }


def score_turn_for_ui(
    question: str,
    answer: str,
    contexts: list[str],
    *,
    citation_texts: list[str] | None = None,
) -> dict[str, object]:
    """
    Product-facing proxy scores for one agent turn (deterministic; works without ragas).

    Uses max(token overlap, char n-gram Jaccard) for relevance and context recall to reduce
    false negatives on short or paraphrased answers. Call :func:`enhance_turn_with_embeddings` for
    optional semantic boosting when OPENAI_API_KEY is set.
    """
    base = score_single_qa(question, answer, contexts)
    prec = context_precision_proxy(answer, contexts)
    cite = citation_correctness_proxy(answer, citation_texts or [])

    return finalize_turn_scores(
        faithfulness_proxy=float(base["faithfulness_proxy"]),
        answer_relevancy_proxy=float(base["answer_relevancy_proxy"]),
        context_recall_proxy=float(base["context_recall_proxy"]),
        context_precision_proxy=prec,
        citation_correctness_proxy=cite,
    )


def score_single_qa(question: str, answer: str, contexts: list[str]) -> dict[str, float | bool]:
    """One QA row: token overlap blended with char n-grams; ``pass`` = all three sub-metrics pass."""
    q_tokens = _tokens(question)
    a_tokens = _tokens(answer)
    ctx_text = " ".join(contexts)
    ctx_tokens = _tokens(ctx_text)

    rel_tok = _ratio(len(q_tokens & a_tokens), len(q_tokens)) if q_tokens else 0.0
    rel_char = _char_overlap_boost(question, answer)
    relevancy = max(rel_tok, rel_char)

    faithfulness = _ratio(len(a_tokens & ctx_tokens), len(a_tokens))

    cov_tok = _ratio(len(q_tokens & ctx_tokens), len(q_tokens)) if q_tokens else 0.0
    cov_char = _char_overlap_boost(question, ctx_text)
    coverage = max(cov_tok, cov_char)

    pass_rel = relevancy >= TH_REL
    pass_faith = faithfulness >= TH_FAITH
    pass_cov = coverage >= TH_COV
    row_pass = pass_rel and pass_faith and pass_cov

    return {
        "answer_relevancy_proxy": round(relevancy, 4),
        "faithfulness_proxy": round(faithfulness, 4),
        "context_recall_proxy": round(coverage, 4),
        "pass": row_pass,
    }


def _aggregate_metric_rows(
    relevancy_scores: list[float],
    faith_scores: list[float],
    coverage_scores: list[float],
) -> tuple[dict[str, Any], list[dict[str, Any]], bool]:
    metrics = {
        "answer_relevancy_proxy": round(_avg(relevancy_scores), 4),
        "faithfulness_proxy": round(_avg(faith_scores), 4),
        "context_recall_proxy": round(_avg(coverage_scores), 4),
        "question_count": len(relevancy_scores),
        "answer_count": len(relevancy_scores),
        "context_count": len(relevancy_scores),
    }
    metric_rows = [
        {
            "metric": "answer_relevancy_proxy",
            "score": metrics["answer_relevancy_proxy"],
            "threshold": TH_REL,
            "pass": metrics["answer_relevancy_proxy"] >= TH_REL,
            "description": "How well answers reflect question intent keywords.",
        },
        {
            "metric": "faithfulness_proxy",
            "score": metrics["faithfulness_proxy"],
            "threshold": TH_FAITH,
            "pass": metrics["faithfulness_proxy"] >= TH_FAITH,
            "description": "How much answer vocabulary appears in retrieved context.",
        },
        {
            "metric": "context_recall_proxy",
            "score": metrics["context_recall_proxy"],
            "threshold": TH_COV,
            "pass": metrics["context_recall_proxy"] >= TH_COV,
            "description": "How much retrieved context covers the asked intent.",
        },
    ]
    overall_proxy = all(bool(row["pass"]) for row in metric_rows)
    return metrics, metric_rows, overall_proxy


class RagasHarness:
    """Thin wrapper for Ragas execution in later phases."""

    def run(self, questions: Sequence[str], answers: Sequence[str], contexts: Sequence[list[str]]) -> dict[str, object]:
        """
        Run evaluation metrics for RAG quality (aggregate over rows).

        If ragas is available we mark availability, but we still compute proxy metrics
        so local/dev environments always get actionable PASS/FAIL output.
        """
        q_list = list(questions)
        a_list = list(answers)
        c_list = list(contexts)
        if not q_list:
            return {"status": "empty", "ragas_available": False, "metrics": {}, "metric_rows": [], "overall_pass": False}

        n = min(len(q_list), len(a_list), len(c_list))
        q_list = q_list[:n]
        a_list = a_list[:n]
        c_list = c_list[:n]

        ragas_available = False
        try:
            import ragas  # noqa: F401

            ragas_available = True
        except Exception:  # noqa: BLE001
            ragas_available = False

        relevancy_scores: list[float] = []
        faith_scores: list[float] = []
        coverage_scores: list[float] = []

        for idx in range(n):
            s = score_single_qa(q_list[idx], a_list[idx], c_list[idx])
            relevancy_scores.append(float(s["answer_relevancy_proxy"]))
            faith_scores.append(float(s["faithfulness_proxy"]))
            coverage_scores.append(float(s["context_recall_proxy"]))

        metrics, metric_rows, overall_pass = _aggregate_metric_rows(relevancy_scores, faith_scores, coverage_scores)

        return {
            "status": "ready" if ragas_available else "proxy_ready",
            "ragas_available": ragas_available,
            "metrics": metrics,
            "metric_rows": metric_rows,
            "overall_pass": overall_pass,
        }

    def run_suite(self, cases: Sequence["RagTestCase"]) -> dict[str, object]:
        """Per-case proxy scores + expectation alignment (for fixed baseline catalog)."""
        case_list = list(cases)
        if not case_list:
            return {"status": "empty", "ragas_available": False, "metrics": {}, "metric_rows": [], "overall_pass": True, "case_results": []}

        ragas_available = False
        try:
            import ragas  # noqa: F401

            ragas_available = True
        except Exception:  # noqa: BLE001
            ragas_available = False

        case_results: list[dict[str, object]] = []
        relevancy_scores: list[float] = []
        faith_scores: list[float] = []
        coverage_scores: list[float] = []

        for c in case_list:
            s = score_single_qa(c.question, c.answer, c.contexts)
            prec = context_precision_proxy(c.answer, c.contexts)
            relevancy_scores.append(float(s["answer_relevancy_proxy"]))
            faith_scores.append(float(s["faithfulness_proxy"]))
            coverage_scores.append(float(s["context_recall_proxy"]))

            metric_pass = bool(s["pass"])
            aligned = metric_pass == c.expect_row_pass

            case_results.append(
                {
                    "id": c.id,
                    "title": c.title,
                    "category": c.category,
                    "validates": c.validates,
                    "edge_kind": c.edge_kind,
                    "expect_row_pass": c.expect_row_pass,
                    "expect_judge_grounded": c.expect_judge_grounded,
                    "answer_relevancy_proxy": s["answer_relevancy_proxy"],
                    "faithfulness_proxy": s["faithfulness_proxy"],
                    "context_recall_proxy": s["context_recall_proxy"],
                    "context_precision_proxy": round(prec, 4),
                    "metric_pass": metric_pass,
                    "aligned_with_expectation": aligned,
                }
            )

        metrics, metric_rows, _aggregate_ok = _aggregate_metric_rows(relevancy_scores, faith_scores, coverage_scores)
        suite_pass = all(bool(r["aligned_with_expectation"]) for r in case_results)

        return {
            "status": "ready" if ragas_available else "proxy_ready",
            "ragas_available": ragas_available,
            "metrics": metrics,
            "metric_rows": metric_rows,
            "overall_pass": suite_pass,
            "case_results": case_results,
            "aggregate_proxy_pass": _aggregate_ok,
        }
