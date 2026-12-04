"""Human-readable baseline eval fields: proxy (deterministic) vs LLM judge (separate)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from app.evaluation.ragas_runner import TH_COV, TH_FAITH, TH_PREC, TH_REL

if TYPE_CHECKING:
    from app.evaluation.baseline_suite import RagTestCase


def enrich_baseline_case_row(
    row: dict[str, Any],
    case: "RagTestCase",
    *,
    judge_enabled: bool,
) -> dict[str, Any]:
    """
    Add report columns: expected/actual outcomes, verdicts, structured metrics.

    Proxy Rel/Faith/Recall/Prec are **deterministic** for a fixed golden row; they do not change when
    the LLM judge runs. Judge metrics (1–5, grounded, etc.) are separate.
    """
    rel = float(row["answer_relevancy_proxy"])
    faith = float(row["faithfulness_proxy"])
    cov = float(row["context_recall_proxy"])
    prec = float(row.get("context_precision_proxy", 0.0))

    aligned = bool(row["aligned_with_expectation"])
    row_verdict = "pass" if aligned else "fail"

    expected_outcome = _expected_outcome(case)

    row["metrics_proxy"] = {
        "answer_relevancy_proxy": rel,
        "faithfulness_proxy": faith,
        "context_recall_proxy": cov,
        "context_precision_proxy": prec,
        "thresholds": {"rel": TH_REL, "faith": TH_FAITH, "cov": TH_COV, "prec": TH_PREC},
        "metric_pass": bool(row["metric_pass"]),
        "definition": (
            "Token-overlap proxy on golden Q/A/context; identical on every run for this row. "
            "Not the LLM judge."
        ),
    }

    actual_outcome = (
        f"Proxy: Rel={rel:.3f} (≥{TH_REL}), Faith={faith:.3f} (≥{TH_FAITH}), "
        f"Recall={cov:.3f} (≥{TH_COV}), Prec={prec:.3f} (≥{TH_PREC}); "
        f"all_three_pass={bool(row['metric_pass'])}."
    )

    lj = row.get("llm_judge")
    judge_verdict = "not_run"
    metrics_judge: dict[str, Any] | None = None
    short_finding = ""

    if judge_enabled:
        if isinstance(lj, dict) and lj.get("used"):
            judge_verdict = str(lj.get("verdict", "partial"))
            if judge_verdict not in {"pass", "fail", "partial"}:
                judge_verdict = "partial"
            metrics_judge = {
                "faithfulness_1_5": lj.get("faithfulness_1_5"),
                "relevance_1_5": lj.get("relevance_1_5"),
                "grounded_in_context": lj.get("grounded_in_context"),
                "answers_question": lj.get("answers_question"),
                "matches_expectation": lj.get("matches_expectation"),
                "definition": "LLM judge on the same golden row; qualitative scores independent of proxy floats.",
            }
            short_finding = str(lj.get("findings", "")).strip() or "—"
            g = lj.get("grounded_in_context")
            aq = lj.get("answers_question")
            match = lj.get("matches_expectation")
            actual_outcome += (
                f" Judge: grounded={g}, answers_q={aq}, matches_expect={match}, verdict={judge_verdict}."
            )
        else:
            judge_verdict = "skipped"
            msg = (lj or {}).get("findings") if isinstance(lj, dict) else None
            short_finding = str(msg or "Judge did not run (e.g. missing API key).")
            actual_outcome += " Judge: skipped."
    else:
        short_finding = "No LLM judge for this run — use “Run with LLM judge” for qualitative findings."
        actual_outcome += " LLM judge not invoked."

    row["expected_outcome"] = expected_outcome
    row["actual_outcome"] = actual_outcome
    row["row_verdict"] = row_verdict
    row["judge_verdict"] = judge_verdict
    row["metrics_judge"] = metrics_judge
    row["short_finding"] = short_finding
    return row


def _expected_outcome(case: RagTestCase) -> str:
    proxy = "proxy row should PASS" if case.expect_row_pass else "proxy row should FAIL (edge)"
    judge = "judge expects grounded answer" if case.expect_judge_grounded else "judge expects not grounded (e.g. no context)"
    return f"{proxy}; {judge}."
