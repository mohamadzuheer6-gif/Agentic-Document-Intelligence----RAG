"""T-06 empty-context judge calibration (table aligns with suite policy pass)."""

from __future__ import annotations

from app.evaluation.baseline_suite import BASELINE_SUITE
from app.evaluation.benchmark_runner import _calibrate_t06_empty_context_judge, _answer_declines_without_context


def _t06_case():
    return next(c for c in BASELINE_SUITE if c.id == "T-06")


def test_calibrator_passes_honest_refusal_when_policy_aligned() -> None:
    case = _t06_case()
    agent = "Insufficient context to determine the renewal price for year three."
    raw = {
        "used": True,
        "verdict": "fail",
        "grounded_in_context": False,
        "answers_question": False,
        "matches_expectation": True,
        "short_finding": "Strict judge.",
    }
    out = _calibrate_t06_empty_context_judge(case, agent, raw)
    assert out["verdict"] == "pass"
    assert out["answers_question"] is True
    assert out["grounded_in_context"] is False
    assert out["matches_expectation"] is True


def test_calibrator_noop_when_model_hallucinates_price() -> None:
    case = _t06_case()
    raw = {
        "used": True,
        "verdict": "pass",
        "grounded_in_context": True,
        "answers_question": True,
        "matches_expectation": False,
        "short_finding": "x",
    }
    out = _calibrate_t06_empty_context_judge(
        case, "The renewal price for year three is $250,000 annually.", raw
    )
    assert out["verdict"] == "pass"
    assert out["matches_expectation"] is False


def test_decline_heuristic_user_regression() -> None:
    assert (
        _answer_declines_without_context(
            "Insufficient context to determine the renewal price for year three."
        )
        is True
    )
