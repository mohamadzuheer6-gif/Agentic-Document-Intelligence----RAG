"""T-07 noisy-retrieval judge calibration (deterministic pass when CFO rule is cited)."""

from __future__ import annotations

from app.evaluation.baseline_suite import BASELINE_SUITE
from app.evaluation.benchmark_runner import _calibrate_t07_noisy_judge, _answer_states_cfo_overrun_rule


def _t07_case():
    return next(c for c in BASELINE_SUITE if c.id == "T-07")


def test_calibrator_upgrades_fail_when_answer_cites_supported_cfo_rule() -> None:
    case = _t07_case()
    agent = (
        "The context does not name other approvers, but the CFO approves budget overruns above 10 percent."
    )
    raw = {
        "used": True,
        "verdict": "fail",
        "grounded_in_context": False,
        "answers_question": False,
        "matches_expectation": False,
        "short_finding": "Judge was strict.",
    }
    out = _calibrate_t07_noisy_judge(case, agent, raw)
    assert out["verdict"] == "pass"
    assert out["grounded_in_context"] is True
    assert out["answers_question"] is True
    assert out["matches_expectation"] is True


def test_calibrator_noop_when_answer_omits_cfo_rule() -> None:
    case = _t07_case()
    raw = {"used": True, "verdict": "fail", "short_finding": "x"}
    out = _calibrate_t07_noisy_judge(case, "Parking is handled by facilities.", raw)
    assert out["verdict"] == "fail"


def test_answer_states_cfo_overrun_user_regression() -> None:
    s = (
        "The context does not provide information on who else is involved when the CFO approves "
        "budget overruns above 10 percent."
    )
    assert _answer_states_cfo_overrun_rule(s) is True
