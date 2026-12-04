"""Tests for benchmark suite aggregate row pass logic."""

from __future__ import annotations

from dataclasses import dataclass

from app.evaluation.baseline_suite import BASELINE_SUITE
from app.evaluation.benchmark_runner import _normalize_benchmark_mode, benchmark_suite_row_passes


def _case(tid: str):
    return next(c for c in BASELINE_SUITE if c.id == tid)


@dataclass
class _BenchSettings:
    benchmark_retrieval_mode: str = "isolated"


def test_normalize_benchmark_mode_accepts_legacy_names() -> None:
    s = _BenchSettings()
    assert _normalize_benchmark_mode("synthetic", s) == "isolated"
    assert _normalize_benchmark_mode("live", s) == "e2e"
    assert _normalize_benchmark_mode("e2e", s) == "e2e"
    assert _normalize_benchmark_mode(None, _BenchSettings(benchmark_retrieval_mode="live")) == "e2e"


def test_t06_edge_passes_when_matches_expectation_despite_partial_verdict() -> None:
    row = {
        "execution_status": "success",
        "test_id": "T-06",
        "judge": {"used": True, "verdict": "partial", "matches_expectation": True},
    }
    assert benchmark_suite_row_passes(row, _case("T-06")) is True


def test_t06_edge_fails_when_matches_expectation_false() -> None:
    row = {
        "execution_status": "success",
        "test_id": "T-06",
        "judge": {"used": True, "verdict": "pass", "matches_expectation": False},
    }
    assert benchmark_suite_row_passes(row, _case("T-06")) is False


def test_normal_row_requires_matches_expectation_and_pass_or_partial_verdict() -> None:
    case = _case("T-01")
    ok = {
        "execution_status": "success",
        "test_id": "T-01",
        "judge": {"used": True, "verdict": "pass", "matches_expectation": True},
    }
    assert benchmark_suite_row_passes(ok, case) is True
    partial_ok = {
        "execution_status": "success",
        "test_id": "T-01",
        "judge": {"used": True, "verdict": "partial", "matches_expectation": True},
    }
    assert benchmark_suite_row_passes(partial_ok, case) is True
    bad_verdict = {**ok, "judge": {**ok["judge"], "verdict": "fail"}}
    assert benchmark_suite_row_passes(bad_verdict, case) is False
    bad_match = {**ok, "judge": {**ok["judge"], "matches_expectation": False}}
    assert benchmark_suite_row_passes(bad_match, case) is False


def test_t07_relaxed_bar_allows_partial_when_answers_question() -> None:
    """Noisy-context row: partial grounding is acceptable if the answer stays on-topic."""
    row = {
        "execution_status": "success",
        "test_id": "T-07",
        "judge": {
            "used": True,
            "verdict": "partial",
            "matches_expectation": False,
            "answers_question": True,
        },
    }
    assert benchmark_suite_row_passes(row, _case("T-07")) is True


def test_t07_relaxed_bar_fails_when_not_answering_question() -> None:
    row = {
        "execution_status": "success",
        "test_id": "T-07",
        "judge": {
            "used": True,
            "verdict": "partial",
            "matches_expectation": False,
            "answers_question": False,
        },
    }
    assert benchmark_suite_row_passes(row, _case("T-07")) is False


def test_t07_relaxed_bar_allows_fail_verdict_when_still_on_topic() -> None:
    """Judge may emit fail on grounding strictness; noisy-row suite still passes if on-topic."""
    row = {
        "execution_status": "success",
        "test_id": "T-07",
        "judge": {
            "used": True,
            "verdict": "fail",
            "matches_expectation": False,
            "answers_question": True,
        },
    }
    assert benchmark_suite_row_passes(row, _case("T-07")) is True


def test_strict_row_still_fails_when_matches_expectation_false_even_if_partial() -> None:
    row = {
        "execution_status": "success",
        "test_id": "T-01",
        "judge": {
            "used": True,
            "verdict": "partial",
            "matches_expectation": False,
            "answers_question": True,
        },
    }
    assert benchmark_suite_row_passes(row, _case("T-01")) is False
