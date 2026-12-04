"""JSON boolean coercion for LLM judge outputs."""

from __future__ import annotations

from app.evaluation.llm_judge import _optional_bool_from_json


def test_optional_bool_missing_is_none() -> None:
    assert _optional_bool_from_json(None) is None


def test_optional_bool_passthrough() -> None:
    assert _optional_bool_from_json(True) is True
    assert _optional_bool_from_json(False) is False


def test_optional_bool_strings() -> None:
    assert _optional_bool_from_json("true") is True
    assert _optional_bool_from_json("FALSE") is False
    assert _optional_bool_from_json("maybe") is None
