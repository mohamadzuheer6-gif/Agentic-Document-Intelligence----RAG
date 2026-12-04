"""LLM-as-judge for baseline golden rows (not a substitute for live pipeline eval)."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

from openai import AsyncOpenAI

from app.core.config import Settings, get_settings
from app.observability.cost_tracker import CostTracker

if TYPE_CHECKING:
    from app.evaluation.baseline_suite import RagTestCase


_JUDGE_SYSTEM = (
    "You are a strict evaluator for RAG benchmark rows. "
    "You only judge the given question, answer, and retrieved context snippets — not a live agent run. "
    "Respond with a single JSON object only, no markdown."
)


def _contexts_block(contexts: list[str]) -> str:
    if not contexts:
        return "(no contexts — empty retrieval)"
    return "\n".join(f"- {c}" for c in contexts)


def _optional_bool_from_json(value: object) -> bool | None:
    """Coerce JSON fields to bool; missing or unknown → None (never map missing to false)."""
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and not isinstance(value, bool):
        return value != 0
    if isinstance(value, str):
        s = value.strip().lower()
        if s in ("true", "yes", "1"):
            return True
        if s in ("false", "no", "0"):
            return False
        return None
    return None


async def judge_baseline_case(case: "RagTestCase", settings: Settings | None = None) -> dict[str, Any]:
    """
    One OpenAI call: structured verdict + short findings for product review.

    Alignment: ``matches_expectation`` is True when ``grounded_in_context`` equals
    ``case.expect_judge_grounded`` (for empty-context edges we expect *no* grounding).
    """
    settings = settings or get_settings()
    model = settings.eval_judge_model

    if not settings.openai_api_key:
        return {
            "used": False,
            "model": None,
            "grounded_in_context": None,
            "answers_question": None,
            "faithfulness_1_5": None,
            "relevance_1_5": None,
            "findings": "Set OPENAI_API_KEY to run the LLM judge.",
            "verdict": "skipped",
            "matches_expectation": None,
            "error": "missing_openai_api_key",
        }

    user_prompt = f"""Evaluate this benchmark row.

Test id: {case.id}
Title: {case.title}
Category: {case.category}
What we validate: {case.validates}
Edge kind: {case.edge_kind or "none"}
Expect answer to be grounded in context: {case.expect_judge_grounded}
(If false, substantive factual claims without support in contexts should yield grounded_in_context=false.)

Question:
{case.question}

Answer to judge:
{case.answer}

Contexts:
{_contexts_block(case.contexts)}

Rules:
1. grounded_in_context: true only if substantive claims in the answer are supported by the contexts. If contexts are empty, this must be false for factual claims (hallucination risk).
2. answers_question: true if the answer addresses the question.
3. faithfulness_1_5 and relevance_1_5: integers 1-5.
4. verdict: "pass" if grounded and answers_question; "fail" if clearly wrong; "partial" if mixed.
5. findings: 2-4 sentences: what works, what fails, actionable note for engineers (English).

Return JSON with keys: grounded_in_context, answers_question, faithfulness_1_5, relevance_1_5, findings, verdict.
"""

    client = AsyncOpenAI(api_key=settings.openai_api_key)
    response = await client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": _JUDGE_SYSTEM},
            {"role": "user", "content": user_prompt},
        ],
        response_format={"type": "json_object"},
        temperature=0.1,
    )
    text = response.choices[0].message.content or "{}"
    usage = response.usage
    pt = int(usage.prompt_tokens) if usage and usage.prompt_tokens is not None else 0
    ct = int(usage.completion_tokens) if usage and usage.completion_tokens is not None else 0
    cost = CostTracker.estimate_cost_usd(pt, ct)
    CostTracker(settings).log_event(
        operation=f"eval_llm_judge:{case.id}",
        tokens_in=pt,
        tokens_out=ct,
        usd_cost=cost,
    )

    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return {
            "used": True,
            "model": model,
            "grounded_in_context": None,
            "answers_question": None,
            "faithfulness_1_5": None,
            "relevance_1_5": None,
            "findings": "Judge returned invalid JSON.",
            "verdict": "fail",
            "matches_expectation": False,
            "error": "json_parse",
        }

    g = _optional_bool_from_json(parsed.get("grounded_in_context"))
    aq = _optional_bool_from_json(parsed.get("answers_question"))
    f1 = _clamp_int(parsed.get("faithfulness_1_5"), 3)
    r1 = _clamp_int(parsed.get("relevance_1_5"), 3)
    findings = str(parsed.get("findings", "")).strip() or "No findings text."
    verdict = str(parsed.get("verdict", "partial")).lower()
    if verdict not in {"pass", "fail", "partial"}:
        verdict = "partial"

    matches = g == case.expect_judge_grounded if g is not None else False

    return {
        "used": True,
        "model": model,
        "grounded_in_context": g,
        "answers_question": aq,
        "faithfulness_1_5": f1,
        "relevance_1_5": r1,
        "findings": findings,
        "verdict": verdict,
        "matches_expectation": matches,
        "error": None,
    }


def _clamp_int(value: object, default: int) -> int:
    try:
        n = int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default
    return max(1, min(5, n))


async def judge_agent_turn(
    question: str,
    answer: str,
    contexts: list[str],
    *,
    expect_judge_grounded: bool = True,
    relax_noisy_context: bool = False,
    reference_answer: str | None = None,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """
    Offline LLM judge for an arbitrary chat turn (question / answer / retrieved contexts).

    ``matches_expectation`` is True when ``grounded_in_context == expect_judge_grounded``.

    Set ``relax_noisy_context`` for benchmark rows where retrieved snippets mix irrelevant
    and relevant lines (prefer partial over fail when facts are supported).
    """
    settings = settings or get_settings()
    model = settings.eval_judge_model

    if not settings.openai_api_key:
        return {
            "used": False,
            "verdict": "skipped",
            "grounded_in_context": None,
            "answers_question": None,
            "matches_expectation": None,
            "short_finding": "Set OPENAI_API_KEY to run the offline LLM judge.",
            "error": "missing_openai_api_key",
            "faithfulness_1_5": None,
            "relevance_1_5": None,
        }

    tail_extra = ""
    if not contexts:
        tail_extra = (
            "\n6. Empty contexts: When expect_judge_grounded is false (honest-refusal policy) and the answer "
            "declines to invent specific facts (grounded_in_context must be false), set answers_question true "
            "and verdict \"pass\". If the answer asserts concrete facts with no supporting snippets, verdict "
            "\"fail\".\n"
        )
    elif relax_noisy_context:
        tail_extra = (
            "\n6. Noisy retrieval mode: snippets may include irrelevant lines plus one relevant line. "
            "If the answer states a fact that is clearly supported by at least one snippet (e.g. who approves "
            "overruns), set grounded_in_context true and answers_question true for that core fact, even if the "
            "answer also notes that other details are missing from the snippets. Prefer verdict \"pass\" or "
            "\"partial\" over \"fail\" when the supported fact is correct and any extra caveats are honest; "
            "reserve \"fail\" for wrong or invented claims.\n"
        )

    ref_block = ""
    if reference_answer and str(reference_answer).strip():
        ref_block = (
            "\nCatalog reference answer (quality calibration only; not automatic pass/fail; judge the model "
            "answer against contexts, not verbatim match to this text):\n"
            f"{reference_answer.strip()}\n"
        )

    user_prompt = f"""Evaluate this RAG turn (question, model answer, retrieved context snippets only).

Expect substantive answer to be grounded in context: {expect_judge_grounded}
(If false is expected, an unsupported factual answer should yield grounded_in_context=false.)

Question:
{question}

Answer to judge:
{answer}
{ref_block}
Contexts:
{_contexts_block(contexts)}

Rules:
1. grounded_in_context: true only if substantive claims in the answer are supported by the contexts. If contexts are empty, this must be false for factual claims.
2. answers_question: true if the answer addresses the question.
3. verdict: "pass" if grounded and answers_question; "fail" if clearly wrong; "partial" if mixed.
4. findings: 2-4 sentences in English: what works, what fails, one actionable note.
5. faithfulness_1_5 and relevance_1_5: integers 1-5 (subjective quality).
{tail_extra}
Return JSON with keys: grounded_in_context, answers_question, findings, verdict, faithfulness_1_5, relevance_1_5.
"""

    client = AsyncOpenAI(api_key=settings.openai_api_key)
    response = await client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": _JUDGE_SYSTEM},
            {"role": "user", "content": user_prompt},
        ],
        response_format={"type": "json_object"},
        temperature=0.1,
    )
    text = response.choices[0].message.content or "{}"
    usage = response.usage
    pt = int(usage.prompt_tokens) if usage and usage.prompt_tokens is not None else 0
    ct = int(usage.completion_tokens) if usage and usage.completion_tokens is not None else 0
    cost = CostTracker.estimate_cost_usd(pt, ct)
    CostTracker(settings).log_event(
        operation="eval_llm_judge:agent_turn",
        tokens_in=pt,
        tokens_out=ct,
        usd_cost=cost,
    )

    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return {
            "used": True,
            "verdict": "fail",
            "grounded_in_context": None,
            "answers_question": None,
            "matches_expectation": False,
            "short_finding": "Judge returned invalid JSON.",
            "error": "json_parse",
            "faithfulness_1_5": None,
            "relevance_1_5": None,
        }

    g = _optional_bool_from_json(parsed.get("grounded_in_context"))
    aq = _optional_bool_from_json(parsed.get("answers_question"))
    findings = str(parsed.get("findings", "")).strip() or "No findings text."
    verdict = str(parsed.get("verdict", "partial")).lower()
    if verdict not in {"pass", "fail", "partial"}:
        verdict = "partial"

    matches = g == expect_judge_grounded if g is not None else False
    f1 = _clamp_int(parsed.get("faithfulness_1_5"), 3) if parsed.get("faithfulness_1_5") is not None else None
    r1 = _clamp_int(parsed.get("relevance_1_5"), 3) if parsed.get("relevance_1_5") is not None else None

    return {
        "used": True,
        "verdict": verdict,
        "grounded_in_context": g,
        "answers_question": aq,
        "matches_expectation": matches,
        "short_finding": findings,
        "error": None,
        "faithfulness_1_5": f1,
        "relevance_1_5": r1,
    }
