"""LLM generation helpers for analysis outputs."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

from openai import AsyncOpenAI

from app.core.config import Settings, get_settings
from app.observability.cost_tracker import CostTracker
from app.retrieval.schemas import RetrievalResult


def _extract_query_keywords(query: str, limit: int = 5) -> list[str]:
    """Extract lightweight keywords from user query for answer grounding."""
    tokens = [token.strip(".,!?()[]{}:;\"'").lower() for token in query.split()]
    filtered = [token for token in tokens if len(token) >= 4]
    seen: set[str] = set()
    unique: list[str] = []
    for token in filtered:
        if token not in seen:
            seen.add(token)
            unique.append(token)
        if len(unique) >= limit:
            break
    return unique


def _extract_requested_item_count(query: str) -> int | None:
    """Detect if user asks for a specific number of items."""
    digit_match = re.search(r"\b([1-9]|10)\b", query)
    if digit_match:
        return int(digit_match.group(1))

    lowered = query.lower()
    hebrew_map = {
        "שלושה": 3,
        "שלוש": 3,
        "שלושת": 3,
        "שניים": 2,
        "שתי": 2,
        "שני": 2,
        "ארבעה": 4,
        "ארבע": 4,
        "חמישה": 5,
        "חמש": 5,
    }
    for key, value in hebrew_map.items():
        if key in query:
            return value

    english_map = {
        "one": 1,
        "two": 2,
        "three": 3,
        "four": 4,
        "five": 5,
    }
    for key, value in english_map.items():
        if re.search(rf"\b{key}\b", lowered):
            return value
    return None


def _build_question_alignment_instruction(query: str, operation: str, keywords: list[str]) -> str:
    """Build strict response-shape instructions to align answer with user wording."""
    requested_count = _extract_requested_item_count(query)
    keyword_text = ", ".join(keywords) if keywords else "n/a"

    base = (
        "Your response must read like a direct reply to the user's exact question, not a generic summary. "
        "Start with one explicit sentence that mirrors the user's request in natural language. "
        f"Use relevant query keywords naturally when supported: {keyword_text}. "
    )
    if requested_count is not None:
        base += (
            f"The user asked for {requested_count} items. Return exactly {requested_count} distinct items "
            "unless evidence is insufficient; in that case, state the gap explicitly. "
        )
    if operation == "action_items":
        base += "Each item must be concrete and evidence-grounded."
    return base


@dataclass(slots=True)
class GenerationResult:
    """LLM output plus token usage for observability."""

    payload: dict[str, object]
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    model: str


class AnalysisGenerator:
    """Generate structured analysis outputs from retrieved evidence."""

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        self._client = (
            AsyncOpenAI(api_key=self._settings.openai_api_key)
            if self._settings.openai_api_key
            else None
        )

    def _build_llm_prompt(
        self,
        operation: str,
        query: str,
        retrieval: RetrievalResult,
        *,
        artifact_context: str | None = None,
        conversation_history: str | None = None,
    ) -> str:
        chunks_text = "\n\n".join(
            [
                f"[{idx}] source={chunk.source} page={chunk.page} "
                f"retrieval_score={chunk.retrieval_score:.4f} rerank_score={chunk.rerank_score}\n{chunk.content}"
                for idx, chunk in enumerate(retrieval.top_chunks[:8], start=1)
            ]
        )
        schema_hint = {
            "ask": '{"answer": "string"}',
            "summarize": '{"summary": "string"}',
            "compare": '{"comparison": "string"}',
            "action_items": '{"action_items": ["string", "..."]}',
            "draft_external_action": '{"draft_title":"string","draft_body":"string","target_system":"pending_selection_or_slack_or_monday"}',
        }[operation]
        query_keywords = _extract_query_keywords(query=query)
        question_aware_instruction = _build_question_alignment_instruction(
            query=query,
            operation=operation,
            keywords=query_keywords,
        )
        draft_integration_hint = ""
        if operation == "draft_external_action":
            draft_integration_hint = (
                "For draft_external_action: set target_system to \"monday\" if the user asked for Monday.com "
                "(or Hebrew מאנדיי/מאנדיי), or \"slack\" for Slack; use \"pending_selection\" only if neither is clear. "
                "Put the full user-facing text (including numbered tasks if asked) in draft_body; use draft_title as a "
                "short headline. Nothing is sent automatically — this is approval-bound.\n"
            )
        artifact_block = ""
        if artifact_context and artifact_context.strip():
            artifact_block = (
                "\n\nPrior internal artifacts from earlier steps in this session "
                "(use only to inform structure or continuity; ground claims in retrieval evidence):\n"
                f"{artifact_context.strip()}\n"
            )
        history_block = ""
        if conversation_history and conversation_history.strip():
            history_block = (
                "\n\nPrior conversation in this thread (resolve pronouns and follow-ups using this; "
                "ground factual claims only in Retrieved context below, not in prior turns alone):\n"
                f"{conversation_history.strip()}\n"
            )
        return (
            "You are an enterprise document analyst. "
            "Return a concise, accurate response strictly grounded in provided context. "
            "If context is insufficient, say so explicitly. "
            "Always keep the response question-aware, not generic. "
            f"{question_aware_instruction}"
            f"{draft_integration_hint} "
            f"Return ONLY valid JSON matching this schema: {schema_hint}\n\n"
            f"User query: {query}\n"
            f"{history_block}"
            f"{artifact_block}\n"
            f"Retrieved context:\n{chunks_text}"
        )

    async def generate(
        self,
        operation: str,
        query: str,
        retrieval: RetrievalResult,
        *,
        artifact_context: str | None = None,
        conversation_history: str | None = None,
    ) -> GenerationResult:
        """Generate structured result for requested operation with token usage."""
        model = self._settings.generation_model
        prompt = self._build_llm_prompt(
            operation,
            query,
            retrieval,
            artifact_context=artifact_context,
            conversation_history=conversation_history,
        )

        if self._client is None:
            payload = self._fallback_payload(operation=operation, query=query, retrieval=retrieval)
            out_json = json.dumps(payload)
            pt = CostTracker.estimate_tokens(prompt)
            ct = CostTracker.estimate_tokens(out_json)
            return GenerationResult(
                payload=payload,
                prompt_tokens=pt,
                completion_tokens=ct,
                total_tokens=pt + ct,
                model=model,
            )

        response = await self._client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            response_format={"type": "json_object"},
            temperature=0.2,
        )
        text = response.choices[0].message.content or "{}"
        usage = response.usage
        pt = int(usage.prompt_tokens) if usage and usage.prompt_tokens is not None else CostTracker.estimate_tokens(prompt)
        ct = int(usage.completion_tokens) if usage and usage.completion_tokens is not None else CostTracker.estimate_tokens(text)
        tt = int(usage.total_tokens) if usage and usage.total_tokens is not None else pt + ct

        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            payload = self._fallback_payload(operation=operation, query=query, retrieval=retrieval)
            out_json = json.dumps(payload)
            ct_fb = CostTracker.estimate_tokens(out_json)
            return GenerationResult(
                payload=payload,
                prompt_tokens=pt,
                completion_tokens=ct_fb,
                total_tokens=pt + ct_fb,
                model=model,
            )

        if isinstance(parsed, dict):
            return GenerationResult(payload=parsed, prompt_tokens=pt, completion_tokens=ct, total_tokens=tt, model=model)

        payload = self._fallback_payload(operation=operation, query=query, retrieval=retrieval)
        out_json = json.dumps(payload)
        ct_fb = CostTracker.estimate_tokens(out_json)
        return GenerationResult(
            payload=payload,
            prompt_tokens=pt,
            completion_tokens=ct_fb,
            total_tokens=pt + ct_fb,
            model=model,
        )

    def _fallback_payload(self, operation: str, query: str, retrieval: RetrievalResult) -> dict[str, object]:
        """Fallback output when generation key is unavailable."""
        top_text = " ".join(chunk.content for chunk in retrieval.top_chunks[:2]).strip()
        keywords = _extract_query_keywords(query=query, limit=3)
        keyword_hint = ", ".join(keywords)
        requested_count = _extract_requested_item_count(query)
        if operation == "ask":
            if top_text:
                if requested_count is not None:
                    prefix = f"You asked for {requested_count} key points. Based on the document, here they are: "
                else:
                    prefix = f"Based on your question ('{query}'), here is the direct answer: "
                return {
                    "answer": (
                        f"{prefix}Keywords: {keyword_hint or 'n/a'}. "
                        f"{top_text[:640]}"
                    )
                }
            return {"answer": f"I could not find enough evidence to answer your question: {query}"}
        if operation == "summarize":
            return {"summary": top_text[:700] if top_text else "No relevant document content found."}
        if operation == "compare":
            chunks = retrieval.top_chunks[:2]
            if len(chunks) < 2:
                return {"comparison": "Insufficient evidence to compare multiple documents."}
            return {
                "comparison": (
                    f"{chunks[0].source}: {chunks[0].content[:240]}\n\n"
                    f"{chunks[1].source}: {chunks[1].content[:240]}"
                )
            }
        if operation == "action_items":
            action_items: list[str] = []
            for chunk in retrieval.top_chunks[:3]:
                sentence = chunk.content.split(".")[0].strip()
                if sentence:
                    action_items.append(f"Review: {sentence}")
            return {"action_items": action_items or ["No actionable evidence found."]}
        return {
            "draft_title": "Proposed external update",
            "draft_body": top_text[:500] if top_text else "No content available for draft.",
            "target_system": "pending_selection",
        }
