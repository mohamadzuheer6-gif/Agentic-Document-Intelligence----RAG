"""One-shot weak-retrieval detection, query rewrite, and result selection (bounded agent RAG)."""

from __future__ import annotations

import logging
import re
from typing import Final

from openai import AsyncOpenAI

from app.core.config import Settings, get_settings
from app.retrieval.schemas import RetrievalResult

logger = logging.getLogger(__name__)

# Rule-based weak signals only (existing RetrievalResult / RetrievedChunk fields).
# Short Q&A snippets can still be valid; pair with score threshold below.
_MIN_TOTAL_CONTENT_CHARS: Final[int] = 80
_WEAK_MAX_EFFECTIVE_SCORE: Final[float] = 0.18


def _effective_score(chunk: object) -> float:
    rs = getattr(chunk, "rerank_score", None)
    if rs is not None:
        return float(rs)
    return float(getattr(chunk, "retrieval_score", 0.0))


def retrieval_is_weak(result: RetrievalResult) -> bool:
    """
    Deterministic weak-retrieval check using only ``top_chunks`` scores and content length.

    Weak when: no chunks, very little total text, or all retrieved chunks score below threshold.
    """
    chunks = result.top_chunks
    if not chunks:
        return True
    total_chars = sum(len(c.content or "") for c in chunks)
    if total_chars < _MIN_TOTAL_CONTENT_CHARS:
        return True
    best = max(_effective_score(c) for c in chunks)
    if best < _WEAK_MAX_EFFECTIVE_SCORE:
        return True
    return False


def _aggregate_strength_score(result: RetrievalResult) -> float:
    if not result.top_chunks:
        return 0.0
    return max(_effective_score(c) for c in result.top_chunks)


def pick_better_retrieval(
    first: RetrievalResult,
    second: RetrievalResult,
) -> tuple[RetrievalResult, str]:
    """
    Choose which retrieval to keep. Returns (result, 'first' | 'second').

    Prefer non-weak over weak; if both same class, prefer higher aggregate score; tie -> first.
    """
    w1, w2 = retrieval_is_weak(first), retrieval_is_weak(second)
    if w1 and not w2:
        return second, "second"
    if w2 and not w1:
        return first, "first"
    s1, s2 = _aggregate_strength_score(first), _aggregate_strength_score(second)
    if s2 > s1:
        return second, "second"
    return first, "first"


def _heuristic_retrieval_rewrite(
    user_query: str,
    conversation_history: str | None,
) -> str:
    """Expand query with compressed thread context when OpenAI is unavailable."""
    base = user_query.strip()
    if not conversation_history or not conversation_history.strip():
        return base
    clip = re.sub(r"\s+", " ", conversation_history.strip())[:400]
    if not clip:
        return base
    if clip.lower() in base.lower():
        return base
    combined = f"{base} — {clip}"
    return combined[:700]


async def rewrite_for_retrieval(
    *,
    user_query: str,
    conversation_history: str | None,
    settings: Settings | None = None,
) -> str:
    """
    Single retrieval-oriented rewrite (search keywords / focused phrase), not an answer.

    Uses a short LLM call when ``OPENAI_API_KEY`` is set; otherwise heuristic only.
    """
    settings = settings or get_settings()
    base = user_query.strip()
    if settings.openai_api_key:
        try:
            client = AsyncOpenAI(api_key=settings.openai_api_key)
            hist = (conversation_history or "").strip()
            hist_block = f"\nThread context (for reference only):\n{hist[:800]}\n" if hist else ""
            response = await client.chat.completions.create(
                model=settings.generation_model,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "Rewrite the user's latest message into ONE short line optimized for "
                            "semantic / lexical document search. Output search-oriented keywords and "
                            "named entities only. Do not answer the question. Do not ask clarifying "
                            "questions. No quotes or preamble."
                        ),
                    },
                    {
                        "role": "user",
                        "content": f"Latest user message:\n{base}{hist_block}",
                    },
                ],
                max_tokens=120,
                temperature=0.1,
            )
            line = (response.choices[0].message.content or "").strip()
            line = line.split("\n")[0].strip().strip('"').strip("'")
            if line and len(line) >= 4:
                return line[:500]
        except Exception as exc:
            logger.warning("retrieval rewrite LLM failed, using heuristic: %s", exc)
    return _heuristic_retrieval_rewrite(user_query, conversation_history)
