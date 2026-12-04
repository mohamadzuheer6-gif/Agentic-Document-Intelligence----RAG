"""Conversation history shaping for multi-turn /chat (token-safe, bounded)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ChatTurn:
    """One prior turn for prompt building."""

    role: str
    text: str


def assistant_reply_excerpt(result: dict[str, object], *, max_chars: int = 8000) -> str:
    """Human-readable assistant text from a ``result`` dict (same keys as API ``result``)."""
    if "error" in result:
        return str(result.get("detail", result.get("error", "error")))[:max_chars]
    if "answer" in result:
        return str(result["answer"])[:max_chars]
    if "summary" in result:
        return str(result["summary"])[:max_chars]
    if "comparison" in result:
        return str(result["comparison"])[:max_chars]
    raw_items = result.get("action_items")
    if isinstance(raw_items, list):
        lines = [str(x) for x in raw_items[:50]]
        return "\n".join(lines)[:max_chars]
    draft = result.get("draft")
    if isinstance(draft, dict):
        title = str(draft.get("title", ""))
        body = str(draft.get("body", ""))
        return f"{title}\n{body}"[:max_chars]
    return str(result)[:max_chars]


def build_conversation_context(
    turns: list[ChatTurn],
    *,
    max_chars: int,
    max_turns: int,
) -> str:
    """
    Build a single string of recent dialogue for planner / intent / generation.

    Policy: walk **newest → oldest**, append blocks until ``max_chars`` or ``max_turns``,
    then reverse so chronological order is preserved. User + assistant lines are clipped
    per block to avoid one huge message consuming the entire budget.
    """
    if not turns or max_chars <= 0 or max_turns <= 0:
        return ""

    # Keep each block within the total budget (small max_chars must still allow ≥1 turn).
    usable = max(48, max_chars - 40)
    per_block_cap = min(6000, usable)
    blocks: list[str] = []
    used = 0
    count = 0
    for turn in reversed(turns):
        if count >= max_turns:
            break
        label = "User" if turn.role == "user" else "Assistant"
        clip = turn.text.strip()
        if len(clip) > per_block_cap:
            clip = clip[: per_block_cap - 1] + "…"
        piece = f"[{label}]: {clip}"
        if used + len(piece) + 2 > max_chars:
            break
        blocks.append(piece)
        used += len(piece) + 2
        count += 1

    blocks.reverse()
    return "\n\n".join(blocks).strip()


def turns_from_message_rows(
    rows: list[tuple[str, str]],
) -> list[ChatTurn]:
    """``rows`` are ``(role, content)`` in chronological order."""
    return [ChatTurn(role=r, text=c) for r, c in rows if r in ("user", "assistant") and c.strip()]
