"""Tests for bounded chat conversation context."""

from app.domain.chat_memory import ChatTurn, assistant_reply_excerpt, build_conversation_context


def test_build_conversation_context_respects_char_budget() -> None:
    long = "x" * 5000
    turns = [ChatTurn(role="user", text=long), ChatTurn(role="assistant", text=long)]
    out = build_conversation_context(turns, max_chars=200, max_turns=10)
    assert len(out) <= 250
    assert "[User]" in out or "[Assistant]" in out


def test_build_conversation_context_chronological_when_trimmed() -> None:
    turns = [
        ChatTurn(role="user", text="first"),
        ChatTurn(role="assistant", text="second"),
        ChatTurn(role="user", text="third"),
    ]
    out = build_conversation_context(turns, max_chars=10_000, max_turns=10)
    assert out.index("first") < out.index("second") < out.index("third")


def test_assistant_reply_excerpt_answer() -> None:
    assert "hello" in assistant_reply_excerpt({"answer": "hello world"})


def test_assistant_reply_excerpt_action_items() -> None:
    t = assistant_reply_excerpt({"action_items": ["a", "b"]})
    assert "a" in t and "b" in t
