"""Apply LangSmith / LangChain tracing env vars before other app imports use @traceable."""

from __future__ import annotations

import os

from app.core.config import get_settings


def apply_langsmith_env() -> None:
    """Set process env so langsmith clients actually export traces (not only store API key in Settings).

    LangChain/LangSmith expect LANGCHAIN_TRACING_V2 and usually LANGCHAIN_API_KEY; many setups only set
    LANGSMITH_API_KEY in .env — without mirroring into LANGCHAIN_* and enabling tracing, the dashboard stays empty.
    """
    settings = get_settings()
    key = (settings.langsmith_api_key or "").strip()
    if not key:
        return
    os.environ.setdefault("LANGCHAIN_TRACING_V2", "true")
    os.environ.setdefault("LANGSMITH_TRACING", "true")
    os.environ.setdefault("LANGSMITH_API_KEY", key)
    os.environ.setdefault("LANGCHAIN_API_KEY", key)
    proj = (settings.langsmith_project or "default").strip()
    os.environ.setdefault("LANGCHAIN_PROJECT", proj)
    os.environ.setdefault("LANGSMITH_PROJECT", proj)
