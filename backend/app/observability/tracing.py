"""LangSmith tracing hooks."""

from collections.abc import Callable
from typing import Any, TypeVar

from app.core.config import get_settings

F = TypeVar("F", bound=Callable[..., Any])


def traceable_run_type(
    run_type: str,
    name: str,
    *,
    exceptions_to_handle: tuple[type[BaseException], ...] | None = None,
    tags: list[str] | None = None,
    metadata: dict[str, Any] | None = None,
) -> Callable[[F], F]:
    """Return LangSmith traceable decorator when configured, else no-op.

    ``exceptions_to_handle``: LangSmith still records the run but leaves ``error`` empty so
    client/budget outcomes are not counted as failed traces in project error rate (exception
    still propagates to FastAPI).
    """
    settings = get_settings()
    if not settings.langsmith_api_key:
        return lambda func: func
    try:
        from langsmith import traceable
    except Exception:  # noqa: BLE001
        return lambda func: func
    kw: dict[str, Any] = {"run_type": run_type, "name": name}
    if exceptions_to_handle:
        kw["exceptions_to_handle"] = exceptions_to_handle
    if tags:
        kw["tags"] = tags
    if metadata:
        kw["metadata"] = metadata
    return traceable(**kw)


def traceable_chain(
    name: str,
    *,
    exceptions_to_handle: tuple[type[BaseException], ...] | None = None,
    tags: list[str] | None = None,
) -> Callable[[F], F]:
    """Top-level chain trace for a request (e.g. /chat turn); no-op without LangSmith key."""
    return traceable_run_type(
        "chain",
        name,
        exceptions_to_handle=exceptions_to_handle,
        tags=tags or ["docintel", "api"],
    )
