"""Schemas for diagnostics endpoints."""

from pydantic import BaseModel, Field


class DiagnosticsSummary(BaseModel):
    """Summary diagnostics for validation console."""

    cost_total_usd: float
    recent_documents: list[dict[str, object]] = Field(default_factory=list)
    recent_approvals: list[dict[str, object]] = Field(default_factory=list)
    latest_errors: list[str] = Field(default_factory=list)
