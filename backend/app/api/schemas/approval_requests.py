"""Approval API schemas."""

from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, Field


class CreateApprovalRequest(BaseModel):
    draft_action: dict[str, object]
    evidence: dict[str, object] = Field(default_factory=dict)


class ApprovalResponse(BaseModel):
    approval_id: UUID
    status: str
    draft_action: dict[str, object]
    evidence: dict[str, object]
    reason: str | None = None
    updated_at: datetime


class DecisionRequest(BaseModel):
    reason: str | None = None


class DispatchRequest(BaseModel):
    idempotency_key: str


class DispatchResponse(BaseModel):
    status: str
    target_system: str | None = None
    response: dict[str, object] | None = None
