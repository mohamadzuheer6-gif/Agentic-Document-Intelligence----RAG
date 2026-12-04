"""Approval and dispatch endpoints."""

from uuid import UUID

from fastapi import APIRouter, HTTPException, status

from app.api.schemas.approval_requests import (
    ApprovalResponse,
    CreateApprovalRequest,
    DecisionRequest,
    DispatchRequest,
    DispatchResponse,
)
from app.core.idempotency import IdempotencyService
from app.integrations.dispatch_service import DispatchService
from app.integrations.monday.service import MondayDispatchService
from app.integrations.slack.service import SlackDispatchService
from app.storage.db.approval_status import APPROVED, REJECTED
from app.storage.db.repositories.approvals_repo import ApprovalsRepository
from app.storage.db.repositories.dispatch_repo import DispatchAuditRepository
from app.storage.db.session import get_session_factory

router = APIRouter()


@router.post(
    "",
    response_model=ApprovalResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create approval request",
    description="Creates a pending approval record with draft action and evidence payload.",
)
async def create_approval(request: CreateApprovalRequest) -> ApprovalResponse:
    """Create explicit pending approval with evidence payload."""
    session_factory = get_session_factory()
    async with session_factory() as session:
        repo = ApprovalsRepository(session)
        record = await repo.create(request.draft_action, request.evidence)
        return ApprovalResponse(
            approval_id=record.id,
            status=record.status,
            draft_action=record.draft_action_json,
            evidence=record.evidence_json,
            reason=record.reason,
            updated_at=record.updated_at,
        )


@router.get(
    "",
    response_model=list[ApprovalResponse],
    summary="List approval requests",
    description="Returns recent approval requests, optionally filtered by status.",
)
async def list_approvals(status: str | None = None) -> list[ApprovalResponse]:
    session_factory = get_session_factory()
    async with session_factory() as session:
        repo = ApprovalsRepository(session)
        records = await repo.list_recent(status=status)
        return [
            ApprovalResponse(
                approval_id=record.id,
                status=record.status,
                draft_action=record.draft_action_json,
                evidence=record.evidence_json,
                reason=record.reason,
                updated_at=record.updated_at,
            )
            for record in records
        ]


@router.get(
    "/{approval_id}",
    response_model=ApprovalResponse,
    summary="Get one approval request",
    description="Returns current status and payload for Observability sync and Action Review.",
)
async def get_approval(approval_id: UUID) -> ApprovalResponse:
    session_factory = get_session_factory()
    async with session_factory() as session:
        repo = ApprovalsRepository(session)
        record = await repo.get_by_id(approval_id)
        if record is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="approval request not found")
        return ApprovalResponse(
            approval_id=record.id,
            status=record.status,
            draft_action=record.draft_action_json,
            evidence=record.evidence_json,
            reason=record.reason,
            updated_at=record.updated_at,
        )


@router.post(
    "/{approval_id}/approve",
    response_model=ApprovalResponse,
    summary="Approve draft external action",
)
async def approve(approval_id: UUID, request: DecisionRequest) -> ApprovalResponse:
    session_factory = get_session_factory()
    async with session_factory() as session:
        repo = ApprovalsRepository(session)
        await repo.set_status(approval_id, APPROVED, reason=request.reason)
        record = await repo.get_by_id(approval_id)
        if record is None:
            raise HTTPException(status_code=404, detail="approval request not found")
        return ApprovalResponse(
            approval_id=record.id,
            status=record.status,
            draft_action=record.draft_action_json,
            evidence=record.evidence_json,
            reason=record.reason,
            updated_at=record.updated_at,
        )


@router.post(
    "/{approval_id}/reject",
    response_model=ApprovalResponse,
    summary="Reject draft external action",
)
async def reject(approval_id: UUID, request: DecisionRequest) -> ApprovalResponse:
    session_factory = get_session_factory()
    async with session_factory() as session:
        repo = ApprovalsRepository(session)
        await repo.set_status(approval_id, REJECTED, reason=request.reason)
        record = await repo.get_by_id(approval_id)
        if record is None:
            raise HTTPException(status_code=404, detail="approval request not found")
        return ApprovalResponse(
            approval_id=record.id,
            status=record.status,
            draft_action=record.draft_action_json,
            evidence=record.evidence_json,
            reason=record.reason,
            updated_at=record.updated_at,
        )


@router.post(
    "/{approval_id}/dispatch",
    response_model=DispatchResponse,
    summary="Dispatch approved external action",
    description="Runs dispatch only when approval status is approved and idempotency key is new.",
)
async def dispatch(approval_id: UUID, request: DispatchRequest) -> DispatchResponse:
    """Dispatch approved action with idempotency protection."""
    session_factory = get_session_factory()
    async with session_factory() as session:
        approvals_repo = ApprovalsRepository(session)
        audit_repo = DispatchAuditRepository(session)
        service = DispatchService(
            approvals_repo=approvals_repo,
            audit_repo=audit_repo,
            idempotency=IdempotencyService(),
            slack_service=SlackDispatchService(),
            monday_service=MondayDispatchService(),
        )
        try:
            response = await service.dispatch(approval_id, request.idempotency_key)
        except PermissionError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return DispatchResponse(**response)
