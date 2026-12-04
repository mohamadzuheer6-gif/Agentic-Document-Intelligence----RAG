"""Diagnostics endpoints."""

from fastapi import APIRouter

from app.api.schemas.diagnostics import DiagnosticsSummary
from app.observability.cost_tracker import CostTracker
from app.storage.db.repositories.approvals_repo import ApprovalsRepository
from app.storage.db.repositories.documents_repo import DocumentsRepository
from app.storage.db.session import get_session_factory

router = APIRouter()


@router.get("/summary", response_model=DiagnosticsSummary, summary="Get diagnostics summary")
async def get_summary() -> DiagnosticsSummary:
    """Return recent statuses, latest errors, and cost summary."""
    session_factory = get_session_factory()
    async with session_factory() as session:
        documents_repo = DocumentsRepository(session)
        approvals_repo = ApprovalsRepository(session)
        documents = await documents_repo.list_recent(limit=30)
        approvals = await approvals_repo.list_recent(limit=30)

    latest_errors: list[str] = []
    for document in documents:
        if document.status == "failed" and document.error_message:
            latest_errors.append(f"document:{document.id} {document.error_message}")
    for approval in approvals:
        if (approval.status or "").upper() == "REJECTED" and approval.reason:
            latest_errors.append(f"approval:{approval.id} {approval.reason}")

    return DiagnosticsSummary(
        cost_total_usd=CostTracker().total_spend(),
        recent_documents=[
            {
                "document_id": str(record.id),
                "filename": record.filename,
                "status": record.status,
                "updated_at": record.updated_at.isoformat(),
            }
            for record in documents[:10]
        ],
        recent_approvals=[
            {
                "approval_id": str(record.id),
                "status": record.status,
                "target_system": record.draft_action_json.get("target_system"),
                "updated_at": record.updated_at.isoformat(),
            }
            for record in approvals[:10]
        ],
        latest_errors=latest_errors[:20],
    )
