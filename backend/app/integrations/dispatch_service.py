"""Approved external dispatch orchestration service."""

from uuid import UUID

from app.core.idempotency import IdempotencyService
from app.integrations.monday.service import MondayDispatchService
from app.integrations.slack.service import SlackDispatchService
from app.storage.db.repositories.approvals_repo import ApprovalsRepository
from app.storage.db.repositories.dispatch_repo import DispatchAuditRepository


class DispatchService:
    """Enforce approval + idempotency + audit for dispatch."""

    def __init__(
        self,
        approvals_repo: ApprovalsRepository,
        audit_repo: DispatchAuditRepository,
        idempotency: IdempotencyService,
        slack_service: SlackDispatchService,
        monday_service: MondayDispatchService,
    ) -> None:
        self._approvals_repo = approvals_repo
        self._audit_repo = audit_repo
        self._idempotency = idempotency
        self._slack_service = slack_service
        self._monday_service = monday_service

    async def dispatch(self, approval_id: UUID, idempotency_key: str) -> dict[str, object]:
        """Dispatch only when approved, exactly once per idempotency key."""
        allowed = await self._idempotency.acquire(idempotency_key)
        if not allowed:
            return {"status": "duplicate", "idempotency_key": idempotency_key}

        approval = await self._approvals_repo.get_by_id(approval_id)
        if approval is None:
            raise ValueError("approval not found")
        if (approval.status or "").upper() != "APPROVED":
            await self._audit_repo.create(
                approval_request_id=approval_id,
                target_system=str(approval.draft_action_json.get("target_system", "unknown")),
                status="blocked",
                idempotency_key=idempotency_key,
                error_message="approval required",
            )
            raise PermissionError("approval required before dispatch")

        target = str(approval.draft_action_json.get("target_system", "")).lower()
        title = str(approval.draft_action_json.get("title", "Proposed external update"))
        body = str(approval.draft_action_json.get("body", ""))

        if target == "slack":
            response = await self._slack_service.dispatch(title=title, body=body)
        elif target == "monday":
            response = await self._monday_service.create_item(title=title, body=body)
        else:
            raise ValueError(f"unsupported target_system: {target}")

        await self._audit_repo.create(
            approval_request_id=approval_id,
            target_system=target,
            status="sent",
            idempotency_key=idempotency_key,
            response_json=response,
        )
        return {"status": "sent", "target_system": target, "response": response}
