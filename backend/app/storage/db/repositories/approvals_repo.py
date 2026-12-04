"""Approval request repository."""

from datetime import UTC, datetime
from uuid import UUID

from sqlalchemy import or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.storage.db.approval_status import APPROVED, PENDING, REJECTED
from app.storage.db.models import ApprovalRequestRecord


class ApprovalsRepository:
    """Persistence operations for approval lifecycle."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def create(
        self,
        draft_action_json: dict[str, object],
        evidence_json: dict[str, object],
    ) -> ApprovalRequestRecord:
        record = ApprovalRequestRecord(
            status=PENDING,
            draft_action_json=draft_action_json,
            evidence_json=evidence_json,
        )
        self._session.add(record)
        await self._session.commit()
        await self._session.refresh(record)
        return record

    async def get_by_id(self, approval_id: UUID) -> ApprovalRequestRecord | None:
        result = await self._session.execute(
            select(ApprovalRequestRecord).where(ApprovalRequestRecord.id == approval_id)
        )
        return result.scalar_one_or_none()

    async def set_status(self, approval_id: UUID, status: str, reason: str | None = None) -> None:
        record = await self.get_by_id(approval_id)
        if record is None:
            return
        record.status = status
        record.reason = reason
        record.updated_at = datetime.now(tz=UTC)
        await self._session.commit()

    async def list_recent(self, *, status: str | None = None, limit: int = 100) -> list[ApprovalRequestRecord]:
        """List recent approval requests, optionally filtered by status."""
        statement = select(ApprovalRequestRecord)
        if status is not None:
            key = status.upper()
            if key == PENDING:
                statement = statement.where(
                    or_(ApprovalRequestRecord.status == PENDING, ApprovalRequestRecord.status == "pending")
                )
            elif key == APPROVED:
                statement = statement.where(
                    or_(ApprovalRequestRecord.status == APPROVED, ApprovalRequestRecord.status == "approved")
                )
            elif key == REJECTED:
                statement = statement.where(
                    or_(ApprovalRequestRecord.status == REJECTED, ApprovalRequestRecord.status == "rejected")
                )
            else:
                statement = statement.where(ApprovalRequestRecord.status == status)
        statement = statement.order_by(ApprovalRequestRecord.updated_at.desc()).limit(limit)
        result = await self._session.execute(statement)
        return list(result.scalars().all())
