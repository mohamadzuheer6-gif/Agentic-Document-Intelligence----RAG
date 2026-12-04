"""Dispatch audit repository."""

from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from app.storage.db.models import DispatchAuditRecord


class DispatchAuditRepository:
    """Persistence operations for dispatch audit records."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def create(
        self,
        approval_request_id: UUID,
        target_system: str,
        status: str,
        idempotency_key: str,
        response_json: dict[str, object] | None = None,
        error_message: str | None = None,
    ) -> DispatchAuditRecord:
        record = DispatchAuditRecord(
            approval_request_id=approval_request_id,
            target_system=target_system,
            status=status,
            idempotency_key=idempotency_key,
            response_json=response_json or {},
            error_message=error_message,
        )
        self._session.add(record)
        await self._session.commit()
        await self._session.refresh(record)
        return record
