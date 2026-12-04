"""Persistence for chat threads and messages."""

from __future__ import annotations

from datetime import UTC, datetime
from uuid import UUID

from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.storage.db.models import ChatMessageRecord, ChatThreadRecord


class ChatRepository:
    """CRUD for ``chat_threads`` / ``chat_messages``."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def create_thread(self, title: str = "Conversation") -> ChatThreadRecord:
        """Create an empty thread."""
        record = ChatThreadRecord(title=title[:512])
        self._session.add(record)
        await self._session.commit()
        await self._session.refresh(record)
        return record

    async def get_thread(self, thread_id: UUID) -> ChatThreadRecord | None:
        result = await self._session.execute(select(ChatThreadRecord).where(ChatThreadRecord.id == thread_id))
        return result.scalar_one_or_none()

    async def list_threads(self, limit: int = 50) -> list[ChatThreadRecord]:
        result = await self._session.execute(
            select(ChatThreadRecord).order_by(ChatThreadRecord.updated_at.desc()).limit(limit)
        )
        return list(result.scalars().all())

    async def list_thread_summaries(self, limit: int = 50) -> list[tuple[ChatThreadRecord, int]]:
        """Return recent threads with message counts (one grouped query + join)."""
        mc = (
            select(ChatMessageRecord.thread_id, func.count().label("cnt"))
            .group_by(ChatMessageRecord.thread_id)
            .subquery()
        )
        stmt = (
            select(ChatThreadRecord, func.coalesce(mc.c.cnt, 0))
            .outerjoin(mc, ChatThreadRecord.id == mc.c.thread_id)
            .order_by(ChatThreadRecord.updated_at.desc())
            .limit(limit)
        )
        rows = (await self._session.execute(stmt)).all()
        return [(row[0], int(row[1])) for row in rows]

    async def touch_thread(self, thread_id: UUID) -> None:
        await self._session.execute(
            update(ChatThreadRecord)
            .where(ChatThreadRecord.id == thread_id)
            .values(updated_at=datetime.now(tz=UTC))
        )
        await self._session.commit()

    async def maybe_set_title(self, thread_id: UUID, title: str) -> None:
        """Set thread title if still default (first user message)."""
        thread = await self.get_thread(thread_id)
        if thread is None:
            return
        if thread.title != "Conversation":
            return
        thread.title = title[:512]
        thread.updated_at = datetime.now(tz=UTC)
        await self._session.commit()
        await self._session.refresh(thread)

    async def add_message(
        self,
        thread_id: UUID,
        *,
        role: str,
        content: str,
        metadata_json: dict[str, object],
        run_id: str | None = None,
    ) -> ChatMessageRecord:
        msg = ChatMessageRecord(
            thread_id=thread_id,
            role=role,
            content=content,
            metadata_json=metadata_json,
            run_id=run_id,
        )
        self._session.add(msg)
        await self._session.execute(
            update(ChatThreadRecord)
            .where(ChatThreadRecord.id == thread_id)
            .values(updated_at=datetime.now(tz=UTC))
        )
        await self._session.commit()
        await self._session.refresh(msg)
        return msg

    async def list_messages_chronological(self, thread_id: UUID) -> list[ChatMessageRecord]:
        result = await self._session.execute(
            select(ChatMessageRecord)
            .where(ChatMessageRecord.thread_id == thread_id)
            .order_by(ChatMessageRecord.created_at.asc())
        )
        return list(result.scalars().all())

    async def count_messages(self, thread_id: UUID) -> int:
        result = await self._session.execute(
            select(func.count()).select_from(ChatMessageRecord).where(ChatMessageRecord.thread_id == thread_id)
        )
        return int(result.scalar_one())
