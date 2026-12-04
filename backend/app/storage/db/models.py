"""SQLAlchemy ORM models for persistence."""

from __future__ import annotations

from datetime import UTC, datetime
from uuid import uuid4
from uuid import UUID as UUIDType

from pgvector.sqlalchemy import Vector
from sqlalchemy import JSON, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    """ORM base class."""


class DocumentRecord(Base):
    """Persisted document lifecycle record."""

    __tablename__ = "documents"

    id: Mapped[UUIDType] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid4)
    filename: Mapped[str] = mapped_column(String(512), nullable=False)
    content_type: Mapped[str] = mapped_column(String(128), nullable=False)
    storage_path: Mapped[str] = mapped_column(String(1024), nullable=False)
    checksum: Mapped[str] = mapped_column(String(128), nullable=False)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="queued")
    parser_used: Mapped[str | None] = mapped_column(String(64), nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text(), nullable=True)
    metadata_json: Mapped[dict[str, object]] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(tz=UTC), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(tz=UTC),
        onupdate=lambda: datetime.now(tz=UTC),
        nullable=False,
    )

    chunks: Mapped[list[ChunkRecord]] = relationship(back_populates="document")


class ChunkRecord(Base):
    """Persisted chunk with citation-ready metadata."""

    __tablename__ = "chunks"

    id: Mapped[UUIDType] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid4)
    document_id: Mapped[UUIDType] = mapped_column(
        UUID(as_uuid=True), ForeignKey("documents.id", ondelete="CASCADE"), nullable=False
    )
    chunk_index: Mapped[int] = mapped_column(Integer, nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    source_name: Mapped[str] = mapped_column(String(512), nullable=False)
    page_number: Mapped[int | None] = mapped_column(Integer, nullable=True)
    start_char: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    end_char: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    metadata_json: Mapped[dict[str, object]] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(tz=UTC), nullable=False
    )

    document: Mapped[DocumentRecord] = relationship(back_populates="chunks")
    embedding: Mapped[EmbeddingRecord | None] = relationship(back_populates="chunk", uselist=False)


class EmbeddingRecord(Base):
    """Persisted vector index entry."""

    __tablename__ = "chunk_embeddings"

    id: Mapped[UUIDType] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid4)
    chunk_id: Mapped[UUIDType] = mapped_column(
        UUID(as_uuid=True), ForeignKey("chunks.id", ondelete="CASCADE"), nullable=False, unique=True
    )
    embedding_model: Mapped[str] = mapped_column(String(128), nullable=False)
    vector: Mapped[list[float]] = mapped_column(Vector(3072), nullable=False)
    metadata_json: Mapped[dict[str, object]] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(tz=UTC), nullable=False
    )
    norm: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)

    chunk: Mapped[ChunkRecord] = relationship(back_populates="embedding")


class ApprovalRequestRecord(Base):
    """Approval state for external actions."""

    __tablename__ = "approval_requests"

    id: Mapped[UUIDType] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid4)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="PENDING")
    draft_action_json: Mapped[dict[str, object]] = mapped_column(JSON, nullable=False, default=dict)
    evidence_json: Mapped[dict[str, object]] = mapped_column(JSON, nullable=False, default=dict)
    reason: Mapped[str | None] = mapped_column(Text(), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(tz=UTC), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(tz=UTC),
        onupdate=lambda: datetime.now(tz=UTC),
        nullable=False,
    )


class BenchmarkRunRecord(Base):
    """Persisted offline benchmark suite execution."""

    __tablename__ = "benchmark_runs"

    id: Mapped[UUIDType] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid4)
    suite_version: Mapped[str] = mapped_column(String(32), nullable=False)
    retrieval_mode: Mapped[str] = mapped_column(String(32), nullable=False, default="isolated")
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="completed")
    suite_verdict_pass: Mapped[bool] = mapped_column(default=False, nullable=False)
    rows_passed: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    rows_total: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    judge_model: Mapped[str] = mapped_column(String(128), nullable=False, default="")
    generation_model: Mapped[str] = mapped_column(String(128), nullable=False, default="")
    summary_json: Mapped[dict[str, object]] = mapped_column(JSON, default=dict)
    started_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(tz=UTC), nullable=False
    )
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    case_results: Mapped[list["BenchmarkCaseResultRecord"]] = relationship(
        back_populates="run", cascade="all, delete-orphan"
    )


class BenchmarkCaseResultRecord(Base):
    """One benchmark case row persisted with a run."""

    __tablename__ = "benchmark_case_results"

    id: Mapped[UUIDType] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid4)
    run_id: Mapped[UUIDType] = mapped_column(
        UUID(as_uuid=True), ForeignKey("benchmark_runs.id", ondelete="CASCADE"), nullable=False
    )
    case_id: Mapped[str] = mapped_column(String(32), nullable=False)
    title: Mapped[str] = mapped_column(String(512), nullable=False, default="")
    category: Mapped[str] = mapped_column(String(128), nullable=False, default="")
    question: Mapped[str] = mapped_column(Text(), nullable=False, default="")
    reference_answer: Mapped[str | None] = mapped_column(Text(), nullable=True)
    agent_answer: Mapped[str] = mapped_column(Text(), nullable=False, default="")
    expected_behavior: Mapped[str] = mapped_column(Text(), nullable=False, default="")
    execution_status: Mapped[str] = mapped_column(String(32), nullable=False)
    error_message: Mapped[str | None] = mapped_column(Text(), nullable=True)
    latency_ms: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    classified_operation: Mapped[str | None] = mapped_column(String(64), nullable=True)
    executed_operation: Mapped[str | None] = mapped_column(String(64), nullable=True)
    intent_matches_expected: Mapped[bool | None] = mapped_column(nullable=True)
    suite_row_pass: Mapped[bool] = mapped_column(default=False, nullable=False)
    retrieval_mode: Mapped[str] = mapped_column(String(32), nullable=False, default="isolated")
    retrieval_preview: Mapped[str] = mapped_column(Text(), nullable=False, default="")
    retrieval_payload_json: Mapped[dict[str, object]] = mapped_column(JSON, default=dict)
    result_payload_json: Mapped[dict[str, object]] = mapped_column(JSON, default=dict)
    citations_json: Mapped[list[object]] = mapped_column(JSON, default=list)
    intent_reasoning: Mapped[str] = mapped_column(Text(), nullable=False, default="")
    judge_payload_json: Mapped[dict[str, object]] = mapped_column(JSON, default=dict)
    usage_json: Mapped[dict[str, object]] = mapped_column(JSON, default=dict)
    cost_usd: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    failure_reasons_json: Mapped[list[object]] = mapped_column(JSON, default=list)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(tz=UTC), nullable=False
    )

    run: Mapped[BenchmarkRunRecord] = relationship(back_populates="case_results")


class OnlineEvalSampleRecord(Base):
    """Sampled production-like chat/query turn for lightweight online review."""

    __tablename__ = "online_eval_samples"

    id: Mapped[UUIDType] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid4)
    run_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    query_text: Mapped[str] = mapped_column(Text(), nullable=False)
    answer_text: Mapped[str] = mapped_column(Text(), nullable=False, default="")
    operation: Mapped[str] = mapped_column(String(64), nullable=False, default="ask")
    #: ``chat`` (POST /chat) or ``query`` (POST /query) — which product path produced this row.
    source_route: Mapped[str] = mapped_column(String(16), nullable=False, default="chat")
    execution_path_json: Mapped[list[object]] = mapped_column(JSON, default=list)
    contexts_json: Mapped[list[object]] = mapped_column(JSON, default=list)
    #: Full ``RetrievalResult`` JSON from the run (evidence + chunks as returned by the pipeline).
    retrieval_payload_json: Mapped[dict[str, object] | None] = mapped_column(JSON, nullable=True)
    citations_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    latency_ms: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    cost_usd: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    usage_json: Mapped[dict[str, object]] = mapped_column(JSON, default=dict)
    review_status: Mapped[str] = mapped_column(String(32), nullable=False, default="pending")
    review_note: Mapped[str | None] = mapped_column(Text(), nullable=True)
    judge_payload_json: Mapped[dict[str, object] | None] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(tz=UTC), nullable=False
    )


class ChatThreadRecord(Base):
    """Server-side chat conversation thread (multi-turn /chat)."""

    __tablename__ = "chat_threads"

    id: Mapped[UUIDType] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid4)
    title: Mapped[str] = mapped_column(String(512), nullable=False, default="Conversation")
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(tz=UTC), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(tz=UTC),
        onupdate=lambda: datetime.now(tz=UTC),
        nullable=False,
    )

    messages: Mapped[list["ChatMessageRecord"]] = relationship(
        back_populates="thread", cascade="all, delete-orphan"
    )


class ChatMessageRecord(Base):
    """One user or assistant turn in a chat thread."""

    __tablename__ = "chat_messages"

    id: Mapped[UUIDType] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid4)
    thread_id: Mapped[UUIDType] = mapped_column(
        UUID(as_uuid=True), ForeignKey("chat_threads.id", ondelete="CASCADE"), nullable=False, index=True
    )
    role: Mapped[str] = mapped_column(String(16), nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    #: User rows: document_ids etc.; assistant rows: full ``ChatResponse`` JSON under ``chat_response``.
    metadata_json: Mapped[dict[str, object]] = mapped_column(JSON, default=dict)
    run_id: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(tz=UTC), nullable=False
    )

    thread: Mapped[ChatThreadRecord] = relationship(back_populates="messages")


class DispatchAuditRecord(Base):
    """Audit trail for external action dispatch attempts."""

    __tablename__ = "dispatch_audit"

    id: Mapped[UUIDType] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid4)
    approval_request_id: Mapped[UUIDType] = mapped_column(
        UUID(as_uuid=True), ForeignKey("approval_requests.id", ondelete="CASCADE"), nullable=False
    )
    target_system: Mapped[str] = mapped_column(String(32), nullable=False)
    status: Mapped[str] = mapped_column(String(32), nullable=False)
    idempotency_key: Mapped[str] = mapped_column(String(128), nullable=False, unique=True)
    response_json: Mapped[dict[str, object]] = mapped_column(JSON, default=dict)
    error_message: Mapped[str | None] = mapped_column(Text(), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(tz=UTC), nullable=False
    )
