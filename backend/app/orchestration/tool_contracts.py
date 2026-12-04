"""Tool input and output contracts."""

from pydantic import BaseModel, Field

from app.orchestration.state import ExternalActionDraft
from app.retrieval.schemas import RetrievalResult


class SearchDocumentsInput(BaseModel):
    query: str
    document_ids: list[str] = Field(default_factory=list)


class SearchDocumentsOutput(BaseModel):
    retrieval: RetrievalResult


class SummarizeDocumentInput(BaseModel):
    query: str
    retrieval: RetrievalResult
    artifact_context: str | None = None
    conversation_history: str | None = None


class SummarizeDocumentOutput(BaseModel):
    summary: str
    citations: list[dict[str, object]]


class CompareDocumentsInput(BaseModel):
    query: str
    retrieval: RetrievalResult
    artifact_context: str | None = None
    conversation_history: str | None = None


class CompareDocumentsOutput(BaseModel):
    comparison: str
    citations: list[dict[str, object]]


class ExtractActionItemsInput(BaseModel):
    query: str
    retrieval: RetrievalResult
    artifact_context: str | None = None
    conversation_history: str | None = None


class ExtractActionItemsOutput(BaseModel):
    action_items: list[str]
    citations: list[dict[str, object]]


class DraftExternalActionInput(BaseModel):
    query: str
    retrieval: RetrievalResult
    artifact_context: str | None = None
    conversation_history: str | None = None


class DraftExternalActionOutput(BaseModel):
    draft: ExternalActionDraft
    citations: list[dict[str, object]]
