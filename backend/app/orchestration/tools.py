"""Tool implementations for orchestration workflows."""

from app.orchestration.generation import AnalysisGenerator, GenerationResult
from app.orchestration.state import ExternalActionDraft
from app.orchestration.tool_contracts import (
    CompareDocumentsInput,
    CompareDocumentsOutput,
    DraftExternalActionInput,
    DraftExternalActionOutput,
    ExtractActionItemsInput,
    ExtractActionItemsOutput,
    SearchDocumentsInput,
    SearchDocumentsOutput,
    SummarizeDocumentInput,
    SummarizeDocumentOutput,
)
from app.retrieval.schemas import RetrievalResult
from app.retrieval.service import RetrievalService


class OrchestrationTools:
    """Thin tool layer over retrieval and evidence payloads."""

    def __init__(self, retrieval_service: RetrievalService) -> None:
        self._retrieval_service = retrieval_service
        self._generator = AnalysisGenerator()

    async def search_documents(self, input_data: SearchDocumentsInput) -> SearchDocumentsOutput:
        scope = input_data.document_ids if input_data.document_ids else None
        retrieval = await self._retrieval_service.retrieve(input_data.query, document_ids=scope)
        return SearchDocumentsOutput(retrieval=retrieval)

    async def ask_documents(
        self,
        query: str,
        retrieval: RetrievalResult,
        *,
        artifact_context: str | None = None,
        conversation_history: str | None = None,
    ) -> tuple[dict[str, object], GenerationResult]:
        """Answer a user question grounded in retrieved evidence."""
        gen = await self._generator.generate(
            operation="ask",
            query=query,
            retrieval=retrieval,
            artifact_context=artifact_context,
            conversation_history=conversation_history,
        )
        answer = str(gen.payload.get("answer", "No relevant context found."))
        return {"answer": answer}, gen

    async def summarize_document(
        self, input_data: SummarizeDocumentInput
    ) -> tuple[SummarizeDocumentOutput, GenerationResult]:
        gen = await self._generator.generate(
            operation="summarize",
            query=input_data.query,
            retrieval=input_data.retrieval,
            artifact_context=input_data.artifact_context,
            conversation_history=input_data.conversation_history,
        )
        summary = str(gen.payload.get("summary", "No relevant document content found."))
        return (
            SummarizeDocumentOutput(
                summary=summary,
                citations=_citations_from_retrieval(input_data.retrieval),
            ),
            gen,
        )

    async def compare_documents(self, input_data: CompareDocumentsInput) -> tuple[CompareDocumentsOutput, GenerationResult]:
        gen = await self._generator.generate(
            operation="compare",
            query=input_data.query,
            retrieval=input_data.retrieval,
            artifact_context=input_data.artifact_context,
            conversation_history=input_data.conversation_history,
        )
        comparison = str(gen.payload.get("comparison", "Insufficient evidence to compare multiple documents."))
        return (
            CompareDocumentsOutput(
                comparison=comparison,
                citations=_citations_from_retrieval(input_data.retrieval),
            ),
            gen,
        )

    async def extract_action_items(
        self, input_data: ExtractActionItemsInput
    ) -> tuple[ExtractActionItemsOutput, GenerationResult]:
        gen = await self._generator.generate(
            operation="action_items",
            query=input_data.query,
            retrieval=input_data.retrieval,
            artifact_context=input_data.artifact_context,
            conversation_history=input_data.conversation_history,
        )
        raw_items = gen.payload.get("action_items", [])
        action_items = [str(item) for item in raw_items] if isinstance(raw_items, list) else []
        if not action_items:
            action_items = ["No actionable evidence found."]
        return (
            ExtractActionItemsOutput(
                action_items=action_items,
                citations=_citations_from_retrieval(input_data.retrieval),
            ),
            gen,
        )

    async def draft_external_action(
        self,
        input_data: DraftExternalActionInput,
    ) -> tuple[DraftExternalActionOutput, GenerationResult]:
        gen = await self._generator.generate(
            operation="draft_external_action",
            query=input_data.query,
            retrieval=input_data.retrieval,
            artifact_context=input_data.artifact_context,
            conversation_history=input_data.conversation_history,
        )
        title = str(gen.payload.get("draft_title", "Proposed external update"))
        body = str(gen.payload.get("draft_body", "No content available for draft."))
        target = str(gen.payload.get("target_system", "pending_selection"))
        if target not in {"pending_selection", "slack", "monday"}:
            target = "pending_selection"
        draft = ExternalActionDraft(
            target_system=target,
            title=title,
            body=body[:500],
            approval_required=True,
        )
        return (
            DraftExternalActionOutput(
                draft=draft,
                citations=_citations_from_retrieval(input_data.retrieval),
            ),
            gen,
        )


def _citations_from_retrieval(retrieval: RetrievalResult) -> list[dict[str, object]]:
    """Convert retrieval citations into plain serializable dicts."""
    return [citation.model_dump() for citation in retrieval.evidence.citations]
