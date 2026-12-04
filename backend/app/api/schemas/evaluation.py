"""Schemas for evaluation endpoints (proxy overlap harness, benchmark, online samples)."""

from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, Field

from app.api.schemas.query_requests import TokenUsage


class LlmJudgeResult(BaseModel):
    """Structured output from the baseline LLM judge (one call per golden row)."""

    used: bool
    model: str | None = None
    grounded_in_context: bool | None = None
    answers_question: bool | None = None
    faithfulness_1_5: int | None = Field(None, ge=1, le=5)
    relevance_1_5: int | None = Field(None, ge=1, le=5)
    findings: str = ""
    verdict: str = "skipped"
    matches_expectation: bool | None = None
    error: str | None = None


class CostEventView(BaseModel):
    """Single logged model-cost event."""

    operation: str
    tokens_in: int
    tokens_out: int
    usd_cost: float
    timestamp: str


class EvaluationSummaryResponse(BaseModel):
    """Evaluation and observability overview for product stakeholders."""

    cost_total_usd: float
    hard_budget_usd: float
    budget_utilization_pct: float
    total_calls: int
    total_tokens_in: int
    total_tokens_out: int
    avg_cost_per_call_usd: float
    ragas_available: bool = Field(
        description="True if the ragas Python package imports; does not mean Ragas metrics are executed.",
    )
    langsmith_enabled: bool
    langsmith_project: str
    recent_cost_events: list[CostEventView] = Field(default_factory=list)
    recent_documents: list[dict[str, object]] = Field(default_factory=list)
    recent_approvals: list[dict[str, object]] = Field(default_factory=list)


class RagasRunRequest(BaseModel):
    """Payload for running an on-demand Ragas harness check."""

    questions: list[str] = Field(default_factory=list)
    answers: list[str] = Field(default_factory=list)
    contexts: list[list[str]] = Field(default_factory=list)


class RagasCaseResult(BaseModel):
    """One baseline suite row after a run."""

    id: str
    title: str
    category: str
    validates: str
    edge_kind: str | None = None
    expect_row_pass: bool
    expect_judge_grounded: bool = True
    answer_relevancy_proxy: float
    faithfulness_proxy: float
    context_recall_proxy: float
    context_precision_proxy: float = 0.0
    metric_pass: bool
    aligned_with_expectation: bool
    llm_judge: LlmJudgeResult | None = None
    expected_outcome: str = ""
    actual_outcome: str = ""
    row_verdict: str = ""
    judge_verdict: str = ""
    metrics_proxy: dict[str, object] = Field(default_factory=dict)
    metrics_judge: dict[str, object] | None = None
    short_finding: str = ""


class RagasSuiteCatalogItem(BaseModel):
    """Static catalog entry (no scores) for UI tables."""

    id: str
    title: str
    category: str
    validates: str
    edge_kind: str | None = None
    expect_row_pass: bool = True
    expect_judge_grounded: bool = True


class RagasSuiteCatalogResponse(BaseModel):
    """Predefined RAG evaluation suite for product-aligned checks."""

    suite_version: str
    cases: list[RagasSuiteCatalogItem]


class RagasRunResponse(BaseModel):
    """Proxy overlap harness response (legacy path name includes 'ragas')."""

    status: str
    evaluation_metric_family: str = Field(
        default="token_overlap_proxy",
        description="Scores are deterministic lexical/n-gram proxies, not full Ragas metric suite.",
    )
    ragas_available: bool
    overall_pass: bool
    evaluation_source: str
    question_count: int
    answer_count: int
    context_count: int
    metrics: dict[str, object] = Field(default_factory=dict)
    metric_rows: list[dict[str, object]] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
    case_results: list[RagasCaseResult] = Field(default_factory=list)
    suite_version: str | None = None
    aggregate_proxy_pass: bool | None = None
    llm_judge_enabled: bool = False
    llm_judge_overall_pass: bool | None = None


class JudgeTurnRequest(BaseModel):
    """Offline LLM judge for one turn (no proxy overlap metrics)."""

    question: str = Field(min_length=1)
    answer: str = Field(min_length=1)
    contexts: list[str] = Field(default_factory=list)
    expect_judge_grounded: bool = True


class JudgeTurnResponse(BaseModel):
    """Minimal judge output for Evaluation UI."""

    verdict: str
    grounded_in_context: bool | None = None
    answers_question: bool | None = None
    matches_expectation: bool | None = None
    short_finding: str = ""
    used: bool = False
    error: str | None = None
    faithfulness_1_5: int | None = Field(None, ge=1, le=5)
    relevance_1_5: int | None = Field(None, ge=1, le=5)


class BaselineSuiteJudgeRow(BaseModel):
    """One baseline row — judge only (no proxy metrics)."""

    test_id: str
    title: str
    edge_kind: str | None = None
    expected_behavior: str
    judge_verdict: str
    grounded: bool | None = None
    answers_question: bool | None = None
    matches_expected: bool | None = None
    short_finding: str = ""
    faithfulness_1_5: int | None = Field(None, ge=1, le=5)
    relevance_1_5: int | None = Field(None, ge=1, le=5)
    judge_used: bool = False
    category: str = ""
    question: str = ""
    golden_context_preview: str = ""
    reference_answer: str = ""


class BaselineSuiteJudgeResponse(BaseModel):
    """Baseline golden suite evaluated with offline LLM judge only."""

    suite_verdict_pass: bool
    rows_passed: int
    rows_total: int
    executed_at: str
    judge_model: str
    rows: list[BaselineSuiteJudgeRow]


class ScoreTurnRequest(BaseModel):
    """Score one agent turn against retrieved contexts (proxy metrics for UI cards)."""

    question: str = Field(min_length=1)
    answer: str = Field(min_length=1)
    contexts: list[str] = Field(default_factory=list)
    citation_texts: list[str] | None = None


class ScoreTurnResponse(BaseModel):
    """Grounding + retrieval quality for one run (proxy; same thresholds as harness)."""

    faithfulness_proxy: float
    answer_relevancy_proxy: float
    context_recall_proxy: float
    context_precision_proxy: float
    citation_correctness_proxy: float | None
    overall_pass: bool
    metric_cards: list[dict[str, object]]
    scoring_notes: list[str] = Field(default_factory=list)
    embedding_boost_applied: bool = False
    notes: list[str] = Field(
        default_factory=lambda: [
            "Proxy scores: token overlap plus char n-gram Jaccard; optional embedding cosine boost for relevance/recall.",
        ]
    )


class BenchmarkCatalogCase(BaseModel):
    """One predefined benchmark test (catalog only; no run metrics)."""

    test_id: str
    title: str
    category: str
    expected_behavior: str
    expected_tools: list[str]
    question: str
    reference_answer: str | None = None
    edge_kind: str | None = None
    expect_judge_grounded: bool = True
    expect_strict_suite_match: bool = True


class BenchmarkCatalogResponse(BaseModel):
    """Full stored benchmark suite for fixed Eval table rows."""

    suite_version: str
    cases: list[BenchmarkCatalogCase]


class BenchmarkJudgeBlock(BaseModel):
    """LLM judge slice for one benchmark row."""

    used: bool = False
    verdict: str = "skipped"
    grounded_in_context: bool | None = None
    answers_question: bool | None = None
    matches_expectation: bool | None = None
    short_finding: str = ""
    faithfulness_1_5: int | None = Field(None, ge=1, le=5)
    relevance_1_5: int | None = Field(None, ge=1, le=5)


class BenchmarkFullRunRequest(BaseModel):
    """Optional overrides for benchmark execution."""

    retrieval_mode: str | None = Field(
        default=None,
        description="isolated (golden contexts into the real graph) or e2e (real pgvector + rerank). "
        "Legacy names synthetic/live are accepted. Defaults to BENCHMARK_RETRIEVAL_MODE.",
    )


class BenchmarkFullRunRow(BaseModel):
    """One benchmark row after intent (diagnostic) → LangGraph loop → judge."""

    test_id: str
    title: str
    category: str
    expected_behavior: str
    question: str = ""
    reference_answer: str | None = None
    expected_tools: list[str] = Field(default_factory=list)
    execution_status: str
    error: str | None = None
    latency_ms: float = 0.0
    classified_operation: str | None = Field(
        default=None, description="Operation returned by intent classification (diagnostic)."
    )
    executed_operation: str | None = Field(
        default=None,
        description="Operation reflected in the graph response (final tool / API operation).",
    )
    intent_matches_expected: bool = Field(
        default=True,
        description="Diagnostic: True when classify_intent matches the suite expected operation.",
    )
    suite_row_pass: bool = Field(
        default=False,
        description="True when this row satisfies the suite aggregate bar (may differ from judge verdict alone).",
    )
    intent_reasoning: str = ""
    agent_answer: str = ""
    result_payload: dict[str, Any] = Field(default_factory=dict)
    retrieval: dict[str, Any] = Field(default_factory=dict)
    retrieval_preview: str = ""
    citations: list[dict[str, Any]] = Field(default_factory=list)
    usage: TokenUsage = Field(default_factory=TokenUsage)
    cost_usd: float = 0.0
    matches_expected_tools: bool = False
    matches_expected_behavior: bool | None = None
    actual_tools: list[str] = Field(default_factory=list)
    judge: BenchmarkJudgeBlock = Field(default_factory=BenchmarkJudgeBlock)
    failure_reasons: list[str] = Field(default_factory=list)
    retrieval_source: str = Field(
        default="isolated",
        description="isolated = golden contexts injected into the real agent loop; e2e = real retrieval in that loop.",
    )


class BenchmarkFullRunResponse(BaseModel):
    """Aggregate result after running every stored benchmark through the LangGraph loop + judge."""

    run_id: UUID | None = Field(default=None, description="Persisted benchmark_runs.id when storage succeeds.")
    suite_verdict_pass: bool
    rows_passed: int
    rows_total: int
    executed_at: str
    judge_model: str
    generation_model: str
    retrieval_mode: str = "isolated"
    rows: list[BenchmarkFullRunRow]


class BenchmarkRunSummary(BaseModel):
    """One stored benchmark run (list view)."""

    run_id: UUID
    suite_version: str
    retrieval_mode: str
    started_at: str
    completed_at: str | None
    suite_verdict_pass: bool
    rows_passed: int
    rows_total: int
    judge_model: str
    generation_model: str


class BenchmarkRunListResponse(BaseModel):
    runs: list[BenchmarkRunSummary]


class OnlineEvalSampleItem(BaseModel):
    id: UUID
    run_id: str
    created_at: str
    query_text: str
    answer_text: str
    operation: str
    source_route: str = Field(
        default="chat",
        description="chat = POST /chat, query = POST /query",
    )
    citations_count: int
    latency_ms: float
    cost_usd: float
    review_status: str = Field(
        description="pending | judged | skipped (legacy helpful/not_helpful rows are reported as judged).",
    )
    review_note: str | None = None
    judge_used: bool = Field(
        default=False,
        description="True when the offline LLM judge ran successfully (used=True in judge payload).",
    )
    judge_verdict: str | None = None
    judge_short_finding: str | None = None


class OnlineEvalListResponse(BaseModel):
    samples: list[OnlineEvalSampleItem]


class OnlineEvalReviewRequest(BaseModel):
    """Mark a sample as intentionally skipped (no LLM judge)."""

    review_status: Literal["skipped"] = Field(description="Must be skipped.")
