export type PipelineStep = {
  step: string;
  detail: string;
  tool: string | null;
};

export type TokenUsage = {
  prompt_tokens: number;
  completion_tokens: number;
  total_tokens: number;
};

/** Mirrors backend ChatObservability — per-turn monitoring from /chat */
export type ChatObservability = {
  run_id: string;
  status: "success" | "error" | "blocked_budget" | "pending_approval";
  latency_ms: number;
  model: string;
  usage: TokenUsage;
  cost_usd: number;
  budget_remaining_usd?: number | null;
  budget_blocked: boolean;
  trace_id: string | null;
  trace_url: string | null;
  /** LangSmith project name when tracing is configured; open this project in Smith to see runs. */
  langsmith_project?: string | null;
  errors: string[];
  blocked_pending_approval: boolean;
  approval_required: boolean;
};

/**
 * Browser-only: synced after HITL actions on /approvals (or explicit “save for later”).
 * ``left_pending``: user chose to defer — server row stays PENDING; run/Observability treat the gate as handled.
 */
export type ClientApprovalResolution = {
  status: "approved" | "rejected" | "dispatched" | "left_pending";
  resolved_at: string;
};

/** Authoritative lifecycle from ``GET /approvals/{id}`` (merged in Observability UI only). */
export type ServerApprovalStatus = "PENDING" | "APPROVED" | "REJECTED";

export type ChatApiResponse = {
  /** Server chat thread this turn belongs to (multi-turn persistence). */
  thread_id?: string;
  message: string;
  selected_operation: string;
  intent_reasoning?: string | null;
  steps: PipelineStep[];
  /** Server-built tracing path (preferred over inferring from ``steps``). */
  execution_path?: string[];
  result: Record<string, unknown>;
  observability?: ChatObservability | null;
  document_ids?: string[];
  approval_id?: string | null;
  pending_approval?: boolean;
  payload_hash?: string | null;
  /** Set locally after approve/reject/dispatch so Observability stays in sync with HITL. */
  client_approval_resolution?: ClientApprovalResolution | null;
  /** Fetched from the API for Runs table / detail — current DB status for ``approval_id``. */
  server_approval_status?: ServerApprovalStatus | null;
  /** Internal LangGraph execute steps only (initial ``search_documents`` not listed here). */
  agent_steps_log?: string[];
  retrieval?: {
    query?: string;
    evidence?: { citations?: Array<Record<string, unknown>> };
    top_chunks?: Array<Record<string, unknown>>;
  };
};

export function assistantSummary(payload: ChatApiResponse): string {
  const r = payload.result ?? {};
  const answer =
    (r.answer as string | undefined) ??
    (r.summary as string | undefined) ??
    (r.comparison as string | undefined) ??
    "";
  return answer;
}

export function assistantActionItems(payload: ChatApiResponse): string[] {
  const raw = payload.result?.action_items;
  return Array.isArray(raw) ? raw.map((x) => String(x)) : [];
}

export function assistantDraft(payload: ChatApiResponse): { title: string; body: string; target?: string } | null {
  const r = payload.result ?? {};
  const nested = r.draft as { title?: string; body?: string; target_system?: string } | undefined;
  if (nested && (nested.title || nested.body)) {
    return {
      title: nested.title ?? "",
      body: nested.body ?? "",
      target: nested.target_system
    };
  }
  const title = r.draft_title as string | undefined;
  const body = r.draft_body as string | undefined;
  if (!title && !body) return null;
  return {
    title: title ?? "",
    body: body ?? "",
    target: r.target_system as string | undefined
  };
}

/** Distinct tool names from pipeline steps (non-null `tool` fields). */
export function uniqueToolsFromPayload(payload: ChatApiResponse): string[] {
  const names = payload.steps
    .map((s) => s.tool)
    .filter((t): t is string => typeof t === "string" && t.trim().length > 0);
  return [...new Set(names)];
}

/** Ordered steps for UI — includes phases without a tool name (shown as —). */
export type PipelineStepRow = {
  step: string;
  toolLabel: string;
  detailShort: string;
};

export function pipelineStepsOrdered(payload: ChatApiResponse): PipelineStepRow[] {
  return payload.steps.map((s) => ({
    step: s.step,
    toolLabel: typeof s.tool === "string" && s.tool.trim() ? s.tool : "—",
    detailShort: s.detail.length > 140 ? `${s.detail.slice(0, 140)}…` : s.detail
  }));
}

/** Map chat pipeline / API operation labels to LangGraph-style internal tool ids for display. */
const OPERATION_TO_INTERNAL_TOOL: Record<string, string> = {
  ask: "ask_documents",
  summarize: "summarize_document",
  compare: "compare_documents",
  action_items: "extract_action_items",
  draft_external_action: "draft_external_action"
};

const INTERNAL_STEP_LINE = /^Internal step:\s*(.+)$/i;

/**
 * Ordered internal tools for this run (initial retrieval first), for Observability.
 *
 * Priority: ``agent_steps_log`` from the API → ``execution_path`` internal lines →
 * ordered ``steps[].tool`` (legacy chat) → single tool from ``selected_operation``.
 */
export function buildAgentToolSequence(payload: ChatApiResponse): string[] {
  const log = payload.agent_steps_log;
  if (Array.isArray(log) && log.length > 0) {
    const cleaned = log.filter((x): x is string => typeof x === "string" && x.trim().length > 0);
    if (cleaned.length > 0) {
      return ["search_documents", ...cleaned];
    }
  }

  const fromPath: string[] = [];
  for (const line of payload.execution_path ?? []) {
    const m = INTERNAL_STEP_LINE.exec(String(line).trim());
    if (m) fromPath.push(m[1].trim());
  }
  if (fromPath.length > 0) {
    return ["search_documents", ...fromPath];
  }

  const fromSteps: string[] = [];
  for (const s of payload.steps ?? []) {
    const t = s.tool;
    if (t == null || typeof t !== "string" || !t.trim()) continue;
    if (t === "classify_intent") continue;
    if (t === "persist_approval") {
      fromSteps.push("draft_external_action");
      continue;
    }
    fromSteps.push(OPERATION_TO_INTERNAL_TOOL[t] ?? t);
  }
  if (fromSteps.length > 0) {
    if (fromSteps[0] !== "search_documents") {
      return ["search_documents", ...fromSteps];
    }
    return fromSteps;
  }

  const op = (payload.selected_operation ?? "").trim();
  if (op && OPERATION_TO_INTERNAL_TOOL[op]) {
    return ["search_documents", OPERATION_TO_INTERNAL_TOOL[op]];
  }
  if (op) return ["search_documents", op];

  return [];
}

/** Single-line tool chain for tables; optional max length with ellipsis. */
export function formatToolSequenceLine(payload: ChatApiResponse, maxLen?: number): string {
  const seq = buildAgentToolSequence(payload);
  if (seq.length === 0) return "—";
  const s = seq.join(" → ");
  if (maxLen != null && s.length > maxLen) return `${s.slice(0, Math.max(1, maxLen - 1))}…`;
  return s;
}

/** True when nothing was retrieved for this turn (cannot ground summary / Slack draft well). */
export function hasNoRetrievedChunks(payload: ChatApiResponse): boolean {
  const chunks = payload.retrieval?.top_chunks;
  return !Array.isArray(chunks) || chunks.length === 0;
}

/** One line for footer, e.g. "3 tools: classify_intent, search_documents, ask". */
export function formatToolsUsedLine(payload: ChatApiResponse): string | null {
  const tools = uniqueToolsFromPayload(payload);
  if (tools.length === 0) return null;
  const n = tools.length;
  return `${n} tool${n === 1 ? "" : "s"}: ${tools.join(", ")}`;
}
