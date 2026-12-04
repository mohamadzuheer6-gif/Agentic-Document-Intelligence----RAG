import type { ChatApiResponse } from "./chatFormatters";

/** HTTP/generation outcome only — excludes HITL and offline judge. */
export type RuntimeRunStatusUi = "success" | "failed" | "blocked";

/**
 * Browser-recorded human decision for external send (Slack / Monday), from
 * ``client_approval_resolution`` only. Includes deferred pending (saved for Action Review).
 */
export type ExternalSendHitlUi =
  | "not_applicable"
  | "approved"
  | "rejected"
  | "dispatched"
  | "pending_saved"
  /** Server (or run snapshot) still ``PENDING`` — matches DB / Action Review. */
  | "pending";

export function runtimeRunStatus(payload: ChatApiResponse, recordStatus: string): RuntimeRunStatusUi {
  const obs = payload.observability;
  if (recordStatus === "blocked_budget" || obs?.status === "blocked_budget") return "blocked";
  if (recordStatus === "error" || obs?.status === "error") return "failed";
  return "success";
}

export function runtimeStatusClass(s: RuntimeRunStatusUi): string {
  if (s === "blocked") return "text-amber-400/90";
  if (s === "failed") return "text-rose-400/90";
  return "text-emerald-400/90";
}

/** Resolve HITL / external-send state for Observability table and run detail. */
export function externalSendHitlStatus(payload: ChatApiResponse): ExternalSendHitlUi {
  const cr = payload.client_approval_resolution;
  const srv = (payload.server_approval_status ?? "").toUpperCase();

  if (cr?.status === "dispatched") return "dispatched";
  if (srv === "REJECTED" || cr?.status === "rejected") return "rejected";
  if (srv === "APPROVED" || cr?.status === "approved") return "approved";
  if (cr?.status === "left_pending") return "pending_saved";
  if (srv === "PENDING") return "pending";

  const hasApprovalRow =
    Boolean(payload.approval_id) &&
    (payload.pending_approval === true ||
      payload.observability?.approval_required === true ||
      payload.observability?.blocked_pending_approval === true ||
      payload.selected_operation === "draft_external_action");
  if (hasApprovalRow) return "pending";

  return "not_applicable";
}

/** Short label for table cells and detail rows. ``dispatched`` is shown as Approved (send completed). */
export function externalSendHitlLabel(s: ExternalSendHitlUi): string {
  switch (s) {
    case "approved":
    case "dispatched":
      return "Approved";
    case "rejected":
      return "Rejected";
    case "pending":
      return "Pending";
    case "pending_saved":
      return "Pending (saved)";
    case "not_applicable":
    default:
      return "—";
  }
}

export function externalSendHitlClass(s: ExternalSendHitlUi): string {
  if (s === "approved" || s === "dispatched") return "text-emerald-400/90";
  if (s === "rejected") return "text-rose-400/90";
  if (s === "pending" || s === "pending_saved") return "text-sky-300/90";
  return "text-slate-500";
}

/** Compact path for Runs detail — prefers backend ``execution_path`` (LangGraph-accurate). */
export function executionPathLabels(payload: ChatApiResponse): string[] {
  const fromServer = payload.execution_path;
  if (Array.isArray(fromServer) && fromServer.length > 0) {
    return fromServer;
  }
  const steps = payload.steps ?? [];
  const out: string[] = [];
  for (const s of steps) {
    const name = (s.step ?? "").toLowerCase();
    if (name.includes("intent")) {
      out.push("Classify intent");
    } else if (name.includes("search") || name === "search_documents") {
      out.push("Retrieve");
      out.push("Rerank");
    } else if (name.includes("generation")) {
      out.push("Generate");
    }
  }
  if (payload.selected_operation === "draft_external_action") {
    out.push("External draft");
  }
  return out.length > 0 ? out : ["(no pipeline steps recorded)"];
}

export function draftTargetFromResult(payload: ChatApiResponse): string {
  const r = payload.result ?? {};
  const nested = r.draft as { target_system?: string } | undefined;
  if (nested?.target_system) return String(nested.target_system);
  if (typeof r.target_system === "string") return r.target_system;
  return "—";
}
