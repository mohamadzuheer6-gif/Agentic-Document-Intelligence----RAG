/** Local run history for the Evaluation console (browser-only; server sends observability in /chat). */

import type { ChatApiResponse, ClientApprovalResolution } from "./chatFormatters";

const MAX_RUNS = 40;
const STORAGE_KEY = "docintel-eval-runs";

export type RunStatus = "success" | "error" | "blocked_budget" | "pending_approval";

export type StoredRunRecord = {
  /** Prefer server `observability.run_id` when present */
  run_id: string;
  savedAt: string;
  latency_ms: number;
  task_type: string;
  status: RunStatus;
  error_message?: string;
  payload: ChatApiResponse;
};

function parseRuns(raw: string | null): StoredRunRecord[] {
  if (!raw) return [];
  try {
    const data = JSON.parse(raw) as unknown;
    if (!Array.isArray(data)) return [];
    return data.filter((x) => x && typeof (x as StoredRunRecord).run_id === "string") as StoredRunRecord[];
  } catch {
    return [];
  }
}

export function loadRuns(): StoredRunRecord[] {
  if (typeof window === "undefined") return [];
  try {
    return parseRuns(localStorage.getItem(STORAGE_KEY));
  } catch {
    return [];
  }
}

export function appendRun(
  partial: Omit<StoredRunRecord, "run_id" | "savedAt"> & { run_id?: string }
): StoredRunRecord {
  const run_id = partial.run_id ?? crypto.randomUUID();
  const savedAt = new Date().toISOString();
  const full: StoredRunRecord = { ...partial, run_id, savedAt };
  if (typeof window === "undefined") return full;
  try {
    const next = [full, ...loadRuns()].slice(0, MAX_RUNS);
    localStorage.setItem(STORAGE_KEY, JSON.stringify(next));
  } catch {
    /* quota */
  }
  return full;
}

export function clearRuns(): void {
  if (typeof window === "undefined") return;
  try {
    localStorage.removeItem(STORAGE_KEY);
  } catch {
    /* ignore */
  }
}

/** Merge HITL outcome into a stored chat payload (generation succeeded; gate cleared). */
export function applyClientApprovalResolution(
  payload: ChatApiResponse,
  resolution: ClientApprovalResolution
): ChatApiResponse {
  const obs = payload.observability;
  const nextObs =
    obs != null
      ? {
          ...obs,
          status: "success" as const,
          blocked_pending_approval: false,
          approval_required: false
        }
      : obs;
  return {
    ...payload,
    pending_approval: false,
    observability: nextObs,
    client_approval_resolution: resolution
  };
}

function deriveRecordStatus(payload: ChatApiResponse): RunStatus {
  const obs = payload.observability;
  if (obs?.status === "blocked_budget") return "blocked_budget";
  if (obs?.status === "error") return "error";
  if (payload.client_approval_resolution) return "success";
  if (payload.pending_approval || obs?.status === "pending_approval") return "pending_approval";
  return "success";
}

/**
 * Update a run in localStorage by run_id (stored id or observability.run_id).
 * If `approvalIdFallback` is set, matches `payload.approval_id` when run id lookup fails.
 * Fires `docintel-runs-updated` so Observability & Evaluation can refresh.
 */
export function patchRunPayload(
  runId: string,
  mutator: (payload: ChatApiResponse) => ChatApiResponse,
  approvalIdFallback?: string
): StoredRunRecord | null {
  if (typeof window === "undefined") return null;
  const runs = loadRuns();
  let idx = -1;
  if (runId) {
    idx = runs.findIndex((r) => r.run_id === runId || r.payload.observability?.run_id === runId);
  }
  if (idx === -1 && approvalIdFallback) {
    idx = runs.findIndex((r) => r.payload.approval_id === approvalIdFallback);
  }
  if (idx === -1) return null;
  const rec = runs[idx];
  const nextPayload = mutator(rec.payload);
  const nextRecord: StoredRunRecord = {
    ...rec,
    payload: nextPayload,
    status: deriveRecordStatus(nextPayload)
  };
  runs[idx] = nextRecord;
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(runs));
  } catch {
    return null;
  }
  window.dispatchEvent(new CustomEvent("docintel-runs-updated"));
  window.dispatchEvent(new CustomEvent("docintel-approvals-changed"));
  return nextRecord;
}
