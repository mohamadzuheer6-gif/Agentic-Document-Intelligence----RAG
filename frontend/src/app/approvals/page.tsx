"use client";

import { useCallback, useEffect, useState } from "react";

import { apiGet, apiPost } from "../../lib/api";

type ApprovalRow = {
  approval_id: string;
  status: string;
  draft_action: Record<string, unknown>;
  evidence: Record<string, unknown>;
  reason: string | null;
  updated_at: string;
};

type DispatchResponse = {
  status: string;
  target_system: string | null;
  response: Record<string, unknown> | null;
};

type Filter = "all" | "pending" | "approved" | "rejected";

function statusKey(s: string): string {
  return (s || "").toUpperCase();
}

function isPendingStatus(s: string): boolean {
  return statusKey(s) === "PENDING";
}

function isApprovedStatus(s: string): boolean {
  return statusKey(s) === "APPROVED";
}

function isRejectedStatus(s: string): boolean {
  return statusKey(s) === "REJECTED";
}

function targetLabel(draft: Record<string, unknown>): string {
  const t = String(draft.target_system ?? draft.target ?? "").toLowerCase();
  if (t === "slack" || t === "monday") return t;
  return t || "—";
}

function evidenceSummary(ev: Record<string, unknown>): string {
  const keys = Object.keys(ev);
  if (keys.length === 0) return "(empty)";
  return `${keys.length} field(s): ${keys.slice(0, 8).join(", ")}${keys.length > 8 ? "…" : ""}`;
}

function statusQueryParam(filter: Filter): string | null {
  if (filter === "all") return null;
  if (filter === "pending") return "PENDING";
  if (filter === "approved") return "APPROVED";
  return "REJECTED";
}

function notifyApprovalObservers() {
  if (typeof window !== "undefined") {
    window.dispatchEvent(new CustomEvent("docintel-approvals-changed"));
  }
}

export default function ApprovalsPage() {
  const [filter, setFilter] = useState<Filter>("all");
  const [rows, setRows] = useState<ApprovalRow[]>([]);
  const [latestError, setLatestError] = useState<string | null>(null);
  const [dispatchApprovalId, setDispatchApprovalId] = useState("");
  const [dispatchKey, setDispatchKey] = useState("dispatch-001");
  const [lastDispatch, setLastDispatch] = useState<{ approval_id: string; result: DispatchResponse } | null>(null);
  const [rowBusy, setRowBusy] = useState<Record<string, boolean>>({});

  /** Deep-link from chat “Leave as Pending” → focus Pending tab. */
  useEffect(() => {
    if (typeof window === "undefined") return;
    const v = new URLSearchParams(window.location.search).get("view");
    if (v === "pending" || v === "approved" || v === "rejected") {
      setFilter(v);
    } else if (v === "all") {
      setFilter("all");
    }
  }, []);

  const load = useCallback(async () => {
    setLatestError(null);
    try {
      const q = statusQueryParam(filter);
      const path = q == null ? "/approvals" : `/approvals?status=${encodeURIComponent(q)}`;
      const out = (await apiGet(path)) as ApprovalRow[];
      setRows(out);
      notifyApprovalObservers();
    } catch (e) {
      setLatestError(e instanceof Error ? e.message : String(e));
    }
  }, [filter]);

  useEffect(() => {
    void load();
  }, [load]);

  const dispatchManual = async () => {
    setLatestError(null);
    setLastDispatch(null);
    try {
      const result = (await apiPost(`/approvals/${dispatchApprovalId}/dispatch`, {
        idempotency_key: dispatchKey
      })) as DispatchResponse;
      setLastDispatch({ approval_id: dispatchApprovalId, result });
      notifyApprovalObservers();
    } catch (e) {
      setLatestError(e instanceof Error ? e.message : String(e));
    }
  };

  const setBusy = (id: string, v: boolean) => {
    setRowBusy((b) => ({ ...b, [id]: v }));
  };

  const approveAndSend = async (approvalId: string) => {
    setLatestError(null);
    setBusy(approvalId, true);
    try {
      await apiPost(`/approvals/${approvalId}/approve`, { reason: "validated" });
      const key =
        typeof crypto !== "undefined" && crypto.randomUUID ? crypto.randomUUID() : String(Date.now());
      await apiPost(`/approvals/${approvalId}/dispatch`, { idempotency_key: `dispatch-${key}` });
      await load();
      notifyApprovalObservers();
    } catch (e) {
      setLatestError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(approvalId, false);
    }
  };

  const rejectRow = async (approvalId: string, reason: string) => {
    setLatestError(null);
    setBusy(approvalId, true);
    try {
      await apiPost(`/approvals/${approvalId}/reject`, { reason: reason.trim() || "rejected" });
      await load();
      notifyApprovalObservers();
    } catch (e) {
      setLatestError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(approvalId, false);
    }
  };

  const intro =
    filter === "rejected" ? (
      <p className="mt-1 max-w-2xl text-sm text-slate-400">
        <span className="text-slate-300">REJECTED</span> Slack / Monday drafts. Each row shows the rejection reason.
      </p>
    ) : filter === "approved" ? (
      <p className="mt-1 max-w-2xl text-sm text-slate-400">
        <span className="text-slate-300">APPROVED</span> actions (dispatch may already have run from chat or here). Use
        dispatch below to send if still needed (idempotency protected).
      </p>
    ) : filter === "pending" ? (
      <p className="mt-1 max-w-2xl text-sm text-slate-400">
        <span className="text-slate-300">PENDING</span> — awaiting Approve &amp; send or Reject. Same rows as left
        &quot;pending&quot; in chat.
      </p>
    ) : (
      <p className="mt-1 max-w-2xl text-sm text-slate-400">
        All approval requests: <span className="text-slate-300">PENDING</span>,{" "}
        <span className="text-slate-300">APPROVED</span>, and <span className="text-slate-300">REJECTED</span>.
      </p>
    );

  const emptyMessage =
    filter === "rejected"
      ? "No rejected approvals."
      : filter === "approved"
        ? "No approved approvals."
        : filter === "pending"
          ? "No pending approvals."
          : "No approvals yet.";

  const filterButtons: [Filter, string][] = [
    ["all", "All"],
    ["pending", "Pending"],
    ["approved", "Approved"],
    ["rejected", "Rejected"]
  ];

  return (
    <main className="mx-auto max-w-4xl px-4 pb-12 pt-0">
      <div className="mb-6 border-b border-slate-800/80 pb-4">
        <h1 className="text-2xl font-bold tracking-tight text-slate-100">Action Review</h1>
        {intro}
      </div>

      {latestError ? (
        <div className="mb-4 rounded-lg border border-red-500/60 bg-red-950/40 p-3 text-sm text-red-200">{latestError}</div>
      ) : null}

      <div className="mb-4 flex flex-wrap gap-2">
        {filterButtons.map(([f, label]) => (
          <button
            key={f}
            type="button"
            onClick={() => setFilter(f)}
            className={`rounded-lg px-3 py-1.5 text-sm font-medium ${
              filter === f ? "bg-slate-700 text-white ring-1 ring-slate-500" : "bg-slate-900 text-slate-400 hover:bg-slate-800"
            }`}
          >
            {label}
          </button>
        ))}
        <button
          type="button"
          className="rounded-lg border border-slate-700 px-3 py-1.5 text-sm text-slate-300 hover:bg-slate-900"
          onClick={() => void load()}
        >
          Refresh
        </button>
      </div>

      <div className="space-y-4">
        {rows.length === 0 ? (
          <p className="text-sm text-slate-500">{emptyMessage}</p>
        ) : (
          rows.map((a) => (
            <article
              key={a.approval_id}
              className={`rounded-xl border p-4 ${
                isRejectedStatus(a.status)
                  ? "border-rose-900/40 bg-slate-950/50 ring-1 ring-rose-950/30"
                  : "border-slate-800 bg-slate-950/50"
              }`}
            >
              <div className="flex flex-wrap items-start justify-between gap-2">
                <div>
                  <div className="font-mono text-xs text-slate-500">{a.approval_id}</div>
                  <div className="mt-1 text-sm text-slate-200">
                    Target: <span className="font-medium uppercase text-slate-300">{targetLabel(a.draft_action)}</span>
                  </div>
                </div>
                <span
                  className={`rounded-md px-2 py-0.5 text-xs font-semibold uppercase tracking-wide ring-1 ${
                    isApprovedStatus(a.status)
                      ? "bg-emerald-950/60 text-emerald-300 ring-emerald-800/60"
                      : isRejectedStatus(a.status)
                        ? "bg-rose-950/50 text-rose-300 ring-rose-800/60"
                        : isPendingStatus(a.status)
                          ? "bg-amber-950/50 text-amber-200 ring-amber-800/50"
                          : "bg-slate-800 text-slate-400 ring-slate-700"
                  }`}
                >
                  {statusKey(a.status)}
                </span>
              </div>

              {isRejectedStatus(a.status) ? (
                <div className="mt-3 rounded-lg border border-rose-900/50 bg-rose-950/20 p-3">
                  <div className="text-[11px] font-semibold uppercase tracking-wide text-rose-300/90">Reason</div>
                  <p className="mt-1 text-sm leading-relaxed text-slate-100">{a.reason?.trim() ? a.reason : "—"}</p>
                </div>
              ) : null}

              <div className="mt-3 grid gap-3 sm:grid-cols-2">
                <div>
                  <div className="mb-1 text-xs text-slate-500">Payload preview (draft_action)</div>
                  <pre className="max-h-40 overflow-auto rounded border border-slate-800 bg-black/40 p-2 text-[11px] leading-relaxed text-slate-300">
                    {JSON.stringify(a.draft_action, null, 2)}
                  </pre>
                </div>
                <div>
                  <div className="mb-1 text-xs text-slate-500">Linked evidence summary</div>
                  <p className="text-sm text-slate-400">{evidenceSummary(a.evidence)}</p>
                  <details className="mt-2">
                    <summary className="cursor-pointer text-xs text-slate-500">Full evidence JSON</summary>
                    <pre className="mt-2 max-h-40 overflow-auto rounded border border-slate-800 bg-black/40 p-2 text-[11px] text-slate-400">
                      {JSON.stringify(a.evidence, null, 2)}
                    </pre>
                  </details>
                </div>
              </div>

              {isApprovedStatus(a.status) && a.reason ? <p className="mt-2 text-xs text-slate-500">Note: {a.reason}</p> : null}
              <p className="mt-1 text-[11px] text-slate-600">Updated: {new Date(a.updated_at).toLocaleString()}</p>

              {isPendingStatus(a.status) ? (
                <PendingRowActions
                  busy={!!rowBusy[a.approval_id]}
                  onApproveSend={() => void approveAndSend(a.approval_id)}
                  onReject={(reason) => void rejectRow(a.approval_id, reason)}
                />
              ) : null}
            </article>
          ))
        )}
      </div>

      <section className="mt-10 rounded-xl border border-slate-800 bg-slate-900/40 p-4">
        <h2 className="mb-2 text-sm font-semibold text-slate-300">Dispatch (APPROVED only)</h2>
        <p className="mb-3 text-xs text-slate-500">
          Paste an approval ID that is already <span className="text-slate-400">APPROVED</span>, set an idempotency key,
          then dispatch (e.g. retry after a failed send).
        </p>
        <div className="flex max-w-xl flex-col gap-2 sm:flex-row sm:items-end">
          <div className="flex-1">
            <label className="text-xs text-slate-500">Approval ID</label>
            <input
              value={dispatchApprovalId}
              onChange={(e) => setDispatchApprovalId(e.target.value)}
              className="mt-1 w-full rounded border border-slate-700 bg-slate-950 p-2 font-mono text-sm"
            />
          </div>
          <div className="flex-1">
            <label className="text-xs text-slate-500">Idempotency key</label>
            <input
              value={dispatchKey}
              onChange={(e) => setDispatchKey(e.target.value)}
              className="mt-1 w-full rounded border border-slate-700 bg-slate-950 p-2 text-sm"
            />
          </div>
          <button
            type="button"
            className="rounded-lg bg-amber-700 px-4 py-2 text-sm font-medium text-white hover:bg-amber-600"
            onClick={() => void dispatchManual()}
          >
            Dispatch
          </button>
        </div>
        {lastDispatch ? (
          <div className="mt-4 rounded border border-slate-700 bg-slate-950/80 p-3 text-sm">
            <div className="text-xs text-slate-500">Dispatch result for {lastDispatch.approval_id}</div>
            <div className="mt-1 text-slate-200">
              status: <span className="font-mono">{lastDispatch.result.status}</span>
              {lastDispatch.result.target_system ? (
                <>
                  {" "}
                  · target: <span className="font-mono">{lastDispatch.result.target_system}</span>
                </>
              ) : null}
            </div>
            {lastDispatch.result.response && Object.keys(lastDispatch.result.response).length > 0 ? (
              <pre className="mt-2 max-h-48 overflow-auto text-xs text-slate-400">
                {JSON.stringify(lastDispatch.result.response, null, 2)}
              </pre>
            ) : null}
          </div>
        ) : null}
      </section>
    </main>
  );
}

function PendingRowActions({
  busy,
  onApproveSend,
  onReject
}: {
  busy: boolean;
  onApproveSend: () => void;
  onReject: (reason: string) => void;
}) {
  const [reason, setReason] = useState("not acceptable");
  return (
    <div className="mt-4 border-t border-slate-800 pt-3">
      <p className="mb-2 text-xs text-amber-200/90">Status PENDING — approve and send to Slack/Monday, or reject.</p>
      <div className="flex flex-wrap gap-2">
        <button
          type="button"
          disabled={busy}
          className="rounded-md bg-emerald-700 px-3 py-1.5 text-xs font-medium text-white hover:bg-emerald-600 disabled:opacity-50"
          onClick={onApproveSend}
        >
          Approve &amp; send
        </button>
        <button
          type="button"
          disabled={busy}
          className="rounded-md bg-slate-700 px-3 py-1.5 text-xs text-slate-200 hover:bg-slate-600 disabled:opacity-50"
          onClick={() => onReject(reason)}
        >
          Reject
        </button>
      </div>
      <label className="mt-2 block text-xs text-slate-500">
        Reject reason
        <input
          value={reason}
          onChange={(e) => setReason(e.target.value)}
          className="mt-1 w-full max-w-md rounded border border-slate-700 bg-slate-950 px-2 py-1 text-slate-200"
        />
      </label>
    </div>
  );
}
