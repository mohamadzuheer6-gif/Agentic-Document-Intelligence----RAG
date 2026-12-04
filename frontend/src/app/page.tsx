"use client";

import Link from "next/link";
import { useCallback, useEffect, useMemo, useState } from "react";

import { RetrievalEvidence } from "../components/RetrievalEvidence";
import { Section } from "../components/Section";
import { apiGet, apiPost, apiUpload } from "../lib/api";
import {
  assistantActionItems,
  assistantDraft,
  assistantSummary,
  hasNoRetrievedChunks,
  pipelineStepsOrdered,
  uniqueToolsFromPayload,
  type ChatApiResponse,
  type ClientApprovalResolution
} from "../lib/chatFormatters";
import { appendRun, applyClientApprovalResolution, patchRunPayload, type RunStatus } from "../lib/runHistory";

const LS_THREAD_KEY = "dia.activeChatThreadId";

type ServerChatThreadRow = {
  thread_id: string;
  title: string;
  updated_at: string;
  message_count: number;
};

type ServerThreadMessagesResponse = {
  thread_id: string;
  title: string;
  messages: Array<{
    id: string;
    role: "user" | "assistant";
    content: string;
    created_at: string;
    assistant_payload?: ChatApiResponse | null;
  }>;
};

type DocumentRow = {
  document_id: string;
  filename: string;
  status: string;
  parser_used: string | null;
  metadata: Record<string, unknown>;
  error_message: string | null;
  updated_at: string;
};

function documentExtractionHint(doc: DocumentRow): string | null {
  if (doc.error_message?.trim()) {
    return doc.error_message.length > 120 ? `${doc.error_message.slice(0, 117)}…` : doc.error_message;
  }
  const ext = doc.metadata?.extraction;
  if (!ext || typeof ext !== "object") return null;
  const e = ext as Record<string, unknown>;
  if (typeof e.pdf_pages_total !== "number") {
    if (e.non_pdf_empty_text_hook_invoked === true) {
      return String(e.non_pdf_empty_text_hook_note ?? "Legacy empty-text hook ran (non-PDF).");
    }
    return null;
  }
  const total = e.pdf_pages_total as number;
  const ocrOff = e.pdf_ocr_enabled === false;
  const ocrd = typeof e.pdf_pages_ocrd === "number" ? e.pdf_pages_ocrd : 0;
  const native = typeof e.pdf_pages_native_strong === "number" ? e.pdf_pages_native_strong : 0;
  const tess = e.pdf_tesseract_invoked === true;
  const errs = Array.isArray(e.pdf_ocr_errors) ? e.pdf_ocr_errors.length : 0;
  if (ocrOff) return `PDF ${total}p · OCR disabled`;
  if (tess && ocrd > 0) {
    return `PDF ${total}p · OCR ${ocrd}p · native-strong ${native}p${errs ? " · OCR warnings" : ""}`;
  }
  return `PDF ${total}p · native text (${native} strong pages)${errs ? " · OCR warnings" : ""}`;
}

type ChatMessage =
  | { role: "user"; text: string }
  | { role: "assistant"; text: string; payload: ChatApiResponse };

type InlineApprovalPhase = "pending" | "approved" | "rejected" | "dispatched" | "saved_pending";

function phaseFromResolution(r: ClientApprovalResolution | null | undefined): InlineApprovalPhase {
  if (!r) return "pending";
  if (r.status === "dispatched") return "dispatched";
  if (r.status === "left_pending") return "saved_pending";
  if (r.status === "approved") return "approved";
  if (r.status === "rejected") return "rejected";
  return "pending";
}

function ApprovalInlineCard({
  approvalId,
  payloadHash,
  runId,
  initialResolution,
  onResolved
}: {
  approvalId: string;
  payloadHash?: string | null;
  runId: string;
  initialResolution?: ClientApprovalResolution | null;
  onResolved?: (payload: ChatApiResponse) => void;
}) {
  const [phase, setPhase] = useState<InlineApprovalPhase>(() => phaseFromResolution(initialResolution));
  const [err, setErr] = useState<string | null>(null);
  const [reason, setReason] = useState("validated");
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    setPhase(phaseFromResolution(initialResolution));
  }, [initialResolution]);

  const syncLocalRun = (resolution: ClientApprovalResolution) => {
    const rec = patchRunPayload(
      runId,
      (p) => applyClientApprovalResolution(p, resolution),
      approvalId
    );
    if (rec) onResolved?.(rec.payload);
  };

  /** Approve then governed dispatch in one action. */
  const onApproveAndSend = async () => {
    setBusy(true);
    setErr(null);
    try {
      await apiPost(`/approvals/${approvalId}/approve`, { reason });
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e));
      setBusy(false);
      return;
    }
    try {
      const key = typeof crypto !== "undefined" && crypto.randomUUID ? crypto.randomUUID() : String(Date.now());
      await apiPost(`/approvals/${approvalId}/dispatch`, { idempotency_key: `dispatch-${key}` });
      const resolution: ClientApprovalResolution = { status: "dispatched", resolved_at: new Date().toISOString() };
      syncLocalRun(resolution);
      setPhase("dispatched");
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e));
      setPhase("approved");
    } finally {
      setBusy(false);
    }
  };

  const onReject = async () => {
    setBusy(true);
    setErr(null);
    try {
      await apiPost(`/approvals/${approvalId}/reject`, { reason: reason || "rejected" });
      const resolution: ClientApprovalResolution = { status: "rejected", resolved_at: new Date().toISOString() };
      syncLocalRun(resolution);
      setPhase("rejected");
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };

  const onDispatchRetry = async () => {
    setBusy(true);
    setErr(null);
    try {
      const key = typeof crypto !== "undefined" && crypto.randomUUID ? crypto.randomUUID() : String(Date.now());
      await apiPost(`/approvals/${approvalId}/dispatch`, { idempotency_key: `dispatch-${key}` });
      const resolution: ClientApprovalResolution = { status: "dispatched", resolved_at: new Date().toISOString() };
      syncLocalRun(resolution);
      setPhase("dispatched");
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };

  /** Deferred review: server stays PENDING; same completion path as approve/reject for run history / Observability. */
  const onLeavePending = () => {
    setErr(null);
    const resolution: ClientApprovalResolution = {
      status: "left_pending",
      resolved_at: new Date().toISOString()
    };
    syncLocalRun(resolution);
    setPhase("saved_pending");
  };

  const title =
    phase === "dispatched"
      ? "נשלח (Dispatch)"
      : phase === "saved_pending"
        ? "נשמר לטיפול מאוחר (PENDING)"
        : phase === "approved"
          ? "אושר — נסה שליחה שוב אם נכשלה"
          : phase === "rejected"
            ? "נדחה"
            : "ממתין לאישור (PENDING)";
  const borderTone =
    phase === "rejected"
      ? "border-slate-600 bg-slate-950/40"
      : phase === "saved_pending"
        ? "border-sky-700/50 bg-sky-950/30"
        : "border-amber-700/50 bg-amber-950/25";
  const titleTone =
    phase === "dispatched" || phase === "approved"
      ? "text-emerald-200"
      : phase === "rejected"
        ? "text-slate-400"
        : phase === "saved_pending"
          ? "text-sky-100"
          : "text-amber-100";

  return (
    <div className={`mt-3 rounded-lg border p-3 text-sm ${borderTone}`}>
      <div className={`font-medium ${titleTone}`}>{title}</div>
      <div className="mt-1 text-xs text-slate-400">
        {phase === "saved_pending" ? (
          <>מזהה בקשה: <span className="font-mono text-slate-300">{approvalId.slice(0, 8)}…</span></>
        ) : (
          <>
            סטטוס שרת: PENDING עד אישור — <span className="font-mono text-slate-300">{approvalId.slice(0, 8)}…</span>
          </>
        )}
        {payloadHash ? (
          <>
            {" · hash "}
            <span className="font-mono text-slate-300">{payloadHash.slice(0, 12)}…</span>
          </>
        ) : null}
      </div>
      {phase === "saved_pending" ? (
        <div className="mt-3 space-y-2 rounded-md border border-sky-800/60 bg-sky-950/40 p-3 text-xs text-sky-100/95">
          <p className="font-medium text-sky-50">הבקשה נשמרה כ-PENDING לטיפול מאוחר.</p>
          <p className="text-sky-200/90">
            Saved for later review — the approval row stays <strong>PENDING</strong> on the server. Use{" "}
            <strong>Action Review</strong> to Approve &amp; send or Reject when ready.
          </p>
          <Link
            href="/approvals?view=pending"
            className="inline-flex rounded-md bg-sky-800 px-3 py-1.5 text-xs font-medium text-white hover:bg-sky-700"
          >
            Open Action Review (Pending)
          </Link>
        </div>
      ) : null}
      {phase === "pending" ? (
        <>
          <label className="mt-2 block text-xs text-slate-400">
            סיבה לאישור / דחייה (audit)
            <input
              value={reason}
              onChange={(e) => setReason(e.target.value)}
              className="mt-1 w-full rounded border border-slate-700 bg-slate-950 px-2 py-1 text-slate-200"
            />
          </label>
          <div className="mt-3 flex flex-wrap gap-2">
            <button
              type="button"
              disabled={busy}
              className="rounded-md bg-emerald-700 px-3 py-1.5 text-xs font-medium text-white hover:bg-emerald-600 disabled:opacity-50"
              onClick={() => void onApproveAndSend()}
            >
              אשר ושלח
            </button>
            <button
              type="button"
              disabled={busy}
              className="rounded-md bg-slate-700 px-3 py-1.5 text-xs text-slate-200 hover:bg-slate-600 disabled:opacity-50"
              onClick={() => void onReject()}
            >
              דחה
            </button>
            <button
              type="button"
              disabled={busy}
              className="rounded-md border border-slate-600 px-3 py-1.5 text-xs text-slate-300 hover:bg-slate-900 disabled:opacity-50"
              onClick={onLeavePending}
            >
              השאר ממתין
            </button>
          </div>
        </>
      ) : null}
      {phase === "approved" ? (
        <div className="mt-3 space-y-2">
          <p className="text-emerald-300/90">אושר (APPROVED). אם השליחה נכשלה, נסה שוב.</p>
          <button
            type="button"
            disabled={busy}
            className="rounded-md bg-blue-700 px-3 py-1.5 text-xs font-medium text-white hover:bg-blue-600 disabled:opacity-50"
            onClick={() => void onDispatchRetry()}
          >
            Dispatch (שליחה)
          </button>
        </div>
      ) : null}
      {phase === "rejected" ? <p className="mt-2 text-slate-400">הבקשה נדחתה (REJECTED).</p> : null}
      {phase === "dispatched" ? <p className="mt-2 text-emerald-300/90">נרשמה שליחה (בדוק audit / לוגים).</p> : null}
      {err ? <p className="mt-2 whitespace-pre-wrap break-all text-xs text-red-300">{err}</p> : null}
    </div>
  );
}

function AssistantBubble({
  payload,
  onApprovalResolved
}: {
  payload: ChatApiResponse;
  onApprovalResolved?: (payload: ChatApiResponse) => void;
}) {
  const answerText = assistantSummary(payload);
  const items = assistantActionItems(payload);
  const draft = assistantDraft(payload);
  const toolsUnique = uniqueToolsFromPayload(payload);
  const pipeline = pipelineStepsOrdered(payload);
  const noChunks = hasNoRetrievedChunks(payload);
  const isDraft = payload.selected_operation === "draft_external_action";

  return (
    <div className="space-y-3 text-[15px] leading-relaxed text-slate-100">
      {noChunks ? (
        <div className="rounded-lg border border-amber-700/50 bg-amber-950/30 px-3 py-2 text-sm text-amber-100/95">
          לא נשלפו צ&apos;אנקים מהמסמכים (או שאין מסמך ממוקד). בלי הקשר מהמסמך אי אפשר לסכם או לבנות טיוטה אמינה ל-Slack —
          העלה קובץ, המתן ל-indexing, ובחר מסמך בהיקף אם צריך.
        </div>
      ) : null}

      {answerText ? <div className="whitespace-pre-wrap">{answerText}</div> : null}
      {items.length > 0 ? (
        <ul className="list-disc space-y-1.5 pl-5">
          {items.map((it, i) => (
            <li key={i}>{it}</li>
          ))}
        </ul>
      ) : null}
      {draft ? (
        <div className="space-y-2 whitespace-pre-wrap">
          {draft.title ? <div className="font-medium text-slate-100">{draft.title}</div> : null}
          <div>{draft.body}</div>
          {draft.target ? <div className="text-sm text-slate-400">Target: {draft.target}</div> : null}
        </div>
      ) : null}
      {!answerText && items.length === 0 && !draft ? <p className="text-slate-500">No response text.</p> : null}

      {!noChunks ? <RetrievalEvidence payload={payload} /> : null}

      {isDraft && payload.approval_id ? (
        <ApprovalInlineCard
          approvalId={payload.approval_id}
          payloadHash={payload.payload_hash}
          runId={payload.observability?.run_id ?? ""}
          initialResolution={payload.client_approval_resolution}
          onResolved={onApprovalResolved}
        />
      ) : null}
      {isDraft && !payload.approval_id ? (
        <div className="rounded-lg border border-slate-700 bg-slate-900/60 px-3 py-2 text-xs leading-relaxed text-slate-400">
          <strong className="text-slate-300">External draft:</strong> הטיוטה לא נשלחת אוטומטית ולא נשמרה בקשת אישור
          (למשל כשל DB). אפשר ליצור אישור דרך API ‎<span className="font-mono text-slate-300">POST /approvals</span> —
          ואז Dispatch כש-approved. נדרש <span className="font-mono">EXTERNAL_DISPATCH_ENABLED</span> וטוקנים ב-.env.
        </div>
      ) : null}

      <details className="rounded-lg border border-slate-800 bg-slate-950/50 text-xs text-slate-400">
        <summary className="cursor-pointer select-none px-3 py-2 text-slate-300">
          נתיב מלא של הסוכן ({pipeline.length} שלבים, כולל שלבים ללא שם כלי)
        </summary>
        <ol className="list-decimal space-y-2 border-t border-slate-800 px-3 py-3 pl-8 text-slate-400">
          {pipeline.map((row, i) => (
            <li key={i} className="marker:text-slate-600">
              <span className="font-medium text-slate-200">{row.step}</span>
              <span className="text-slate-500"> · כלי: </span>
              <code className="rounded bg-slate-900 px-1 text-[11px] text-emerald-400/90">{row.toolLabel}</code>
              {row.detailShort ? <div className="mt-1 text-[11px] leading-snug text-slate-500">{row.detailShort}</div> : null}
            </li>
          ))}
        </ol>
        {payload.intent_reasoning ? (
          <div className="border-t border-slate-800 px-3 py-2 text-[11px] text-slate-500">
            נימוק intent: {payload.intent_reasoning}
          </div>
        ) : null}
      </details>

      {toolsUnique.length > 0 ? (
        <p className="text-xs text-slate-500">
          כלים שונים בשימוש (ללא כפילויות): {toolsUnique.join(", ")} — סה״כ {toolsUnique.length} שמות ייחודיים; בפועל יש{" "}
          {pipeline.filter((p) => p.toolLabel !== "—").length} שלבים עם שם כלי בנוסף לשלבי מעטפת.
        </p>
      ) : null}
    </div>
  );
}

function LatestResponseStrip(props: { raw: unknown }) {
  const parsed = (props.raw ?? {}) as ChatApiResponse;
  const r = parsed.result ?? {};
  const summary =
    (r.answer as string | undefined) ??
    (r.summary as string | undefined) ??
    (r.comparison as string | undefined) ??
    "";
  const items = (r.action_items as string[] | undefined) ?? [];
  const hasRetrieval =
    Array.isArray(parsed.retrieval?.top_chunks) && (parsed.retrieval?.top_chunks?.length ?? 0) > 0;

  if (!props.raw && !summary && items.length === 0 && !hasRetrieval) return null;

  return (
    <div className="mt-2 space-y-2 text-[15px] leading-relaxed text-slate-200">
      {summary ? <p className="whitespace-pre-wrap">{summary}</p> : null}
      {items.length > 0 ? (
        <ul className="list-disc space-y-1 pl-5">
          {items.slice(0, 8).map((item, i) => (
            <li key={i}>{item}</li>
          ))}
        </ul>
      ) : null}
      {hasRetrieval ? <RetrievalEvidence payload={parsed} /> : null}
    </div>
  );
}

export default function WorkspacePage() {
  const [file, setFile] = useState(null as File | null);
  const [docs, setDocs] = useState([] as DocumentRow[]);
  const [query, setQuery] = useState("What does this document say?");
  const [selectedDocIds, setSelectedDocIds] = useState([] as string[]);
  const [raw, setRaw] = useState(null as unknown);
  const [latestError, setLatestError] = useState(null as string | null);
  const [chatInput, setChatInput] = useState("");
  const [chatMessages, setChatMessages] = useState([] as ChatMessage[]);
  const [chatBusy, setChatBusy] = useState(false);
  const [lastTurnWasChat, setLastTurnWasChat] = useState(true);
  const [activeThreadId, setActiveThreadId] = useState<string | null>(null);
  const [threads, setThreads] = useState([] as ServerChatThreadRow[]);
  const [threadsLoading, setThreadsLoading] = useState(false);

  const selectedLabel = useMemo(() => selectedDocIds.join(", "), [selectedDocIds]);

  const saveThreadToStorage = useCallback((id: string | null) => {
    if (typeof window === "undefined") return;
    if (id) localStorage.setItem(LS_THREAD_KEY, id);
    else localStorage.removeItem(LS_THREAD_KEY);
  }, []);

  const refreshThreadList = useCallback(async () => {
    setThreadsLoading(true);
    try {
      const list = (await apiGet("/chat/threads")) as ServerChatThreadRow[];
      setThreads(list);
    } catch {
      setThreads([]);
    } finally {
      setThreadsLoading(false);
    }
  }, []);

  const hydrateThreadFromServer = useCallback(async (threadId: string) => {
    const res = (await apiGet(`/chat/threads/${threadId}/messages`)) as ServerThreadMessagesResponse;
    setActiveThreadId(res.thread_id);
    const mapped: ChatMessage[] = res.messages.map((m) => {
      if (m.role === "user") return { role: "user", text: m.content };
      const payload = (m.assistant_payload ?? {
        message: "",
        selected_operation: "ask",
        steps: [],
        result: { answer: m.content },
        retrieval: { query: "", evidence: { citations: [] }, top_chunks: [] }
      }) as ChatApiResponse;
      return { role: "assistant", text: m.content, payload };
    });
    setChatMessages(mapped);
  }, []);

  useEffect(() => {
    void (async () => {
      await refreshThreadList();
      if (typeof window === "undefined") return;
      const raw = localStorage.getItem(LS_THREAD_KEY);
      if (!raw) return;
      try {
        await hydrateThreadFromServer(raw);
      } catch {
        localStorage.removeItem(LS_THREAD_KEY);
      }
    })();
  }, [refreshThreadList, hydrateThreadFromServer]);

  const mergeApprovalPayload = useCallback((next: ChatApiResponse) => {
    setChatMessages((prev) =>
      prev.map((m) =>
        m.role === "assistant" && m.payload.approval_id === next.approval_id ? { ...m, payload: next } : m
      )
    );
    setRaw((prev: unknown) => {
      const p = prev as ChatApiResponse | null;
      if (p && next.approval_id && p.approval_id === next.approval_id) return next;
      return prev;
    });
  }, []);

  const withError = async <T,>(fn: () => Promise<T>, captureRaw: boolean = false) => {
    try {
      setLatestError(null);
      const result = await fn();
      if (captureRaw) {
        setRaw(result);
      }
      return result;
    } catch (error) {
      const message = error instanceof Error ? error.message : String(error);
      setLatestError(message);
      return null;
    }
  };

  const refreshDocuments = async () => {
    const result = await withError(() => apiGet("/documents"), false);
    if (result) setDocs(result as DocumentRow[]);
  };

  useEffect(() => {
    void refreshDocuments();
    // eslint-disable-next-line react-hooks/exhaustive-deps -- initial load only
  }, []);

  const runQuery = async (mode: string) => {
    setLastTurnWasChat(false);
    await withError(
      () =>
        apiPost("/query", {
          operation: mode,
          query,
          document_ids: selectedDocIds
        }),
      true
    );
  };

  const startNewThread = async () => {
    setChatBusy(true);
    setLatestError(null);
    try {
      const row = (await apiPost("/chat/threads", {})) as { thread_id: string; title: string; created_at: string };
      setActiveThreadId(row.thread_id);
      saveThreadToStorage(row.thread_id);
      setChatMessages([]);
      await refreshThreadList();
    } catch (error) {
      const message = error instanceof Error ? error.message : String(error);
      setLatestError(message);
    } finally {
      setChatBusy(false);
    }
  };

  const switchThread = async (threadId: string) => {
    if (!threadId || chatBusy) return;
    setChatBusy(true);
    setLatestError(null);
    try {
      await hydrateThreadFromServer(threadId);
      saveThreadToStorage(threadId);
    } catch (error) {
      const message = error instanceof Error ? error.message : String(error);
      setLatestError(message);
    } finally {
      setChatBusy(false);
    }
  };

  const sendChat = async () => {
    const text = chatInput.trim();
    if (!text || chatBusy) return;
    setChatBusy(true);
    setChatMessages((prev) => [...prev, { role: "user", text }]);
    setChatInput("");
    try {
      setLatestError(null);
      const t0 = typeof performance !== "undefined" ? performance.now() : Date.now();
      const body: Record<string, unknown> = {
        message: text,
        document_ids: selectedDocIds
      };
      if (activeThreadId) body.thread_id = activeThreadId;
      const out = (await apiPost("/chat", body)) as ChatApiResponse;
      if (out.thread_id) {
        setActiveThreadId(out.thread_id);
        saveThreadToStorage(out.thread_id);
        void refreshThreadList();
      }
      const clientLatency = Math.round(
        (typeof performance !== "undefined" ? performance.now() : Date.now()) - t0
      );
      const obs = out.observability;
      const obsStatus = obs?.status;
      const runStatus: RunStatus =
        obsStatus === "blocked_budget"
          ? "blocked_budget"
          : obsStatus === "pending_approval" || out.pending_approval
            ? "pending_approval"
            : "success";
      appendRun({
        run_id: obs?.run_id ?? crypto.randomUUID(),
        latency_ms: Math.round(obs?.latency_ms ?? clientLatency),
        task_type: out.selected_operation,
        status: runStatus,
        payload: out
      });
      setLastTurnWasChat(true);
      setRaw(out);
      setChatMessages((prev) => [...prev, { role: "assistant", text, payload: out }]);
    } catch (error) {
      const message = error instanceof Error ? error.message : String(error);
      setLatestError(message);
    } finally {
      setChatBusy(false);
    }
  };

  return (
    <main className="mx-auto max-w-7xl px-4 pb-10 pt-0">
      <div className="mb-6 border-b border-slate-800/80 pb-4">
        <h1 className="text-2xl font-bold tracking-tight text-slate-100">Workspace</h1>
        <p className="mt-1 max-w-3xl text-sm leading-relaxed text-slate-400">
          Upload files, choose which documents to scope (optional), then chat. The agent picks tools (ask, summarize,
          compare, action items, external draft). Selected scope:{" "}
          <span className="font-mono text-slate-300">{selectedLabel || "all (query-driven)"}</span>
        </p>
      </div>

      {latestError ? (
        <div className="mb-4 rounded-lg border border-red-500/60 bg-red-950/40 p-3 text-sm text-red-200">{latestError}</div>
      ) : null}

      <div className="grid gap-6 xl:grid-cols-[minmax(300px,380px)_1fr] xl:items-start">
        <aside className="space-y-4">
          <Section title="Upload & scope">
            <div className="space-y-3">
              <input
                type="file"
                onChange={(event) => setFile(event.target.files?.[0] ?? null)}
                className="w-full rounded-lg border border-slate-700 bg-slate-950 p-2 text-sm file:mr-3 file:rounded file:border-0 file:bg-slate-700 file:px-3 file:py-1.5 file:text-sm file:text-slate-200"
              />
              <div className="flex flex-wrap gap-2">
                <button
                  type="button"
                  className="rounded-lg bg-blue-600 px-3 py-2 text-sm font-medium text-white hover:bg-blue-500"
                  onClick={() =>
                    withError(async () => {
                      if (!file) throw new Error("Select a file first");
                      setLastTurnWasChat(false);
                      const out = await apiUpload("/documents", file);
                      await refreshDocuments();
                      return out;
                    }, true)
                  }
                >
                  Upload
                </button>
                <button
                  type="button"
                  className="rounded-lg bg-slate-700 px-3 py-2 text-sm text-slate-200 hover:bg-slate-600"
                  onClick={refreshDocuments}
                >
                  Refresh list
                </button>
              </div>
              <div className="max-h-56 overflow-y-auto rounded-lg border border-slate-800 bg-slate-950/50 p-2 text-xs">
                {docs.length === 0 ? (
                  <p className="text-slate-500">No documents yet.</p>
                ) : (
                  docs.map((doc) => {
                    const hint = documentExtractionHint(doc);
                    return (
                      <div
                        key={doc.document_id}
                        className="border-b border-slate-800/50 py-2 last:border-0"
                      >
                        <label className="flex cursor-pointer items-center gap-2">
                          <input
                            type="checkbox"
                            checked={selectedDocIds.includes(doc.document_id)}
                            onChange={(event) =>
                              setSelectedDocIds((prev) =>
                                event.target.checked
                                  ? [...prev, doc.document_id]
                                  : prev.filter((id) => id !== doc.document_id)
                              )
                            }
                          />
                          <span className="shrink-0 font-mono text-[10px] text-slate-500">
                            {doc.document_id.slice(0, 8)}…
                          </span>
                          <span className="min-w-0 flex-1 truncate text-slate-200">{doc.filename}</span>
                          <span className="shrink-0 rounded bg-slate-800 px-1.5 py-0.5 text-[10px] font-medium uppercase text-slate-500">
                            {doc.status}
                          </span>
                        </label>
                        {hint ? (
                          <p className="mt-1 pl-6 text-[10px] leading-snug text-slate-600" title={hint}>
                            {hint}
                          </p>
                        ) : null}
                      </div>
                    );
                  })
                )}
              </div>
            </div>
          </Section>

          <details className="rounded-lg border border-slate-800 bg-slate-900/50 p-4">
            <summary className="cursor-pointer text-sm font-semibold text-slate-200">Modes (manual /query)</summary>
            <div className="mt-3 space-y-2">
              <textarea
                value={query}
                onChange={(event) => setQuery(event.target.value)}
                className="h-20 w-full rounded-lg border border-slate-700 bg-slate-950 p-2 text-sm"
                placeholder="Query text for manual tool…"
              />
              <div className="flex flex-wrap gap-2">
                <button type="button" className="rounded-md bg-indigo-600 px-2.5 py-1.5 text-xs" onClick={() => runQuery("ask")}>
                  Ask
                </button>
                <button
                  type="button"
                  className="rounded-md bg-indigo-600 px-2.5 py-1.5 text-xs"
                  onClick={() => runQuery("summarize")}
                >
                  Summarize
                </button>
                <button type="button" className="rounded-md bg-indigo-600 px-2.5 py-1.5 text-xs" onClick={() => runQuery("compare")}>
                  Compare
                </button>
                <button
                  type="button"
                  className="rounded-md bg-indigo-600 px-2.5 py-1.5 text-xs"
                  onClick={() => runQuery("action_items")}
                >
                  Action items
                </button>
                <button
                  type="button"
                  className="rounded-md bg-indigo-600 px-2.5 py-1.5 text-xs"
                  onClick={() => runQuery("draft_external_action")}
                >
                  Draft external
                </button>
              </div>
              <p className="text-[11px] text-slate-500">Results appear in the main column below.</p>
            </div>
          </details>
        </aside>

        <div className="flex min-h-[min(78vh,820px)] flex-col gap-4">
          <div className="flex min-h-0 flex-1 flex-col rounded-xl border border-slate-800/60 bg-slate-950/40 p-4 shadow-sm">
            <div className="mb-3 flex flex-col gap-2 sm:flex-row sm:items-center sm:justify-between">
              <h2 className="text-sm font-medium text-slate-300">Chat with the agent</h2>
              <span className="text-[11px] text-slate-500">Enter to send · Shift+Enter newline</span>
            </div>

            <div className="mb-3 flex flex-wrap items-center gap-2 text-xs">
              <label className="flex items-center gap-2 text-slate-400">
                <span className="shrink-0">Thread</span>
                <select
                  className="max-w-[min(100%,18rem)] rounded border border-slate-700 bg-slate-950 px-2 py-1.5 text-slate-200"
                  value={activeThreadId ?? ""}
                  disabled={chatBusy || threadsLoading}
                  onChange={(e) => {
                    const v = e.target.value;
                    if (v) void switchThread(v);
                    else {
                      setActiveThreadId(null);
                      saveThreadToStorage(null);
                      setChatMessages([]);
                    }
                  }}
                >
                  <option value="">{threadsLoading ? "Loading threads…" : "New message → auto thread"}</option>
                  {threads.map((t) => (
                    <option key={t.thread_id} value={t.thread_id}>
                      {t.title.slice(0, 48)}
                      {t.title.length > 48 ? "…" : ""} · {t.message_count} msgs
                    </option>
                  ))}
                </select>
              </label>
              <button
                type="button"
                className="rounded border border-slate-600 bg-slate-800 px-2 py-1.5 text-slate-200 hover:bg-slate-700 disabled:opacity-50"
                disabled={chatBusy}
                onClick={() => void startNewThread()}
              >
                New conversation
              </button>
              {activeThreadId ? (
                <span className="font-mono text-[10px] text-slate-500" title={activeThreadId}>
                  {activeThreadId.slice(0, 8)}…
                </span>
              ) : null}
            </div>

            <div className="min-h-0 flex-1 space-y-4 overflow-y-auto px-1 py-2">
              {chatMessages.length === 0 ? (
                <p className="text-sm text-slate-500">
                  שאלה אחת לכל הודעה: המערכת בוחרת מצב אחד. בקשות כמו &quot;סכם ושלח ל-Slack&quot; במשפט אחד מנותבות לטיוטה
                  חיצונית עם עצירה לאישור; אחרי התגובה יופיע כרטיס אישור והריצה תישמר בהיסטוריה כ־pending approval.
                </p>
              ) : null}

              {chatMessages.map((m, idx) =>
                m.role === "user" ? (
                  <div
                    key={`u-${idx}`}
                    className="ml-2 max-w-[min(100%,52rem)] rounded-2xl bg-slate-800/70 px-4 py-3 text-[15px] leading-relaxed text-slate-100"
                  >
                    {m.text}
                  </div>
                ) : (
                  <div key={`a-${idx}`} className="mr-2 max-w-[min(100%,52rem)]">
                    <AssistantBubble payload={m.payload} onApprovalResolved={mergeApprovalPayload} />
                  </div>
                )
              )}

              {!lastTurnWasChat ? <LatestResponseStrip raw={raw} /> : null}
            </div>

            <textarea
              value={chatInput}
              onChange={(e) => setChatInput(e.target.value)}
              placeholder="Message the agent…"
              className="mt-3 min-h-[72px] w-full resize-y rounded-lg border border-slate-700 bg-slate-950 p-3 text-sm text-slate-100 placeholder:text-slate-600 focus:border-slate-500 focus:outline-none focus:ring-1 focus:ring-slate-500"
              disabled={chatBusy}
              onKeyDown={(e) => {
                if (e.key === "Enter" && !e.shiftKey) {
                  e.preventDefault();
                  void sendChat();
                }
              }}
            />

            <button
              type="button"
              className="mt-2 rounded-lg bg-emerald-600 px-4 py-2.5 text-sm font-semibold text-white hover:bg-emerald-500 disabled:opacity-50"
              disabled={chatBusy || !chatInput.trim()}
              onClick={() => void sendChat()}
            >
              {chatBusy ? "Running…" : "Send"}
            </button>
          </div>
        </div>
      </div>
    </main>
  );
}
