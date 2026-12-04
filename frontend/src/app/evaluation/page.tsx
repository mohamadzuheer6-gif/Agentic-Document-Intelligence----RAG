"use client";

import { Suspense, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { usePathname, useRouter, useSearchParams } from "next/navigation";

import { fetchApprovalStatusMap, withServerApprovalStatus } from "../../lib/approvalStatusSync";
import { apiGet, apiGetOrNull, apiPatch, apiPost } from "../../lib/api";
import { buildAgentToolSequence, type ChatApiResponse, type ServerApprovalStatus } from "../../lib/chatFormatters";
import {
  type BaselineRunMeta,
  loadBaselineMeta,
  loadBenchmarkRows,
  loadLatestBenchmarkViewSnapshot,
  saveBaselineMeta,
  saveBenchmarkRows,
  saveLatestBenchmarkViewSnapshot
} from "../../lib/evalJudgeCache";
import { citationRowsForEvidenceTable, extractAnswerText } from "../../lib/evaluationRunUtils";
import {
  draftTargetFromResult,
  executionPathLabels,
  externalSendHitlClass,
  externalSendHitlLabel,
  externalSendHitlStatus,
  type RuntimeRunStatusUi,
  runtimeRunStatus,
  runtimeStatusClass
} from "../../lib/observabilityUi";
import { clearRuns, loadRuns, type StoredRunRecord } from "../../lib/runHistory";

function truncatePreview(text: string | undefined | null, max: number): string {
  const t = (text ?? "").trim();
  if (!t) return "—";
  return t.length <= max ? t : `${t.slice(0, max - 1)}…`;
}

/** Human label for benchmark retrieval mode (supports legacy stored values). */
function formatBenchmarkRetrievalLabel(mode: string): string {
  const m = mode.trim().toLowerCase();
  if (m === "isolated" || m === "synthetic") return "Generation Only (Isolated)";
  if (m === "e2e" || m === "live") return "End-to-End (E2E) RAG";
  return mode;
}

/** API-normalized online eval status (pending | judged | skipped). */
function formatOnlineEvalStatus(status: string): string {
  const s = (status || "").trim().toLowerCase();
  if (s === "pending") return "Pending";
  if (s === "judged") return "Judged";
  if (s === "skipped") return "Skipped";
  return status || "—";
}

function BoolBadge({ value }: { value: boolean | null | undefined }) {
  if (value === null || value === undefined) {
    return (
      <span className="inline-flex rounded px-2 py-0.5 text-[11px] font-medium ring-1 ring-slate-700 bg-slate-800/80 text-slate-500">
        —
      </span>
    );
  }
  return value ? (
    <span className="inline-flex rounded px-2 py-0.5 text-[11px] font-medium ring-1 ring-emerald-800 bg-emerald-950/60 text-emerald-300">
      yes
    </span>
  ) : (
    <span className="inline-flex rounded px-2 py-0.5 text-[11px] font-medium ring-1 ring-rose-800/80 bg-rose-950/40 text-rose-300">
      no
    </span>
  );
}

function JudgeVerdictBadge({ verdict, used }: { verdict: string; used: boolean }) {
  if (!used) {
    const v = (verdict || "").toLowerCase();
    if (v === "not_run_yet") {
      return (
        <span className="inline-flex rounded px-2 py-0.5 text-[11px] font-medium ring-1 ring-slate-700 bg-slate-800/80 text-slate-500">
          not run yet
        </span>
      );
    }
    return (
      <span className="inline-flex rounded px-2 py-0.5 text-[11px] font-medium ring-1 ring-slate-700 bg-slate-800/80 text-slate-500">
        skipped
      </span>
    );
  }
  const v = (verdict || "").toLowerCase();
  if (v === "pass") {
    return (
      <span className="inline-flex rounded px-2 py-0.5 text-[11px] font-medium ring-1 ring-emerald-800 bg-emerald-950/60 text-emerald-300">
        pass
      </span>
    );
  }
  if (v === "fail") {
    return (
      <span className="inline-flex rounded px-2 py-0.5 text-[11px] font-medium ring-1 ring-rose-800/80 bg-rose-950/40 text-rose-300">
        fail
      </span>
    );
  }
  return (
    <span className="inline-flex rounded px-2 py-0.5 text-[11px] font-medium ring-1 ring-amber-800/60 bg-amber-950/40 text-amber-200">
      {verdict || "—"}
    </span>
  );
}

type BaselineRow = {
  test_id: string;
  title: string;
  edge_kind?: string | null;
  expected_behavior: string;
  judge_verdict: string;
  grounded: boolean | null;
  answers_question: boolean | null;
  matches_expected: boolean | null;
  short_finding: string;
  faithfulness_1_5: number | null;
  relevance_1_5: number | null;
  judge_used: boolean;
  category?: string;
  question?: string;
  golden_context_preview?: string;
  /** Catalog / golden reference answer (expected). */
  reference_answer?: string;
  /** Model output for this benchmark row. */
  agent_answer?: string;
  /** Classifier vs suite expected operation (detail panel only). */
  classified_operation?: string | null;
  executed_operation?: string | null;
  intent_matches_expected?: boolean | null;
  /** True when this row satisfies the suite headline bar (stricter than verdict alone). */
  suite_row_pass?: boolean | null;
  /** From catalog: whether full judge "Matches Expected" is required for suite pass. */
  expect_strict_suite_match: boolean;
  benchmark_execution_status?: string;
  benchmark_error?: string | null;
  retrieval_source?: string;
};

type BenchmarkCatalogCase = {
  test_id: string;
  title: string;
  category: string;
  expected_behavior: string;
  expected_tools: string[];
  question: string;
  reference_answer: string | null;
  edge_kind: string | null;
  expect_judge_grounded: boolean;
  expect_strict_suite_match: boolean;
};

type BenchmarkCatalogResponse = {
  suite_version: string;
  cases: BenchmarkCatalogCase[];
};

type BenchmarkJudgeBlock = {
  used: boolean;
  verdict: string;
  grounded_in_context: boolean | null;
  answers_question: boolean | null;
  matches_expectation: boolean | null;
  short_finding: string;
  faithfulness_1_5: number | null;
  relevance_1_5: number | null;
};

type BenchmarkFullRunRow = {
  test_id: string;
  title: string;
  category: string;
  expected_behavior: string;
  question: string;
  reference_answer: string | null;
  agent_answer: string;
  retrieval_preview: string;
  retrieval_source?: string;
  execution_status?: string;
  error?: string | null;
  judge: BenchmarkJudgeBlock;
  classified_operation?: string | null;
  executed_operation?: string | null;
  intent_matches_expected?: boolean;
  suite_row_pass?: boolean;
};

type BenchmarkFullRunResponse = {
  run_id?: string | null;
  suite_verdict_pass: boolean;
  rows_passed: number;
  rows_total: number;
  executed_at: string;
  judge_model: string;
  generation_model: string;
  retrieval_mode?: string;
  rows: BenchmarkFullRunRow[];
};

/** Restore full-run JSON from localStorage (written by saveLatestBenchmarkViewSnapshot). */
function parseStoredBenchmarkFullRun(raw: unknown): BenchmarkFullRunResponse | null {
  if (!raw || typeof raw !== "object") return null;
  const o = raw as Record<string, unknown>;
  if (!Array.isArray(o.rows)) return null;
  if (typeof o.executed_at !== "string") return null;
  if (typeof o.judge_model !== "string") return null;
  if (typeof o.generation_model !== "string") return null;
  if (typeof o.rows_passed !== "number" || typeof o.rows_total !== "number") return null;
  if (typeof o.suite_verdict_pass !== "boolean") return null;
  return o as BenchmarkFullRunResponse;
}

type BenchmarkRunSummary = {
  run_id: string;
  suite_version: string;
  retrieval_mode: string;
  started_at: string;
  completed_at: string | null;
  suite_verdict_pass: boolean;
  rows_passed: number;
  rows_total: number;
  judge_model: string;
  generation_model: string;
};

type OnlineEvalSampleItem = {
  id: string;
  run_id: string;
  created_at: string;
  query_text: string;
  answer_text: string;
  operation: string;
  source_route: string;
  citations_count: number;
  latency_ms: number;
  cost_usd: number;
  review_status: string;
  review_note: string | null;
  judge_used: boolean;
  judge_verdict?: string | null;
  judge_short_finding?: string | null;
};

function mergeCatalogWithFullRun(c: BenchmarkCatalogCase, fr: BenchmarkFullRunRow | undefined): BaselineRow {
  const catalogRef = c.reference_answer ?? "";
  if (!fr) {
    return {
      test_id: c.test_id,
      title: c.title,
      edge_kind: c.edge_kind,
      expected_behavior: c.expected_behavior,
      judge_verdict: "not_run_yet",
      grounded: null,
      answers_question: null,
      matches_expected: null,
      short_finding: "",
      faithfulness_1_5: null,
      relevance_1_5: null,
      judge_used: false,
      category: c.category,
      question: c.question,
      golden_context_preview: "",
      reference_answer: catalogRef,
      agent_answer: "",
      classified_operation: null,
      executed_operation: null,
      intent_matches_expected: null,
      suite_row_pass: null,
      expect_strict_suite_match: c.expect_strict_suite_match ?? true,
      benchmark_execution_status: undefined,
      benchmark_error: null,
      retrieval_source: undefined
    };
  }
  const j = fr.judge ?? {
    used: false,
    verdict: "skipped",
    grounded_in_context: null,
    answers_question: null,
    matches_expectation: null,
    short_finding: "",
    faithfulness_1_5: null,
    relevance_1_5: null
  };
  return {
    test_id: c.test_id,
    title: c.title,
    edge_kind: c.edge_kind ?? null,
    expected_behavior: c.expected_behavior,
    judge_verdict: j.verdict,
    grounded: j.grounded_in_context,
    answers_question: j.answers_question,
    matches_expected: j.matches_expectation,
    short_finding: j.short_finding,
    faithfulness_1_5: j.faithfulness_1_5,
    relevance_1_5: j.relevance_1_5,
    judge_used: j.used,
    category: c.category,
    question: c.question,
    golden_context_preview: fr.retrieval_preview ?? "",
    reference_answer: catalogRef,
    agent_answer: fr.agent_answer ?? "",
    classified_operation: fr.classified_operation ?? null,
    executed_operation: fr.executed_operation ?? null,
    intent_matches_expected:
      typeof fr.intent_matches_expected === "boolean" ? fr.intent_matches_expected : null,
    suite_row_pass: typeof fr.suite_row_pass === "boolean" ? fr.suite_row_pass : null,
    expect_strict_suite_match: c.expect_strict_suite_match ?? true,
    benchmark_execution_status: fr.execution_status,
    benchmark_error: fr.error ?? null,
    retrieval_source: fr.retrieval_source
  };
}

function offlineBenchRowBorderClass(row: BaselineRow): string {
  if (!row.judge_used) return "border-l-4 border-l-slate-700";
  if (row.matches_expected === true) return "border-l-4 border-l-emerald-600/90";
  if (row.matches_expected === false) return "border-l-4 border-l-rose-600/90";
  return "border-l-4 border-l-slate-600";
}

/** UUID from API may be string or serialized object; normalize for display and selects. */
function normalizeApiRunId(runId: unknown): string | undefined {
  if (runId == null || runId === "") return undefined;
  return String(runId);
}

function fullRunToBaselineMeta(full: BenchmarkFullRunResponse): BaselineRunMeta {
  return {
    suite_verdict_pass: full.suite_verdict_pass,
    rows_passed: full.rows_passed,
    rows_total: full.rows_total,
    executed_at: full.executed_at,
    judge_model: full.judge_model,
    run_id: normalizeApiRunId(full.run_id),
    retrieval_mode: full.retrieval_mode,
    generation_model: full.generation_model
  };
}

/** When the server has no run row yet or a request failed, rebuild summary + table from snapshot / saved rows (do not clear the table). */
function baselineTableStateFromLocalCache(catalog: BenchmarkCatalogResponse): {
  meta: BaselineRunMeta | null;
  rows: BaselineRow[];
} {
  const snap = parseStoredBenchmarkFullRun(loadLatestBenchmarkViewSnapshot());
  if (snap && snap.rows.length > 0) {
    const byId = new Map(snap.rows.map((r) => [r.test_id, r]));
    return {
      meta: fullRunToBaselineMeta(snap),
      rows: catalog.cases.map((c) => mergeCatalogWithFullRun(c, byId.get(c.test_id)))
    };
  }
  const raw = loadBenchmarkRows();
  const meta = loadBaselineMeta();
  if (raw?.length && meta) {
    const byId = new Map(
      raw
        .filter((item): item is Record<string, unknown> => typeof item === "object" && item !== null && "test_id" in item)
        .map((item) => [String(item.test_id), item as unknown as BenchmarkFullRunRow])
    );
    return {
      meta,
      rows: catalog.cases.map((c) => mergeCatalogWithFullRun(c, byId.get(c.test_id)))
    };
  }
  return {
    meta: null,
    rows: catalog.cases.map((c) => mergeCatalogWithFullRun(c, undefined))
  };
}

function formatBenchmarkRunOptionLabel(r: BenchmarkRunSummary): string {
  const verdict = r.suite_verdict_pass ? "PASS" : "FAIL";
  const mode = formatBenchmarkRetrievalLabel(r.retrieval_mode);
  const id = String(r.run_id);
  const idShort = id.length > 8 ? `${id.slice(0, 8)}…` : id;
  return `${r.started_at.slice(0, 19)} · ${verdict} · ${mode} · ${r.rows_passed}/${r.rows_total} · ${idShort}`;
}

type TabId = "runs" | "benchmark";

function ObservabilityEvaluationContent() {
  const router = useRouter();
  const pathname = usePathname();
  const searchParams = useSearchParams();
  const tab: TabId = searchParams.get("tab") === "benchmark" ? "benchmark" : "runs";

  const setTab = useCallback(
    (next: TabId) => {
      const qs = new URLSearchParams(searchParams.toString());
      qs.set("tab", next);
      router.replace(`${pathname}?${qs.toString()}`);
    },
    [pathname, router, searchParams]
  );

  const [runs, setRuns] = useState([] as StoredRunRecord[]);
  const [approvalStatusById, setApprovalStatusById] = useState({} as Record<string, ServerApprovalStatus>);
  const [selectedId, setSelectedId] = useState(null as string | null);
  const [baselineLoading, setBaselineLoading] = useState(false);
  const [baselineError, setBaselineError] = useState(null as string | null);
  const [benchmarkTableLoading, setBenchmarkTableLoading] = useState(false);
  const [benchmarkTableError, setBenchmarkTableError] = useState(null as string | null);
  const [baselineRows, setBaselineRows] = useState(null as BaselineRow[] | null);
  const [baselineMeta, setBaselineMeta] = useState(null as BaselineRunMeta | null);
  const [selectedBaselineId, setSelectedBaselineId] = useState(null as string | null);
  const [benchmarkRunHistory, setBenchmarkRunHistory] = useState([] as BenchmarkRunSummary[]);
  const [benchmarkRunSelect, setBenchmarkRunSelect] = useState("latest");
  /** Mirrors select for async refresh (avoids stale closure); updated every render. */
  const benchmarkRunSelectRef = useRef("latest");
  benchmarkRunSelectRef.current = benchmarkRunSelect;
  /** Bumps when a newer benchmark load starts or Run Benchmark invalidates in-flight GETs. */
  const benchmarkTableLoadSeq = useRef(0);
  /**
   * Last successful POST /benchmark/full-run body. Used when "Latest" has no persisted row yet
   * (e.g. persist failed or DB empty) so the main table still shows the run you just executed.
   */
  const lastBenchClientFullRunRef = useRef<BenchmarkFullRunResponse | null>(null);
  const [retrievalModeForRun, setRetrievalModeForRun] = useState<"isolated" | "e2e">("isolated");
  const [onlineSamples, setOnlineSamples] = useState([] as OnlineEvalSampleItem[]);
  const [onlineLoading, setOnlineLoading] = useState(false);
  const [onlineError, setOnlineError] = useState(null as string | null);
  const [onlineBusyId, setOnlineBusyId] = useState(null as string | null);

  const refreshRuns = useCallback(() => {
    setRuns(loadRuns());
  }, []);

  const syncApprovalStatuses = useCallback(async (runList: StoredRunRecord[]) => {
    const ids = runList
      .map((r) => r.payload.approval_id)
      .filter((x): x is string => typeof x === "string" && x.trim().length > 0);
    if (ids.length === 0) {
      setApprovalStatusById({});
      return;
    }
    try {
      const m = await fetchApprovalStatusMap(ids);
      setApprovalStatusById(m);
    } catch {
      setApprovalStatusById({});
    }
  }, []);

  useEffect(() => {
    refreshRuns();
  }, [refreshRuns]);

  useEffect(() => {
    void syncApprovalStatuses(runs);
  }, [runs, syncApprovalStatuses]);

  useEffect(() => {
    const onFocus = () => {
      refreshRuns();
    };
    const onRunsUpdated = () => refreshRuns();
    const onApprovalsChanged = () => {
      void syncApprovalStatuses(loadRuns());
    };
    const onVis = () => {
      if (typeof document !== "undefined" && document.visibilityState === "visible") {
        void syncApprovalStatuses(loadRuns());
      }
    };
    window.addEventListener("focus", onFocus);
    window.addEventListener("docintel-runs-updated", onRunsUpdated);
    window.addEventListener("docintel-approvals-changed", onApprovalsChanged);
    document.addEventListener("visibilitychange", onVis);
    return () => {
      window.removeEventListener("focus", onFocus);
      window.removeEventListener("docintel-runs-updated", onRunsUpdated);
      window.removeEventListener("docintel-approvals-changed", onApprovalsChanged);
      document.removeEventListener("visibilitychange", onVis);
    };
  }, [refreshRuns, syncApprovalStatuses]);

  useEffect(() => {
    if (typeof window === "undefined") return;
    if (window.location.hash === "#baseline") {
      setTab("benchmark");
    }
  }, [setTab]);

  /**
   * Load catalog + run list + one full run. Uses `benchmarkRunSelectRef` unless `selectOverride`
   * is set (e.g. immediately after Run Benchmark while React state may not have flushed).
   * Discards stale async results via `benchmarkTableLoadSeq` so out-of-order responses cannot
   * overwrite a newer selection or a post-run refresh.
   */
  const refreshBenchmarkTable = useCallback(async (selectOverride?: string) => {
    const seq = ++benchmarkTableLoadSeq.current;
    setBenchmarkTableLoading(true);
    setBenchmarkTableError(null);
    const raw = selectOverride !== undefined ? selectOverride : benchmarkRunSelectRef.current;
    const requested = (typeof raw === "string" ? raw : "latest").trim();
    const wantLatest = requested === "" || requested === "latest";
    let catalog: BenchmarkCatalogResponse | null = null;

    try {
      catalog = await apiGet<BenchmarkCatalogResponse>("/evaluation/benchmark/catalog");
      if (seq !== benchmarkTableLoadSeq.current) return;

      const { runs: history } = await apiGet<{ runs: BenchmarkRunSummary[] }>("/evaluation/benchmark/runs?limit=40");
      if (seq !== benchmarkTableLoadSeq.current) return;
      setBenchmarkRunHistory(history);

      let full: BenchmarkFullRunResponse | null = null;
      if (wantLatest) {
        full = await apiGetOrNull<BenchmarkFullRunResponse>("/evaluation/benchmark/runs/latest");
      } else {
        const runId = requested;
        full = await apiGetOrNull<BenchmarkFullRunResponse>(
          `/evaluation/benchmark/runs/${encodeURIComponent(runId)}`
        );
        if (!full) {
          if (seq !== benchmarkTableLoadSeq.current) return;
          setBenchmarkRunSelect("latest");
          full = await apiGetOrNull<BenchmarkFullRunResponse>("/evaluation/benchmark/runs/latest");
        }
      }

      if (seq !== benchmarkTableLoadSeq.current) return;

      if (wantLatest && full) {
        lastBenchClientFullRunRef.current = null;
      }

      const fromMemory = wantLatest ? lastBenchClientFullRunRef.current : null;
      const fromDisk =
        wantLatest && !full ? parseStoredBenchmarkFullRun(loadLatestBenchmarkViewSnapshot()) : null;

      let effectiveFull: BenchmarkFullRunResponse | null =
        full ?? (wantLatest ? (fromMemory ?? fromDisk) : null);

      if (wantLatest && !full && effectiveFull && !fromMemory) {
        lastBenchClientFullRunRef.current = effectiveFull;
      }

      if (effectiveFull) {
        const meta = fullRunToBaselineMeta(effectiveFull);
        setBaselineMeta(meta);
        saveBaselineMeta(meta);
        saveBenchmarkRows(effectiveFull.rows);
        if (wantLatest) {
          saveLatestBenchmarkViewSnapshot(effectiveFull);
        }
        const byId = new Map(effectiveFull.rows.map((r) => [r.test_id, r]));
        setBaselineRows(catalog.cases.map((c) => mergeCatalogWithFullRun(c, byId.get(c.test_id))));
      } else {
        const { meta, rows } = baselineTableStateFromLocalCache(catalog);
        setBaselineMeta(meta);
        setBaselineRows(rows);
      }
    } catch (e) {
      if (seq !== benchmarkTableLoadSeq.current) return;
      setBenchmarkTableError(e instanceof Error ? e.message : String(e));
      try {
        const c = catalog ?? (await apiGet<BenchmarkCatalogResponse>("/evaluation/benchmark/catalog"));
        const { meta, rows } = baselineTableStateFromLocalCache(c);
        setBaselineMeta(meta);
        setBaselineRows(rows);
      } catch {
        /* keep previous table/meta if catalog cannot be loaded */
      }
    } finally {
      if (seq === benchmarkTableLoadSeq.current) {
        setBenchmarkTableLoading(false);
      }
    }
  }, []);

  const refreshOnlineSamples = useCallback(async () => {
    setOnlineLoading(true);
    setOnlineError(null);
    try {
      const { samples } = await apiGet<{ samples: OnlineEvalSampleItem[] }>("/evaluation/online-samples?limit=40");
      setOnlineSamples(samples);
    } catch (e) {
      setOnlineError(e instanceof Error ? e.message : String(e));
    } finally {
      setOnlineLoading(false);
    }
  }, []);

  useEffect(() => {
    if (tab !== "benchmark") return;
    void refreshOnlineSamples();
  }, [tab, refreshOnlineSamples]);

  useEffect(() => {
    if (tab !== "benchmark") return;
    void refreshBenchmarkTable();
  }, [tab, benchmarkRunSelect, refreshBenchmarkTable]);

  const selected = useMemo(() => runs.find((r) => r.run_id === selectedId) ?? null, [runs, selectedId]);
  const selectedBaseline = useMemo(
    () => baselineRows?.find((r) => r.test_id === selectedBaselineId) ?? null,
    [baselineRows, selectedBaselineId]
  );

  const runBenchmark = async () => {
    benchmarkTableLoadSeq.current += 1;
    setBenchmarkTableLoading(false);
    setBaselineLoading(true);
    setBaselineError(null);
    try {
      const out = await apiPost<BenchmarkFullRunResponse>("/evaluation/benchmark/full-run", {
        retrieval_mode: retrievalModeForRun
      });
      lastBenchClientFullRunRef.current = out;
      saveLatestBenchmarkViewSnapshot(out);
      const meta = fullRunToBaselineMeta(out);
      saveBaselineMeta(meta);
      saveBenchmarkRows(out.rows);
      setBaselineMeta(meta);
      const catalog = await apiGet<BenchmarkCatalogResponse>("/evaluation/benchmark/catalog");
      const byId = new Map(out.rows.map((r) => [r.test_id, r]));
      setBaselineRows(catalog.cases.map((c) => mergeCatalogWithFullRun(c, byId.get(c.test_id))));
      setBenchmarkRunSelect("latest");
      benchmarkRunSelectRef.current = "latest";
      void refreshBenchmarkTable("latest");
    } catch (e) {
      setBaselineError(e instanceof Error ? e.message : String(e));
    } finally {
      setBaselineLoading(false);
    }
  };

  const onBenchmarkRunSelectChange = (value: string) => {
    setBenchmarkRunSelect(value);
  };

  const skipOnlineSample = async (sampleId: string) => {
    setOnlineBusyId(sampleId);
    try {
      const updated = await apiPatch<OnlineEvalSampleItem>(`/evaluation/online-samples/${sampleId}/review`, {
        review_status: "skipped"
      });
      setOnlineSamples((prev) => prev.map((s) => (s.id === sampleId ? updated : s)));
    } catch (e) {
      setOnlineError(e instanceof Error ? e.message : String(e));
    } finally {
      setOnlineBusyId(null);
    }
  };

  const runOnlineJudge = async (sampleId: string) => {
    setOnlineBusyId(sampleId);
    try {
      const updated = await apiPost<OnlineEvalSampleItem>(`/evaluation/online-samples/${sampleId}/judge`, {});
      setOnlineSamples((prev) => prev.map((s) => (s.id === sampleId ? updated : s)));
    } catch (e) {
      setOnlineError(e instanceof Error ? e.message : String(e));
    } finally {
      setOnlineBusyId(null);
    }
  };

  return (
    <main className="mx-auto max-w-6xl px-4 pb-16 pt-0">
      <header className="mb-6 border-b border-slate-800 pb-4">
        <h1 className="text-2xl font-bold text-slate-100">Observability &amp; Evaluation</h1>
      </header>

      <div className="mb-6 flex gap-1 rounded-lg border border-slate-800 bg-slate-900/50 p-1">
        <button
          type="button"
          onClick={() => setTab("runs")}
          className={`flex-1 rounded-md px-4 py-2 text-sm font-medium ${
            tab === "runs" ? "bg-slate-800 text-white" : "text-slate-400 hover:text-slate-200"
          }`}
        >
          Runs (Observability)
        </button>
        <button
          type="button"
          onClick={() => setTab("benchmark")}
          className={`flex-1 rounded-md px-4 py-2 text-sm font-medium ${
            tab === "benchmark" ? "bg-slate-800 text-white" : "text-slate-400 hover:text-slate-200"
          }`}
        >
          Evaluation
        </button>
      </div>

      {tab === "runs" ? (
        <RunsTab
          runs={runs}
          approvalStatusById={approvalStatusById}
          selectedId={selectedId}
          setSelectedId={setSelectedId}
          selected={selected}
          refreshRuns={refreshRuns}
        />
      ) : (
        <BenchmarkTab
          baselineRows={baselineRows}
          baselineMeta={baselineMeta}
          baselineLoading={baselineLoading}
          baselineError={baselineError}
          benchmarkTableLoading={benchmarkTableLoading}
          benchmarkTableError={benchmarkTableError}
          runBenchmark={runBenchmark}
          selectedBaselineId={selectedBaselineId}
          setSelectedBaselineId={setSelectedBaselineId}
          selectedBaseline={selectedBaseline}
          benchmarkRunHistory={benchmarkRunHistory}
          benchmarkRunSelect={benchmarkRunSelect}
          onBenchmarkRunSelectChange={onBenchmarkRunSelectChange}
          retrievalModeForRun={retrievalModeForRun}
          onRetrievalModeChange={setRetrievalModeForRun}
          onRefreshBenchmark={() => void refreshBenchmarkTable()}
          onlineSamples={onlineSamples}
          onlineLoading={onlineLoading}
          onlineError={onlineError}
          onRefreshOnline={() => void refreshOnlineSamples()}
          onSkipOnlineSample={skipOnlineSample}
          onOnlineJudge={runOnlineJudge}
          onlineBusyId={onlineBusyId}
        />
      )}
    </main>
  );
}

export default function ObservabilityEvaluationPage() {
  return (
    <Suspense
      fallback={
        <main className="mx-auto max-w-6xl px-4 py-10 text-sm text-slate-500">Loading observability…</main>
      }
    >
      <ObservabilityEvaluationContent />
    </Suspense>
  );
}

function RunsTab(props: {
  runs: StoredRunRecord[];
  approvalStatusById: Record<string, ServerApprovalStatus>;
  selectedId: string | null;
  setSelectedId: (id: string | null) => void;
  selected: StoredRunRecord | null;
  refreshRuns: () => void;
}) {
  const { runs, approvalStatusById, selectedId, setSelectedId, selected, refreshRuns } = props;

  return (
    <>
      <section className="mb-10">
        <div className="mb-2">
          <h2 className="text-sm font-semibold uppercase tracking-wide text-slate-400">Observability / Runs</h2>
        </div>
        <div className="mb-3 flex flex-wrap items-center justify-end gap-2">
          <button
            type="button"
            className="rounded bg-slate-800 px-2 py-1 text-xs text-slate-300"
            onClick={refreshRuns}
          >
            Refresh
          </button>
          <button
            type="button"
            className="rounded border border-slate-700 px-2 py-1 text-xs text-slate-500"
            onClick={() => {
              clearRuns();
              refreshRuns();
              setSelectedId(null);
            }}
          >
            Clear local runs
          </button>
        </div>
        <div className="overflow-x-auto rounded border border-slate-800">
          <table className="w-full min-w-[960px] text-sm">
            <thead className="bg-slate-950 text-left text-slate-500">
              <tr>
                <th className="px-2 py-2">Run ID</th>
                <th className="px-2 py-2">Run Status</th>
                <th className="px-2 py-2">External action approval</th>
                <th className="px-2 py-2">Model</th>
                <th className="px-2 py-2 text-right">Latency</th>
                <th className="px-2 py-2 text-right">Tokens(In/Out)</th>
                <th className="px-2 py-2 text-right">Cost</th>
                <th className="px-2 py-2">Trace</th>
              </tr>
            </thead>
            <tbody>
              {runs.length === 0 ? (
                <tr>
                  <td className="px-3 py-4 text-slate-500" colSpan={8}>
                    No runs. Use Workspace to record turns here.
                  </td>
                </tr>
              ) : (
                runs.map((r) => {
                  const displayPayload = withServerApprovalStatus(r.payload, approvalStatusById);
                  const obs = displayPayload.observability;
                  const runRt = runtimeRunStatus(displayPayload, r.status);
                  const hitl = externalSendHitlStatus(displayPayload);
                  const tok = obs?.usage
                    ? `${obs.usage.prompt_tokens} / ${obs.usage.completion_tokens}`
                    : "—";
                  return (
                    <tr
                      key={r.run_id}
                      className={`cursor-pointer border-t border-slate-800 ${
                        selectedId === r.run_id ? "bg-slate-800/40" : "hover:bg-slate-900/60"
                      }`}
                      onClick={() => setSelectedId(r.run_id)}
                    >
                      <td className="px-2 py-2 font-mono text-[11px] text-slate-400">
                        {(obs?.run_id ?? r.run_id).slice(0, 14)}…
                      </td>
                      <td className={`px-2 py-2 font-medium ${runtimeStatusClass(runRt)}`}>
                        {runStatusDetailDisplay(runRt)}
                      </td>
                      <td className={`px-2 py-2 font-medium ${externalSendHitlClass(hitl)}`}>
                        {hitl === "not_applicable" ? "N/A" : externalSendHitlLabel(hitl)}
                      </td>
                      <td className="px-2 py-2 font-mono text-xs text-slate-500">{obs?.model ?? "—"}</td>
                      <td className="px-2 py-2 text-right text-slate-400">
                        {obs?.latency_ms != null ? `${Math.round(obs.latency_ms)} ms` : `${r.latency_ms} ms`}
                      </td>
                      <td className="px-2 py-2 text-right font-mono text-xs text-slate-400">{tok}</td>
                      <td className="px-2 py-2 text-right font-mono text-xs text-slate-400">
                        {obs?.cost_usd != null ? `$${obs.cost_usd.toFixed(6)}` : "—"}
                      </td>
                      <td className="px-2 py-2">
                        {obs?.trace_url ? (
                          <a
                            className="text-indigo-400 underline"
                            href={obs.trace_url}
                            target="_blank"
                            rel="noreferrer"
                            onClick={(e) => e.stopPropagation()}
                          >
                            LangSmith
                          </a>
                        ) : (
                          <span className="font-mono text-[10px] text-slate-600" title={obs?.trace_id ?? ""}>
                            {obs?.trace_id ? `${obs.trace_id.slice(0, 10)}…` : "—"}
                          </span>
                        )}
                      </td>
                    </tr>
                  );
                })
              )}
            </tbody>
          </table>
        </div>
      </section>

      {selected ? (
        <>
          <section className="mb-8 rounded-lg border border-slate-800 bg-slate-900/40 p-4">
            <h2 className="mb-4 text-sm font-semibold uppercase tracking-wide text-slate-500">Run detail</h2>
            <RunDetailSections
              payload={withServerApprovalStatus(selected.payload, approvalStatusById)}
              record={selected}
            />
          </section>

          <section className="mb-8 rounded-lg border border-slate-800 bg-slate-900/40 p-4">
            <h2 className="mb-4 text-sm font-semibold uppercase tracking-wide text-slate-500">Evidence summary</h2>
            <EvidenceSection payload={selected.payload} />
          </section>

          <section className="mb-8 rounded-lg border border-slate-800 bg-slate-900/40 p-4">
            <h2 className="mb-4 text-sm font-semibold uppercase tracking-wide text-slate-500">
              Action / approval state
            </h2>
            <ActionApprovalSection
              payload={withServerApprovalStatus(selected.payload, approvalStatusById)}
            />
          </section>
        </>
      ) : (
        <p className="text-sm text-slate-500">Select a run to see more details.</p>
      )}
    </>
  );
}

/** Table + Run detail: product-readable label; ``runtimeRunStatus`` / ``runtimeStatusClass`` stay on raw values. */
function runStatusDetailDisplay(rt: RuntimeRunStatusUi): string {
  if (rt === "success") return "completed";
  return rt;
}

function RunDetailSections({ payload, record }: { payload: ChatApiResponse; record: StoredRunRecord }) {
  const obs = payload.observability;
  const runRt = runtimeRunStatus(payload, record.status);
  const hitl = externalSendHitlStatus(payload);
  const docs = payload.document_ids?.length ? payload.document_ids.join(", ") : "—";
  const path = executionPathLabels(payload);
  const answer = extractAnswerText(payload);
  const toolSeq = buildAgentToolSequence(payload);

  return (
    <div className="space-y-8 text-sm">
      <div>
        <h3 className="mb-2 text-xs font-semibold uppercase tracking-wide text-slate-600">A. Run metadata</h3>
        <dl className="grid gap-3 sm:grid-cols-2">
          <div>
            <dt className="text-xs text-slate-500">Run ID</dt>
            <dd className="break-all font-mono text-slate-300">{obs?.run_id ?? record.run_id}</dd>
          </div>
          <div className="sm:col-span-2">
            <dt
              className="text-xs text-slate-500"
              title="Ordered LangGraph internal tools after the initial retrieval step (vector search or injected benchmark context); steps from agent_steps_log when available."
            >
              Tool sequence
            </dt>
            <dd className="text-slate-200">
              {toolSeq.length === 0 ? (
                <span className="font-mono text-slate-500">—</span>
              ) : (
                <span className="font-mono text-xs leading-relaxed tracking-tight text-slate-300 break-words">
                  {toolSeq.join(" → ")}
                </span>
              )}
            </dd>
          </div>
          <div>
            <dt className="text-xs text-slate-500">Run status</dt>
            <dd className={runtimeStatusClass(runRt)}>{runStatusDetailDisplay(runRt)}</dd>
          </div>
          <div>
            <dt className="text-xs text-slate-500">External action approval</dt>
            <dd className={externalSendHitlClass(hitl)}>{externalSendHitlLabel(hitl)}</dd>
          </div>
          <div>
            <dt className="text-xs text-slate-500">Model</dt>
            <dd className="font-mono text-slate-300">{obs?.model ?? "—"}</dd>
          </div>
          <div>
            <dt className="text-xs text-slate-500">Latency</dt>
            <dd className="text-slate-200">{obs?.latency_ms != null ? `${Math.round(obs.latency_ms)} ms` : "—"}</dd>
          </div>
          <div>
            <dt className="text-xs text-slate-500">Input tokens</dt>
            <dd className="font-mono text-slate-300">{obs?.usage != null ? obs.usage.prompt_tokens : "—"}</dd>
          </div>
          <div>
            <dt className="text-xs text-slate-500">Output tokens</dt>
            <dd className="font-mono text-slate-300">{obs?.usage != null ? obs.usage.completion_tokens : "—"}</dd>
          </div>
          <div>
            <dt className="text-xs text-slate-500">Total tokens</dt>
            <dd className="font-mono text-slate-300">{obs?.usage != null ? obs.usage.total_tokens : "—"}</dd>
          </div>
          <div>
            <dt className="text-xs text-slate-500">Cost</dt>
            <dd className="font-mono text-slate-300">{obs?.cost_usd != null ? `$${obs.cost_usd.toFixed(6)}` : "—"}</dd>
          </div>
          <div>
            <dt className="text-xs text-slate-500">Trace link</dt>
            <dd>
              {obs?.trace_url ? (
                <div className="space-y-1">
                  <a className="text-indigo-400 underline" href={obs.trace_url} target="_blank" rel="noreferrer">
                    Open LangSmith
                  </a>
                  {obs.langsmith_project ? (
                    <p className="text-[11px] text-slate-500">
                      Runs appear under project <span className="font-mono text-slate-400">{obs.langsmith_project}</span> →
                      Tracing (link is the hub, not a single run).
                    </p>
                  ) : null}
                </div>
              ) : (
                <span className="text-slate-500">—</span>
              )}
            </dd>
          </div>
          <div>
            <dt className="text-xs text-slate-500">Created at</dt>
            <dd className="font-mono text-xs text-slate-400">{record.savedAt}</dd>
          </div>
        </dl>
      </div>

      <div>
        <h3 className="mb-2 text-xs font-semibold uppercase tracking-wide text-slate-600">B. User request</h3>
        <p className="text-slate-200">{payload.message}</p>
        <p className="mt-2 text-xs text-slate-500">Selected documents</p>
        <p className="break-all font-mono text-xs text-slate-400">{docs}</p>
      </div>

      <div>
        <h3 className="mb-2 text-xs font-semibold uppercase tracking-wide text-slate-600">C. Execution path</h3>
        <ol className="list-decimal space-y-1 pl-5 text-slate-300">
          {path.map((label, i) => (
            <li key={i}>{label}</li>
          ))}
        </ol>
        <p className="mt-2 text-xs text-slate-600">
          The HITL column reflects what was saved here: Approved (including after a completed send), Rejected, or —.
          Server-side dispatch without a saved browser resolution is not shown as Approved.
        </p>
      </div>

      <div>
        <h3 className="mb-2 text-xs font-semibold uppercase tracking-wide text-slate-600">D. Final answer</h3>
        <p className="whitespace-pre-wrap text-slate-200">{answer}</p>
      </div>
    </div>
  );
}

function EvidenceSection({ payload }: { payload: ChatApiResponse }) {
  const chunks = payload.retrieval?.top_chunks;
  const list = Array.isArray(chunks) ? chunks : [];
  const rows = citationRowsForEvidenceTable(payload);

  return (
    <div className="space-y-4 text-sm">
      <div>
        <span className="text-xs text-slate-500">Retrieved chunk count</span>
        <span className="ml-2 font-mono text-slate-200">{list.length}</span>
      </div>
      <div>
        <div className="mb-1 text-xs text-slate-500">Citations</div>
        <div className="overflow-x-auto rounded border border-slate-800">
          <table className="w-full text-xs">
            <thead>
              <tr className="bg-slate-950 text-slate-500">
                <th className="px-2 py-1 text-left">Source</th>
                <th className="px-2 py-1 text-left">Page</th>
                <th className="px-2 py-1 text-left">Chunk ID</th>
                <th className="px-2 py-1 text-right">Retrieval score</th>
                <th className="px-2 py-1 text-right">Rerank score</th>
              </tr>
            </thead>
            <tbody>
              {rows.length === 0 ? (
                <tr>
                  <td colSpan={5} className="px-2 py-2 text-slate-600">
                    None
                  </td>
                </tr>
              ) : (
                rows.map((row, i) => (
                  <tr key={i} className="border-t border-slate-800 text-slate-300">
                    <td className="px-2 py-1">{row.source}</td>
                    <td className="px-2 py-1">{row.page}</td>
                    <td className="px-2 py-1 font-mono text-[10px]">{row.chunk_id}</td>
                    <td className="px-2 py-1 text-right">{row.retrievalScore}</td>
                    <td className="px-2 py-1 text-right">{row.rerankScore}</td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>
      </div>
      <div>
        <div className="mb-1 text-xs text-slate-500">Chunk previews</div>
        <div className="max-h-64 space-y-3 overflow-y-auto rounded border border-slate-800 bg-slate-950/50 p-2">
          {rows.length === 0 ? (
            <p className="text-xs text-rose-400/90">No citations</p>
          ) : (
            rows.map((row, i) => (
              <div key={i} className="border-b border-slate-800/80 pb-2 text-xs last:border-0">
                <div className="font-mono text-[10px] text-slate-500">
                  {row.chunk_id} · {row.source} · p.{row.page}
                </div>
                <div className="mt-1 text-slate-400">{row.preview || "—"}</div>
              </div>
            ))
          )}
        </div>
      </div>
    </div>
  );
}

function ActionApprovalSection({ payload }: { payload: ChatApiResponse }) {
  const obs = payload.observability;
  const isDraft = payload.selected_operation === "draft_external_action";
  const cr = payload.client_approval_resolution;
  const ship = externalSendHitlStatus(payload);

  if (
    !payload.approval_id &&
    !isDraft &&
    !obs?.approval_required &&
    !obs?.blocked_pending_approval &&
    !cr
  ) {
    return <p className="text-sm text-slate-500">No external draft for this run.</p>;
  }

  const target = draftTargetFromResult(payload);

  return (
    <dl className="grid gap-3 text-sm sm:grid-cols-2">
      <div>
        <dt className="text-xs text-slate-500">External action approval — same as table</dt>
        <dd className={externalSendHitlClass(ship)}>{externalSendHitlLabel(ship)}</dd>
      </div>
      <div>
        <dt className="text-xs text-slate-500">Target system (Slack / Monday)</dt>
        <dd className="font-mono text-slate-300">{target}</dd>
      </div>
      {payload.server_approval_status ? (
        <div>
          <dt className="text-xs text-slate-500">Server approval status (source of truth)</dt>
          <dd className="font-mono text-slate-300">{payload.server_approval_status}</dd>
        </div>
      ) : null}
      {cr ? (
        <div className="sm:col-span-2">
          <dt className="text-xs text-slate-500">Last browser HITL action</dt>
          <dd className="font-mono text-xs text-slate-400">
            {cr.status} · {cr.resolved_at}
          </dd>
        </div>
      ) : null}
      <div className="sm:col-span-2 text-xs text-slate-600">
        External action approval follows the approval row in the API when this run has an{" "}
        <span className="font-mono">approval_id</span> (refreshed on tab focus and after Action Review / inline
        actions). Local browser actions are listed separately above.
      </div>
      <div className="sm:col-span-2">
        <dt className="text-xs text-slate-500">Observability errors</dt>
        <dd className="text-slate-400">{obs?.errors?.length ? obs.errors.join("; ") : "—"}</dd>
      </div>
    </dl>
  );
}

function BenchmarkTab(props: {
  baselineRows: BaselineRow[] | null;
  baselineMeta: BaselineRunMeta | null;
  baselineLoading: boolean;
  baselineError: string | null;
  benchmarkTableLoading: boolean;
  benchmarkTableError: string | null;
  runBenchmark: () => Promise<void>;
  selectedBaselineId: string | null;
  setSelectedBaselineId: (id: string | null) => void;
  selectedBaseline: BaselineRow | null;
  benchmarkRunHistory: BenchmarkRunSummary[];
  benchmarkRunSelect: string;
  onBenchmarkRunSelectChange: (value: string) => void;
  retrievalModeForRun: "isolated" | "e2e";
  onRetrievalModeChange: (mode: "isolated" | "e2e") => void;
  onRefreshBenchmark: () => void;
  onlineSamples: OnlineEvalSampleItem[];
  onlineLoading: boolean;
  onlineError: string | null;
  onRefreshOnline: () => void;
  onSkipOnlineSample: (sampleId: string) => Promise<void>;
  onOnlineJudge: (sampleId: string) => Promise<void>;
  onlineBusyId: string | null;
}) {
  const {
    baselineRows,
    baselineMeta,
    baselineLoading,
    baselineError,
    benchmarkTableLoading,
    benchmarkTableError,
    runBenchmark,
    selectedBaselineId,
    setSelectedBaselineId,
    selectedBaseline,
    benchmarkRunHistory,
    benchmarkRunSelect,
    onBenchmarkRunSelectChange,
    retrievalModeForRun,
    onRetrievalModeChange,
    onRefreshBenchmark,
    onlineSamples,
    onlineLoading,
    onlineError,
    onRefreshOnline,
    onSkipOnlineSample,
    onOnlineJudge,
    onlineBusyId
  } = props;

  /** Only ``baselineMeta`` from React state — never read localStorage during render (SSR vs client hydration). */
  const suiteVerdict = baselineMeta
    ? baselineMeta.suite_verdict_pass
      ? "PASS"
      : "FAIL"
    : "—";

  const rowsPassed = baselineMeta
    ? `${baselineMeta.rows_passed} / ${baselineMeta.rows_total}`
    : "—";

  const suiteBlockingTestIds =
    baselineRows
      ?.filter((r) => r.suite_row_pass === false)
      .map((r) => r.test_id) ?? [];

  const lastRun = baselineMeta?.executed_at ?? "—";
  const judgeModel = baselineMeta?.judge_model ?? "—";
  const runIdDisplay = baselineMeta?.run_id?.trim() ? baselineMeta.run_id : "—";
  const retrievalShown = formatBenchmarkRetrievalLabel(baselineMeta?.retrieval_mode ?? "—");
  const generationShown = baselineMeta?.generation_model ?? "—";

  return (
    <div className="space-y-8">
      <div>
        <h2 className="text-base font-semibold text-slate-100">Offline Evaluation / LLM Judge</h2>
        <p className="mt-2 max-w-3xl text-sm leading-relaxed text-slate-500">
          Benchmark runs are stored in Postgres (source of truth). The browser may cache the last view for convenience.
          The <span className="font-mono text-slate-400">/evaluation/ragas</span> API path uses{" "}
          <strong className="font-normal text-slate-300">lexical proxy metrics</strong>, not full Ragas, unless you run a
          dedicated Ragas pipeline elsewhere.
        </p>
      </div>

      <section className="rounded-xl border border-slate-800/90 bg-slate-900/50 p-5 shadow-sm">
        <h3 className="mb-4 text-xs font-semibold uppercase tracking-wide text-slate-500">Benchmark Summary</h3>
        <div className="mb-4 flex flex-col gap-3 sm:flex-row sm:flex-wrap sm:items-end sm:justify-between">
          <label className="flex min-w-[200px] flex-col gap-1 text-xs text-slate-500">
            Stored run
            <select
              className="rounded-md border border-slate-700 bg-slate-950 px-2 py-1.5 font-mono text-xs text-slate-200"
              value={benchmarkRunSelect}
              onChange={(e) => onBenchmarkRunSelectChange(e.target.value)}
            >
              <option value="latest">Latest (server) — newest persisted run</option>
              {benchmarkRunHistory.map((r) => (
                <option key={String(r.run_id)} value={String(r.run_id)}>
                  {formatBenchmarkRunOptionLabel(r)}
                </option>
              ))}
            </select>
          </label>
          <label className="flex min-w-[200px] flex-col gap-1 text-xs text-slate-500">
            Next run retrieval source
            <select
              className="rounded-md border border-slate-700 bg-slate-950 px-2 py-1.5 text-xs text-slate-200"
              value={retrievalModeForRun}
              onChange={(e) => onRetrievalModeChange(e.target.value as "isolated" | "e2e")}
            >
              <option value="isolated">Generation Only (Isolated)</option>
              <option value="e2e">End-to-End (E2E) RAG</option>
            </select>
          </label>
          <div className="flex flex-wrap gap-2">
            <button
              type="button"
              className="rounded-lg border border-slate-600 px-3 py-2 text-xs text-slate-300 hover:bg-slate-800"
              onClick={() => onRefreshBenchmark()}
            >
              Refresh from server
            </button>
            <button
              type="button"
              disabled={baselineLoading}
              onClick={() => void runBenchmark()}
              className="rounded-lg bg-emerald-700 px-5 py-2 text-sm font-semibold text-white hover:bg-emerald-600 disabled:opacity-50"
            >
              {baselineLoading ? "Running…" : "Run Benchmark"}
            </button>
          </div>
        </div>
        <p className="mb-4 max-w-3xl text-xs leading-relaxed text-slate-500">
          Both retrieval modes use the same LangGraph agent loop as <span className="font-mono text-slate-400">/query</span>
          . The difference is only how initial context is produced: isolated injects catalog golden snippets (no in-graph
          vector search); E2E runs real pgvector retrieval and reranking inside that loop.
        </p>
        <div className="grid gap-6 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-6">
          <div>
            <div className="text-xs text-slate-500">Suite Verdict</div>
            <div
              className={`mt-1 inline-flex rounded-md px-3 py-1 text-sm font-semibold tracking-wide ring-1 ${
                suiteVerdict === "PASS"
                  ? "bg-emerald-950/50 text-emerald-300 ring-emerald-800"
                  : suiteVerdict === "FAIL"
                    ? "bg-rose-950/50 text-rose-300 ring-rose-800"
                    : "bg-slate-800 text-slate-500 ring-slate-700"
              }`}
            >
              {suiteVerdict}
            </div>
          </div>
          <div>
            <div className="text-xs text-slate-500">Rows Passed / Total</div>
            <div className="mt-1 font-mono text-lg text-slate-200">{rowsPassed}</div>
          </div>
          <div>
            <div className="text-xs text-slate-500">Last Run Time</div>
            <div className="mt-1 font-mono text-sm text-slate-300">{lastRun}</div>
          </div>
          <div className="min-w-0">
            <div className="text-xs text-slate-500">Run ID</div>
            <div
              className="mt-1 break-all font-mono text-[11px] leading-snug text-slate-300"
              title={baselineMeta?.run_id ? `Persisted benchmark run: ${baselineMeta.run_id}` : ""}
            >
              {runIdDisplay}
            </div>
          </div>
          <div>
            <div className="text-xs text-slate-500">Retrieval source</div>
            <div className="mt-1 text-sm text-slate-300">{retrievalShown}</div>
          </div>
          <div>
            <div className="text-xs text-slate-500">Judge / Gen models</div>
            <div className="mt-1 font-mono text-[11px] leading-snug text-slate-400">
              <span className="text-slate-300">{judgeModel}</span>
              <span className="text-slate-600"> · </span>
              <span>{generationShown}</span>
            </div>
          </div>
        </div>
        {!benchmarkTableLoading && !benchmarkTableError && !baselineMeta ? (
          <p className="mt-4 max-w-3xl text-sm text-slate-400">
            No persisted benchmark run is available yet. The table below shows the suite catalog only (per-case results
            appear after a run exists in Postgres). Use <span className="font-medium text-slate-300">Run Benchmark</span>{" "}
            or wait until the server has stored history, then choose a run above or{" "}
            <span className="font-medium text-slate-300">Latest (server)</span>.
          </p>
        ) : null}
        {baselineMeta && !baselineMeta.suite_verdict_pass && suiteBlockingTestIds.length > 0 ? (
          <p className="mt-4 max-w-3xl text-sm leading-relaxed text-slate-400">
            <span className="font-medium text-slate-300">Why FAIL with {rowsPassed}?</span> Suite verdict is{" "}
            <span className="font-medium text-emerald-200/90">PASS</span> only when{" "}
            <em>every</em> row meets its suite bar. Normal rows need{" "}
            <span className="whitespace-nowrap">Matches Expected</span> yes and verdict pass or partial. T-06
            (empty context) uses policy alignment only. T-07 (noisy context) uses a relaxed bar: pass/partial verdict,
            or fail with <span className="whitespace-nowrap">Answers Question</span> still yes. Blocking row
            {suiteBlockingTestIds.length === 1 ? "" : "s"}:{" "}
            <span className="font-mono text-slate-200">{suiteBlockingTestIds.join(", ")}</span>.
          </p>
        ) : null}
        {baselineError ? <p className="mt-4 text-sm text-rose-400">{baselineError}</p> : null}
      </section>

      <section>
        <h3 className="mb-3 text-xs font-semibold uppercase tracking-wide text-slate-500">Benchmark Results</h3>
        {benchmarkTableError ? (
          <p className="mb-3 rounded-lg border border-rose-800/60 bg-rose-950/30 px-4 py-3 text-sm text-rose-200">{benchmarkTableError}</p>
        ) : null}
        <div className="overflow-x-auto rounded-lg border border-slate-800">
          <table className="w-full min-w-[1100px] text-sm">
            <thead className="bg-slate-950 text-left text-slate-500">
              <tr>
                <th className="px-3 py-2.5 text-xs font-medium">Test ID</th>
                <th className="px-3 py-2.5 text-xs font-medium">Title</th>
                <th className="px-3 py-2.5 text-xs font-medium">Category</th>
                <th className="px-3 py-2.5 text-xs font-medium">Expected Result</th>
                <th className="px-3 py-2.5 text-xs font-medium">Agent Answer Preview</th>
                <th className="px-3 py-2.5 text-xs font-medium">Judge Verdict</th>
                <th className="px-3 py-2.5 text-xs font-medium">Grounded</th>
                <th className="px-3 py-2.5 text-xs font-medium">Answers Question</th>
                <th className="px-3 py-2.5 text-xs font-medium">Matches Expected</th>
                <th className="min-w-[160px] px-3 py-2.5 text-xs font-medium">Finding</th>
              </tr>
            </thead>
            <tbody>
              {benchmarkTableLoading && (!baselineRows || baselineRows.length === 0) ? (
                <tr className="border-t border-slate-800">
                  <td className="px-3 py-6 text-slate-500" colSpan={10}>
                    Loading fixed benchmark suite…
                  </td>
                </tr>
              ) : baselineRows && baselineRows.length > 0 ? (
                baselineRows.map((row) => (
                  <tr
                    key={row.test_id}
                    className={`cursor-pointer border-t border-slate-800/90 align-top transition-colors ${
                      offlineBenchRowBorderClass(row)
                    } ${selectedBaselineId === row.test_id ? "bg-slate-800/40" : "hover:bg-slate-900/50"}`}
                    onClick={() => setSelectedBaselineId(row.test_id)}
                  >
                    <td className="px-3 py-2.5 font-mono text-xs text-slate-300">{row.test_id}</td>
                    <td className="max-w-[140px] px-3 py-2.5 text-slate-200">{row.title}</td>
                    <td className="max-w-[120px] px-3 py-2.5 text-xs text-slate-400">{row.category ?? "—"}</td>
                    <td className="max-w-[200px] px-3 py-2.5 text-xs leading-snug text-slate-400" title={row.expected_behavior}>
                      {truncatePreview(row.expected_behavior, 140)}
                    </td>
                    <td
                      className="max-w-[200px] px-3 py-2.5 text-xs leading-snug text-slate-400"
                      title={row.agent_answer}
                    >
                      {(row.agent_answer ?? "").trim()
                        ? truncatePreview(row.agent_answer ?? "", 120)
                        : "—"}
                    </td>
                    <td className="px-3 py-2.5">
                      <JudgeVerdictBadge verdict={row.judge_verdict} used={row.judge_used} />
                    </td>
                    <td className="px-3 py-2.5">
                      {row.judge_used ? <BoolBadge value={row.grounded} /> : <BoolBadge value={undefined} />}
                    </td>
                    <td className="px-3 py-2.5">
                      {row.judge_used ? <BoolBadge value={row.answers_question} /> : <BoolBadge value={undefined} />}
                    </td>
                    <td className="px-3 py-2.5">
                      {row.judge_used ? <BoolBadge value={row.matches_expected} /> : <BoolBadge value={undefined} />}
                    </td>
                    <td className="max-w-[220px] px-3 py-2.5 text-xs leading-relaxed text-slate-400" title={row.short_finding}>
                      {row.judge_used ? truncatePreview(row.short_finding, 160) : "—"}
                    </td>
                  </tr>
                ))
              ) : (
                <tr className="border-t border-slate-800">
                  <td className="px-3 py-6 text-slate-500" colSpan={10}>
                    No benchmark cases in catalog.
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </section>

      {selectedBaseline ? (
        <section className="rounded-xl border border-slate-800 bg-slate-900/40 p-5">
          <h3 className="mb-6 border-b border-slate-800 pb-2 text-sm font-semibold text-slate-200">Test detail</h3>
          <div className="space-y-8 text-sm">
            <div>
              <h4 className="mb-3 text-xs font-semibold uppercase tracking-wide text-slate-500">A. Test Info</h4>
              <dl className="grid gap-3 sm:grid-cols-2">
                <div>
                  <dt className="text-xs text-slate-500">Test ID</dt>
                  <dd className="font-mono text-slate-200">{selectedBaseline.test_id}</dd>
                </div>
                <div>
                  <dt className="text-xs text-slate-500">Title</dt>
                  <dd className="text-slate-200">{selectedBaseline.title}</dd>
                </div>
                <div>
                  <dt className="text-xs text-slate-500">Category</dt>
                  <dd className="text-slate-300">{selectedBaseline.category ?? "—"}</dd>
                </div>
                <div>
                  <dt className="text-xs text-slate-500">Edge case</dt>
                  <dd className="text-slate-300">{selectedBaseline.edge_kind?.trim() ? selectedBaseline.edge_kind : "—"}</dd>
                </div>
                <div>
                  <dt className="text-xs text-slate-500">Strict suite bar</dt>
                  <dd className="text-slate-300">
                    {selectedBaseline.expect_strict_suite_match
                      ? "Yes (Matches Expected must be yes)"
                      : "Relaxed (on-topic + pass/partial verdict)"}
                  </dd>
                </div>
                <div>
                  <dt className="text-xs text-slate-500">Classified operation</dt>
                  <dd className="font-mono text-xs text-slate-400">{selectedBaseline.classified_operation ?? "—"}</dd>
                </div>
                <div>
                  <dt className="text-xs text-slate-500">Executed operation (suite)</dt>
                  <dd className="font-mono text-xs text-slate-400">{selectedBaseline.executed_operation ?? "—"}</dd>
                </div>
                <div>
                  <dt className="text-xs text-slate-500">Router matched suite op</dt>
                  <dd className="mt-1">
                    {selectedBaseline.intent_matches_expected == null ? (
                      <BoolBadge value={undefined} />
                    ) : (
                      <BoolBadge value={selectedBaseline.intent_matches_expected} />
                    )}
                  </dd>
                </div>
                <div>
                  <dt className="text-xs text-slate-500">Meets suite aggregate bar</dt>
                  <dd className="mt-1">
                    {selectedBaseline.suite_row_pass == null ? (
                      <BoolBadge value={undefined} />
                    ) : (
                      <BoolBadge value={selectedBaseline.suite_row_pass} />
                    )}
                  </dd>
                </div>
                <div>
                  <dt className="text-xs text-slate-500">Retrieval source (run)</dt>
                  <dd className="text-xs text-slate-400">
                    {formatBenchmarkRetrievalLabel(selectedBaseline.retrieval_source ?? "—")}
                  </dd>
                </div>
                <div>
                  <dt className="text-xs text-slate-500">Execution status</dt>
                  <dd className="font-mono text-xs text-slate-400">{selectedBaseline.benchmark_execution_status ?? "—"}</dd>
                </div>
                {selectedBaseline.benchmark_error ? (
                  <div className="sm:col-span-2">
                    <dt className="text-xs text-rose-400/90">Row error</dt>
                    <dd className="text-sm text-rose-200/90">{selectedBaseline.benchmark_error}</dd>
                  </div>
                ) : null}
              </dl>
            </div>

            <div>
              <h4 className="mb-3 text-xs font-semibold uppercase tracking-wide text-slate-500">B. Input</h4>
              <p className="text-xs text-slate-500">Benchmark question</p>
              <p className="mt-2 whitespace-pre-wrap leading-relaxed text-slate-200">{selectedBaseline.question ?? "—"}</p>
            </div>

            <div>
              <h4 className="mb-3 text-xs font-semibold uppercase tracking-wide text-slate-500">C. Expected Behavior</h4>
              <p className="leading-relaxed text-slate-300">{selectedBaseline.expected_behavior}</p>
            </div>

            <div>
              <h4 className="mb-3 text-xs font-semibold uppercase tracking-wide text-slate-500">D. Reference answer (catalog)</h4>
              <p className="text-xs text-slate-500">Golden / expected answer from the fixed suite.</p>
              <p className="mt-2 whitespace-pre-wrap leading-relaxed text-slate-200">
                {selectedBaseline.reference_answer?.trim() ? selectedBaseline.reference_answer : "—"}
              </p>
            </div>

            <div>
              <h4 className="mb-3 text-xs font-semibold uppercase tracking-wide text-slate-500">E. Agent output</h4>
              <p className="text-xs text-slate-500">Model answer produced for this benchmark run.</p>
              <p className="mt-2 whitespace-pre-wrap leading-relaxed text-slate-200">
                {selectedBaseline.agent_answer?.trim() ? selectedBaseline.agent_answer : "—"}
              </p>
            </div>

            <div>
              <h4 className="mb-3 text-xs font-semibold uppercase tracking-wide text-slate-500">F. Context / Evidence Preview</h4>
              <pre className="max-h-56 overflow-auto whitespace-pre-wrap rounded-lg border border-slate-800 bg-slate-950/60 p-3 text-xs leading-relaxed text-slate-400">
                {selectedBaseline.golden_context_preview?.trim() ? selectedBaseline.golden_context_preview : "—"}
              </pre>
            </div>

            <div>
              <h4 className="mb-3 text-xs font-semibold uppercase tracking-wide text-slate-500">G. Judge Result</h4>
              <dl className="grid gap-4 sm:grid-cols-2">
                <div>
                  <dt className="text-xs text-slate-500">Judge Verdict</dt>
                  <dd className="mt-1">
                    <JudgeVerdictBadge verdict={selectedBaseline.judge_verdict} used={selectedBaseline.judge_used} />
                  </dd>
                </div>
                <div>
                  <dt className="text-xs text-slate-500">Grounded</dt>
                  <dd className="mt-1">
                    {selectedBaseline.judge_used ? <BoolBadge value={selectedBaseline.grounded} /> : <BoolBadge value={undefined} />}
                  </dd>
                </div>
                <div>
                  <dt className="text-xs text-slate-500">Answers the Question</dt>
                  <dd className="mt-1">
                    {selectedBaseline.judge_used ? <BoolBadge value={selectedBaseline.answers_question} /> : <BoolBadge value={undefined} />}
                  </dd>
                </div>
                <div>
                  <dt className="text-xs text-slate-500">Matches Expected Behavior</dt>
                  <dd className="mt-1">
                    {selectedBaseline.judge_used ? <BoolBadge value={selectedBaseline.matches_expected} /> : <BoolBadge value={undefined} />}
                  </dd>
                </div>
              </dl>
              <div className="mt-5">
                <div className="text-xs text-slate-500">Short Finding</div>
                <p className="mt-2 leading-relaxed text-slate-300">{selectedBaseline.short_finding?.trim() ? selectedBaseline.short_finding : "—"}</p>
              </div>
              {selectedBaseline.faithfulness_1_5 != null || selectedBaseline.relevance_1_5 != null ? (
                <div className="mt-5 flex flex-wrap gap-6 border-t border-slate-800 pt-4 text-xs text-slate-500">
                  {selectedBaseline.faithfulness_1_5 != null ? (
                    <span>Faithfulness 1–5: {selectedBaseline.faithfulness_1_5}</span>
                  ) : null}
                  {selectedBaseline.relevance_1_5 != null ? (
                    <span>Relevance 1–5: {selectedBaseline.relevance_1_5}</span>
                  ) : null}
                </div>
              ) : null}
            </div>
          </div>
        </section>
      ) : (
        <p className="text-sm text-slate-500">Select a row above to open the full test.</p>
      )}

      <section className="rounded-xl border border-slate-800 bg-slate-900/40 p-5">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          <h3 className="text-xs font-semibold uppercase tracking-wide text-slate-500">
            Online eval samples (LLM judge queue)
          </h3>
          <button
            type="button"
            className="rounded border border-slate-600 px-2 py-1 text-xs text-slate-400 hover:bg-slate-800"
            onClick={() => onRefreshOnline()}
          >
            Refresh
          </button>
        </div>
        <p className="mb-4 max-w-3xl text-xs leading-relaxed text-slate-500">
          Backend queue of sampled <strong className="font-normal text-slate-400">successful</strong>{" "}
          <span className="font-mono text-slate-400">POST /chat</span> and{" "}
          <span className="font-mono text-slate-400">POST /query</span> runs (rate{" "}
          <span className="font-mono text-slate-400">ONLINE_EVAL_SAMPLE_RATE</span>). Each row holds real answers and
          retrieval/evidence from the pipeline. Use <strong className="font-normal text-slate-400">Judge</strong> to run the
          offline LLM judge, or <strong className="font-normal text-slate-400">Skip</strong> to mark a row as intentionally
          skipped — there is no thumbs-up/down or human rating flow here.
        </p>
        {onlineError ? <p className="mb-3 text-sm text-rose-400">{onlineError}</p> : null}
        <div className="overflow-x-auto rounded-lg border border-slate-800">
          <table className="w-full min-w-[1040px] text-xs">
            <thead className="bg-slate-950 text-left text-slate-500">
              <tr>
                <th className="px-2 py-2">Time</th>
                <th className="px-2 py-2">Run</th>
                <th className="px-2 py-2">Src</th>
                <th className="px-2 py-2">Query</th>
                <th className="px-2 py-2">Answer preview</th>
                <th className="px-2 py-2">Op</th>
                <th className="px-2 py-2 text-right">Cites</th>
                <th className="px-2 py-2 text-right">ms</th>
                <th className="px-2 py-2 text-right">$</th>
                <th className="px-2 py-2">Status</th>
                <th className="px-2 py-2">Actions</th>
              </tr>
            </thead>
            <tbody>
              {onlineLoading && onlineSamples.length === 0 ? (
                <tr className="border-t border-slate-800">
                  <td className="px-2 py-4 text-slate-500" colSpan={11}>
                    Loading samples…
                  </td>
                </tr>
              ) : onlineSamples.length === 0 ? (
                <tr className="border-t border-slate-800">
                  <td className="px-2 py-4 text-slate-500" colSpan={11}>
                    No samples yet. Use a successful <span className="font-mono">/chat</span> or{" "}
                    <span className="font-mono">/query</span> call; set{" "}
                    <span className="font-mono">ONLINE_EVAL_SAMPLE_RATE=1</span> in <span className="font-mono">.env</span>{" "}
                    to capture every eligible run. Failed or budget-blocked turns are not stored.
                  </td>
                </tr>
              ) : (
                onlineSamples.map((s) => (
                  <tr key={s.id} className="border-t border-slate-800 align-top text-slate-300">
                    <td className="whitespace-nowrap px-2 py-2 font-mono text-[10px] text-slate-500">
                      {s.created_at.slice(0, 19)}
                    </td>
                    <td className="px-2 py-2 font-mono text-[10px] text-slate-500">{s.run_id.slice(0, 10)}…</td>
                    <td className="whitespace-nowrap px-2 py-2 font-mono text-[10px] uppercase text-slate-500">
                      {s.source_route ?? "—"}
                    </td>
                    <td className="max-w-[200px] px-2 py-2">{truncatePreview(s.query_text, 100)}</td>
                    <td className="max-w-[200px] px-2 py-2">{truncatePreview(s.answer_text, 100)}</td>
                    <td className="whitespace-nowrap px-2 py-2 font-mono text-[10px]">{s.operation}</td>
                    <td className="px-2 py-2 text-right tabular-nums">{s.citations_count}</td>
                    <td className="px-2 py-2 text-right tabular-nums">{Math.round(s.latency_ms)}</td>
                    <td className="px-2 py-2 text-right font-mono text-[10px] tabular-nums text-slate-500">
                      {typeof s.cost_usd === "number" ? s.cost_usd.toFixed(4) : "—"}
                    </td>
                    <td className="max-w-[180px] px-2 py-2">
                      <div className="flex flex-wrap items-center gap-1">
                        <span className="rounded bg-slate-800 px-1.5 py-0.5 text-[10px] text-slate-300">
                          {formatOnlineEvalStatus(s.review_status)}
                        </span>
                        {s.judge_used && s.judge_verdict ? (
                          <span className="rounded bg-indigo-950/80 px-1.5 py-0.5 text-[10px] text-indigo-200">
                            {s.judge_verdict}
                          </span>
                        ) : null}
                      </div>
                      {s.judge_short_finding ? (
                        <div className="mt-1 text-[10px] leading-snug text-slate-500" title={s.judge_short_finding}>
                          {truncatePreview(s.judge_short_finding, 120)}
                        </div>
                      ) : null}
                    </td>
                    <td className="px-2 py-2">
                      <div className="flex flex-wrap gap-1">
                        <button
                          type="button"
                          disabled={onlineBusyId === s.id}
                          className="rounded border border-indigo-800/60 px-2 py-0.5 text-[10px] font-medium text-indigo-300 hover:bg-indigo-950/50 disabled:opacity-40"
                          onClick={() => void onOnlineJudge(s.id)}
                          title="Run offline LLM judge on stored query, answer, and retrieval context (needs OPENAI_API_KEY)"
                        >
                          Judge
                        </button>
                        <button
                          type="button"
                          disabled={onlineBusyId === s.id}
                          className="rounded bg-slate-800 px-2 py-0.5 text-[10px] font-medium text-slate-300 hover:bg-slate-700 disabled:opacity-40"
                          onClick={() => void onSkipOnlineSample(s.id)}
                          title="Mark this sample as skipped (no judge run)"
                        >
                          Skip
                        </button>
                      </div>
                    </td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}
