/** Persist offline baseline benchmark metadata and last full-run rows (browser-only). */

const BASELINE_META_KEY = "docintel-eval-baseline-meta";
const BENCHMARK_ROWS_KEY = "docintel-eval-benchmark-full-run-rows";
/** Full JSON of last "Latest" benchmark view (server or client) so the table restores after navigation when /runs/latest is empty. */
const BENCHMARK_LATEST_VIEW_SNAPSHOT_KEY = "docintel-eval-benchmark-latest-view-snapshot";

export type BaselineRunMeta = {
  suite_verdict_pass: boolean;
  rows_passed: number;
  rows_total: number;
  executed_at: string;
  judge_model: string;
  /** Optional: persisted run id from backend (UUID string). */
  run_id?: string | null;
  retrieval_mode?: string;
  generation_model?: string;
};

function parseJson<T>(raw: string | null, fallback: T): T {
  if (!raw) return fallback;
  try {
    return JSON.parse(raw) as T;
  } catch {
    return fallback;
  }
}

export function loadBaselineMeta(): BaselineRunMeta | null {
  if (typeof window === "undefined") return null;
  return parseJson<BaselineRunMeta | null>(localStorage.getItem(BASELINE_META_KEY), null);
}

export function saveBaselineMeta(meta: BaselineRunMeta): void {
  if (typeof window === "undefined") return;
  try {
    localStorage.setItem(BASELINE_META_KEY, JSON.stringify(meta));
  } catch {
    /* ignore */
  }
}

/** Last ``POST /evaluation/benchmark/full-run`` row payloads (for merging with catalog on load). */
export function loadBenchmarkRows(): unknown[] | null {
  if (typeof window === "undefined") return null;
  const raw = localStorage.getItem(BENCHMARK_ROWS_KEY);
  if (!raw) return null;
  const data = parseJson<unknown>(raw, null);
  if (!Array.isArray(data)) return null;
  return data;
}

export function saveBenchmarkRows(rows: unknown[]): void {
  if (typeof window === "undefined") return;
  try {
    localStorage.setItem(BENCHMARK_ROWS_KEY, JSON.stringify(rows));
  } catch {
    /* quota */
  }
}

/** Persist the full benchmark run payload shown while selector is "Latest" (for restore when API has no stored row). */
export function saveLatestBenchmarkViewSnapshot(data: object): void {
  if (typeof window === "undefined") return;
  try {
    localStorage.setItem(BENCHMARK_LATEST_VIEW_SNAPSHOT_KEY, JSON.stringify(data));
  } catch {
    /* quota */
  }
}

export function loadLatestBenchmarkViewSnapshot(): unknown | null {
  if (typeof window === "undefined") return null;
  return parseJson<unknown | null>(localStorage.getItem(BENCHMARK_LATEST_VIEW_SNAPSHOT_KEY), null);
}
