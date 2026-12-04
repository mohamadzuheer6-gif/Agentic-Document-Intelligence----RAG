import { assistantSummary, type ChatApiResponse } from "./chatFormatters";

export function extractAnswerText(payload: ChatApiResponse): string {
  return assistantSummary(payload).trim() || "(empty answer)";
}

export function formatCitations(payload: ChatApiResponse): Array<{ source: string; page: string; chunk_id: string; score: string }> {
  const cites = payload.retrieval?.evidence?.citations;
  if (!Array.isArray(cites)) return [];
  return cites.map((c) => {
    const row = c as { source?: string; page?: number | null; chunk_id?: string; score?: number };
    return {
      source: String(row.source ?? "—"),
      page: row.page != null ? String(row.page) : "—",
      chunk_id: String(row.chunk_id ?? "—"),
      score: typeof row.score === "number" ? row.score.toFixed(4) : "—"
    };
  });
}

/** Citations merged with per-chunk retrieval / rerank scores for observability tables. */
export function citationRowsForEvidenceTable(payload: ChatApiResponse): Array<{
  source: string;
  page: string;
  chunk_id: string;
  retrievalScore: string;
  rerankScore: string;
  preview: string;
}> {
  const chunks = payload.retrieval?.top_chunks;
  const byChunkId = new Map<string, { retrieval?: number; rerank?: number }>();
  const idToPreview = new Map<string, string>();
  if (Array.isArray(chunks)) {
    for (const ch of chunks) {
      const row = ch as {
        chunk_id?: string;
        retrieval_score?: number;
        rerank_score?: number;
        content?: string;
      };
      const id = String(row.chunk_id ?? "");
      if (!id) continue;
      byChunkId.set(id, {
        retrieval: typeof row.retrieval_score === "number" ? row.retrieval_score : undefined,
        rerank: typeof row.rerank_score === "number" ? row.rerank_score : undefined
      });
      idToPreview.set(id, String(row.content ?? ""));
    }
  }
  const cites = payload.retrieval?.evidence?.citations;
  if (!Array.isArray(cites)) return [];
  return cites.map((c) => {
    const row = c as { source?: string; page?: number | null; chunk_id?: string };
    const cid = String(row.chunk_id ?? "—");
    const scores = byChunkId.get(cid);
    const raw = idToPreview.get(cid) ?? "";
    const preview = raw.length > 320 ? `${raw.slice(0, 320)}…` : raw;
    return {
      source: String(row.source ?? "—"),
      page: row.page != null ? String(row.page) : "—",
      chunk_id: cid,
      retrievalScore: scores?.retrieval != null ? scores.retrieval.toFixed(4) : "—",
      rerankScore: scores?.rerank != null ? scores.rerank.toFixed(4) : "—",
      preview
    };
  });
}
