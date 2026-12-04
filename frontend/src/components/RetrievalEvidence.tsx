import { formatCitations } from "../lib/evaluationRunUtils";
import type { ChatApiResponse } from "../lib/chatFormatters";

export function RetrievalEvidence({ payload }: { payload: ChatApiResponse }) {
  const cites = formatCitations(payload);
  const chunks = payload.retrieval?.top_chunks;
  const list = Array.isArray(chunks) ? chunks : [];

  return (
    <div className="space-y-3 border-t border-slate-800/80 pt-3 text-xs text-slate-300">
      <div>
        <div className="mb-1 text-[11px] font-medium uppercase tracking-wide text-slate-500">Citations</div>
        <div className="overflow-x-auto rounded border border-slate-800">
          <table className="w-full text-[11px]">
            <thead>
              <tr className="bg-slate-950 text-slate-500">
                <th className="px-2 py-1 text-left">Source</th>
                <th className="px-2 py-1 text-left">Page</th>
                <th className="px-2 py-1 text-left">chunk_id</th>
                <th className="px-2 py-1 text-right">Score</th>
              </tr>
            </thead>
            <tbody>
              {cites.length === 0 ? (
                <tr>
                  <td colSpan={4} className="px-2 py-2 text-slate-600">
                    None
                  </td>
                </tr>
              ) : (
                cites.map((c, i) => (
                  <tr key={i} className="border-t border-slate-800">
                    <td className="px-2 py-1">{c.source}</td>
                    <td className="px-2 py-1">{c.page}</td>
                    <td className="px-2 py-1 font-mono text-[10px]">{c.chunk_id}</td>
                    <td className="px-2 py-1 text-right">{c.score}</td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>
      </div>
      <div>
        <div className="mb-1 text-[11px] font-medium uppercase tracking-wide text-slate-500">Retrieved chunk previews</div>
        <div className="max-h-48 space-y-2 overflow-y-auto rounded border border-slate-800 bg-slate-950/50 p-2">
          {list.length === 0 ? (
            <p className="text-rose-400/90">No chunks</p>
          ) : (
            list.map((ch, i) => {
              const row = ch as Record<string, unknown>;
              const content = String(row.content ?? "");
              const prev = content.length > 240 ? `${content.slice(0, 240)}…` : content;
              const rs = row.retrieval_score;
              const rr = row.rerank_score;
              const scoreLine =
                typeof rs === "number"
                  ? typeof rr === "number"
                    ? `retrieval ${rs.toFixed(4)} · rerank ${rr.toFixed(4)}`
                    : `retrieval ${rs.toFixed(4)}`
                  : "—";
              return (
                <div key={i} className="border-b border-slate-800/80 pb-2 last:border-0">
                  <div className="font-mono text-[10px] text-slate-500">
                    {String(row.source ?? "")} · p.{row.page != null ? String(row.page) : "—"} · {scoreLine}
                  </div>
                  <div className="mt-1 text-slate-400">{prev}</div>
                </div>
              );
            })
          )}
        </div>
      </div>
    </div>
  );
}
