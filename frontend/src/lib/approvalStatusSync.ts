import { apiGet } from "./api";
import type { ChatApiResponse, ServerApprovalStatus } from "./chatFormatters";

type ApprovalApiRow = {
  approval_id: string;
  status: string;
};

function normalizeStatus(raw: string | undefined): ServerApprovalStatus | null {
  const s = (raw ?? "").toUpperCase();
  if (s === "PENDING" || s === "APPROVED" || s === "REJECTED") return s;
  return null;
}

/** Load current DB status for each approval id (for Observability Runs). */
export async function fetchApprovalStatusMap(ids: string[]): Promise<Record<string, ServerApprovalStatus>> {
  const unique = [...new Set(ids.filter((x) => typeof x === "string" && x.trim().length > 0))];
  const out: Record<string, ServerApprovalStatus> = {};
  await Promise.all(
    unique.map(async (id) => {
      try {
        const row = (await apiGet(`/approvals/${encodeURIComponent(id)}`)) as ApprovalApiRow;
        const n = normalizeStatus(row.status);
        if (n) out[id] = n;
      } catch {
        /* missing or network */
      }
    })
  );
  return out;
}

export function withServerApprovalStatus(
  payload: ChatApiResponse,
  statusMap: Record<string, ServerApprovalStatus>
): ChatApiResponse {
  const aid = payload.approval_id;
  if (!aid) return payload;
  const s = statusMap[aid];
  if (!s) return payload;
  if (payload.server_approval_status === s) return payload;
  return { ...payload, server_approval_status: s };
}
