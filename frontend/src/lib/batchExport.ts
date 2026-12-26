import type { BatchRouteSummary, ModelKey, RouteResponse } from "./types";

export interface BatchExportRow {
  id: string;
  text: string;
  ok: boolean;
  label?: string | null;
  label_valid?: boolean;
  label_match?: string | null;
  prediction?: RouteResponse;
  errorMessage?: string;
}

const FORMULA_TRIGGER_RE = /^[\s]*[=+\-@\t\r\uFF1D\uFF0B\uFF0D\uFF20]/;
const DIRECT_TRIGGER_CHARS = new Set([
  "=",
  "+",
  "-",
  "@",
  "\t",
  "\r",
  "\uFF1D",
  "\uFF0B",
  "\uFF0D",
  "\uFF20",
]);

/**
 * OWASP CSV formula-injection neutralization:
 * - Strips NUL bytes
 * - Prefixes cells starting with = + - @ \t \r (or leading whitespace / fullwidth equivalents) with '
 * - Always wraps output in RFC 4180 double quotes and escapes internal quotes as ""
 */
export function sanitizeCsvCell(value: unknown): string {
  const raw = value === null || value === undefined ? "" : String(value);
  const noNul = raw.replace(/\0/g, "");
  const safe =
    noNul.length > 0 &&
    (DIRECT_TRIGGER_CHARS.has(noNul[0]) || FORMULA_TRIGGER_RE.test(noNul))
      ? `'${noNul}`
      : noNul;
  return `"${safe.replace(/"/g, '""')}"`;
}

export function exportPredictionsCsv(rows: readonly BatchExportRow[]): string {
  const headers = [
    "id",
    "text",
    "ok",
    "predicted_intent",
    "confidence",
    "review_recommendation",
    "needs_review",
    "action",
    "queue_id",
    "queue_name",
    "risk_tier",
    "p2",
    "margin",
    "entropy_norm",
    "energy_score",
    "oos_flagged",
    "cross_queue_conflict",
    "reason_codes",
    "explanation",
    "label",
    "label_valid",
    "label_match",
    "runtime_used",
    "model_version",
  ];

  const lines = [headers.map(sanitizeCsvCell).join(",")];
  for (const row of rows) {
    const p = row.prediction;
    lines.push(
      [
        row.id,
        row.text,
        row.ok,
        p?.predicted_intent ?? "",
        p ? p.confidence.toFixed(6) : "",
        p?.review_recommendation ?? "",
        p?.needs_review ?? "",
        p?.action ?? "",
        p?.queue.id ?? "",
        p?.queue.name ?? "",
        p?.risk_tier ?? "",
        p ? p.signals.p2.toFixed(6) : "",
        p ? p.signals.margin.toFixed(6) : "",
        p ? p.signals.entropy_norm.toFixed(6) : "",
        p ? p.signals.energy_score.toFixed(4) : "",
        p?.signals.oos_flagged ?? "",
        p?.signals.cross_queue_conflict ?? "",
        p ? p.reason_codes.join("|") : "",
        p?.explanation ?? row.errorMessage ?? "",
        row.label ?? "",
        row.label_valid ?? "",
        row.label_match ?? "",
        p?.runtime_used ?? "",
        p?.model_version ?? "",
      ]
        .map(sanitizeCsvCell)
        .join(","),
    );
  }
  return lines.join("\r\n");
}

export function exportPredictionsJson(payload: {
  rows: readonly BatchExportRow[];
  summary: BatchRouteSummary;
  model: ModelKey;
  exportedAt: string;
}): string {
  try {
    return JSON.stringify(
      {
        exported_at: payload.exportedAt,
        model: payload.model,
        summary: payload.summary,
        results: payload.rows.map((r) => ({
          id: r.id,
          text: r.text,
          ok: r.ok,
          label: r.label ?? null,
          label_valid: r.label_valid,
          label_match: r.label_match ?? null,
          prediction: r.prediction ?? null,
          error: r.errorMessage ?? null,
        })),
      },
      null,
      2,
    );
  } catch (error) {
    const reason = error instanceof Error ? error.message : String(error);
    throw new Error(`Failed to serialize batch predictions JSON: ${reason}`);
  }
}

export function buildSampleCsv(): string {
  return [
    "id,message,intent",
    't_001,"my card was swallowed by the atm lol",card_swallowed',
    't_002,"I sent a bank transfer yesterday and the recipient still has not received it",transfer_not_received_by_recipient',
    't_003,"I lost my wallet and the transfer I sent is still missing",lost_or_stolen_card',
    't_004,"There is a card payment I do not recognise on my statement",card_payment_not_recognised',
    't_005,"Can you tell me the weather in Tokyo tomorrow?",',
    't_006,"please cancel my pending transfer right now",cancel_transfer',
    't_007,"my top up failed twice this morning",top_up_failed',
    't_008,"how do I activate my new physical card",activate_my_card',
  ].join("\n");
}

export function triggerFileDownload(
  content: string,
  filename: string,
  mimeType: string,
): void {
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  link.style.display = "none";
  try {
    document.body.appendChild(link);
    link.click();
  } finally {
    if (link.parentNode) {
      link.parentNode.removeChild(link);
    }
    URL.revokeObjectURL(url);
  }
}
