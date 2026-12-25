import { useState } from "react";
import { ChevronDown, Copy, Terminal } from "lucide-react";
import { getApiBaseUrl } from "@/lib/api";
import { humanizeQueue } from "@/lib/humanize";
import { cn } from "@/lib/utils";
import type { QueueMap, RouteResponse } from "@/lib/types";

export interface TechnicalAuditCollapsibleProps {
  response: RouteResponse;
  requestText?: string;
  queueMap?: QueueMap | null;
  defaultOpen?: boolean;
}

/**
 * Layer 2 technical audit tray: keeps verbatim contract slugs, reason codes,
 * full top-k table, model provenance, and Copy JSON / Copy curl actions cleanly
 * collapsed until inspected.
 */
export function TechnicalAuditCollapsible({
  response,
  requestText = "",
  queueMap,
  defaultOpen = false,
}: TechnicalAuditCollapsibleProps) {
  const [open, setOpen] = useState(defaultOpen);
  const [copied, setCopied] = useState<"json" | "curl" | "id" | null>(null);

  const handleCopy = async (kind: "json" | "curl" | "id") => {
    const apiBase = getApiBaseUrl() || "http://localhost:8000";
    const content =
      kind === "id"
        ? response.predicted_intent
        : kind === "json"
          ? JSON.stringify(response, null, 2)
          : `curl -X POST ${apiBase}/v1/route -H "Content-Type: application/json" -d '${JSON.stringify({ text: requestText || response.predicted_intent, model: response.model }).replace(/'/g, "'\\''")}'`;
    try {
      await navigator.clipboard.writeText(content);
      setCopied(kind);
      window.setTimeout(() => setCopied(null), 1500);
    } catch {
      // Clipboard API unavailable in restricted contexts
    }
  };

  const modelProvenance =
    response.model === "tuned"
      ? "Tuned (calibrated, T fit on OOF)"
      : "Vanilla fine-tune (Rung 0, raw softmax)";

  return (
    <section
      aria-label="Technical audit and contract trace"
      className="rounded-[2px] border border-[var(--border-subtle)] bg-[var(--bg-surface)]"
    >
      <button
        type="button"
        aria-expanded={open}
        onClick={() => setOpen((prev) => !prev)}
        className="flex min-h-[44px] w-full cursor-pointer items-center justify-between gap-2 px-3 py-2 text-left text-xs font-medium text-[var(--ink-secondary)] outline-hidden hover:bg-[var(--bg-subtle)] hover:text-[var(--ink-primary)] focus-visible:ring-2 focus-visible:ring-[var(--focus-ring)]"
      >
        <span className="truncate font-mono-code">
          {`Inspect contract & trace · ${response.predicted_intent}`}
        </span>
        <ChevronDown
          className={cn(
            "h-4 w-4 shrink-0 transition-transform motion-reduce:transition-none",
            open && "rotate-180",
          )}
          aria-hidden="true"
        />
      </button>

      {open ? (
        <div className="flex flex-col gap-3 border-t border-[var(--border-subtle)] p-3 text-xs">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex flex-wrap items-center gap-2 font-mono-code text-[11px]">
              <span className="text-[var(--ink-muted)]">intent_id:</span>
              <span className="break-all text-[var(--ink-primary)]">
                {response.predicted_intent}
              </span>
              <button
                type="button"
                onClick={() => void handleCopy("id")}
                className="inline-flex min-h-[32px] cursor-pointer items-center gap-1 rounded-[2px] border border-[var(--border-subtle)] px-1.5 text-[11px] text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]"
              >
                <Copy className="h-3 w-3" aria-hidden="true" />
                <span>{copied === "id" ? "Copied" : "Copy"}</span>
              </button>
            </div>
            <div className="flex flex-wrap items-center gap-1.5">
              <button
                type="button"
                onClick={() => void handleCopy("json")}
                className="inline-flex min-h-[44px] cursor-pointer items-center gap-1.5 rounded-[2px] border border-[var(--border-control)] px-2.5 text-xs text-[var(--ink-primary)] hover:bg-[var(--bg-subtle)]"
              >
                <Copy className="h-3.5 w-3.5" aria-hidden="true" />
                <span>{copied === "json" ? "Copied" : "Copy JSON"}</span>
              </button>
              <button
                type="button"
                onClick={() => void handleCopy("curl")}
                className="inline-flex min-h-[44px] cursor-pointer items-center gap-1.5 rounded-[2px] border border-[var(--border-control)] px-2.5 text-xs text-[var(--ink-primary)] hover:bg-[var(--bg-subtle)]"
              >
                <Terminal className="h-3.5 w-3.5" aria-hidden="true" />
                <span>{copied === "curl" ? "Copied" : "Copy curl"}</span>
              </button>
            </div>
          </div>

          <dl className="grid grid-cols-1 gap-2 border-y border-[var(--border-subtle)] py-2 font-mono-code text-[11px] sm:grid-cols-2">
            <div>
              <dt className="text-[var(--ink-muted)]">Model Provenance</dt>
              <dd className="text-[var(--ink-primary)]">{modelProvenance}</dd>
            </div>
            <div>
              <dt className="text-[var(--ink-muted)]">Review Flag</dt>
              <dd className="text-[var(--ink-primary)]">
                {`needs_review: ${response.needs_review ? "yes" : "no"} · latency: ${response.latency_ms.toFixed(1)} ms`}
              </dd>
            </div>
            <div className="sm:col-span-2">
              <dt className="mb-1 text-[var(--ink-muted)]">Reason Codes</dt>
              <dd className="flex flex-wrap gap-1">
                {response.reason_codes.map((code) => (
                  <span
                    key={code}
                    className="break-all rounded-[2px] border border-[var(--border-subtle)] bg-[var(--bg-subtle)] px-1.5 py-0.5 text-[var(--ink-primary)]"
                  >
                    {code}
                  </span>
                ))}
              </dd>
            </div>
          </dl>

          <div className="overflow-x-auto">
            <table className="w-full border-collapse text-left font-mono-code text-[11px]">
              <thead>
                <tr className="border-b border-[var(--border-subtle)] text-[var(--ink-muted)]">
                  <th className="py-1 pr-2 font-medium">#</th>
                  <th className="py-1 pr-2 font-medium">Intent ID</th>
                  <th className="py-1 pr-2 font-medium">Queue</th>
                  <th className="py-1 pr-2 font-medium">Tier</th>
                  <th className="py-1 text-right font-medium">Prob</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[var(--border-subtle)]">
                {response.top3.map((item, idx) => (
                  <tr key={`${item.intent}-${idx}`}>
                    <td className="py-1.5 pr-2 text-[var(--ink-muted)]">{idx + 1}</td>
                    <td className="py-1.5 pr-2 text-[var(--ink-primary)]">{item.intent}</td>
                    <td className="py-1.5 pr-2 text-[var(--ink-secondary)]">
                      {humanizeQueue(item.queue_id, queueMap)}
                    </td>
                    <td className="py-1.5 pr-2 text-[var(--ink-secondary)]">{item.risk_tier}</td>
                    <td className="py-1.5 text-right tabular-nums text-[var(--ink-primary)]">
                      {`${(item.probability * 100).toFixed(1)}%`}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      ) : null}
    </section>
  );
}
