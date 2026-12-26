import { Fragment, useEffect, useMemo, useRef, useState } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Download,
  Search,
  ShieldAlert,
} from "lucide-react";
import {
  exportPredictionsCsv,
  exportPredictionsJson,
  triggerFileDownload,
  type BatchExportRow,
} from "@/lib/batchExport";
import type {
  BatchRouteResultRow,
  BatchRouteSummary,
  ModelKey,
  RiskTier,
  RoutingAction,
} from "@/lib/types";
import { cn } from "@/lib/utils";

export interface BatchLedgerTableProps {
  results: readonly BatchRouteResultRow[];
  textById: ReadonlyMap<string, string>;
  summary: BatchRouteSummary;
  model: ModelKey;
}

const ACTION_FILTERS: readonly ("ALL" | RoutingAction)[] = [
  "ALL",
  "AUTO_ROUTE",
  "AGENT_ASSIST",
  "HUMAN_ESCALATE",
];

const TIER_FILTERS: readonly ("ALL" | RiskTier)[] = [
  "ALL",
  "HIGH",
  "MEDIUM",
  "LOW",
];

const ROW_HEIGHT_PX = 48;
const VIEWPORT_HEIGHT_PX = 540;
const OVERSCAN_ROWS = 8;

function VerdictBadge({ action }: { action: RoutingAction }) {
  if (action === "AUTO_ROUTE") {
    return (
      <span className="inline-flex items-center gap-1 rounded-[2px] border border-[var(--verdict-auto-border)] bg-[var(--verdict-auto-bg)] px-2 py-0.5 font-mono-code text-[11px] font-medium whitespace-nowrap text-[var(--verdict-auto-fg)]">
        <CheckCircle2 className="h-3 w-3 shrink-0" aria-hidden="true" />
        AUTO_ROUTE
      </span>
    );
  }
  if (action === "AGENT_ASSIST") {
    return (
      <span className="inline-flex items-center gap-1 rounded-[2px] border border-[var(--verdict-assist-border)] bg-[var(--verdict-assist-bg)] px-2 py-0.5 font-mono-code text-[11px] font-medium whitespace-nowrap text-[var(--verdict-assist-fg)]">
        <AlertTriangle className="h-3 w-3 shrink-0" aria-hidden="true" />
        AGENT_ASSIST
      </span>
    );
  }
  return (
    <span className="inline-flex items-center gap-1 rounded-[2px] border border-[var(--verdict-escalate-border)] bg-[var(--verdict-escalate-bg)] px-2 py-0.5 font-mono-code text-[11px] font-medium whitespace-nowrap text-[var(--verdict-escalate-fg)]">
      <ShieldAlert className="h-3 w-3 shrink-0" aria-hidden="true" />
      HUMAN_ESCALATE
    </span>
  );
}

function RiskChip({ tier }: { tier: RiskTier }) {
  const styles =
    tier === "HIGH"
      ? "border-[var(--risk-high-border)] bg-[var(--risk-high-bg)] text-[var(--risk-high-fg)]"
      : tier === "MEDIUM"
        ? "border-[var(--risk-medium-border)] bg-[var(--risk-medium-bg)] text-[var(--risk-medium-fg)]"
        : "border-[var(--risk-low-border)] bg-[var(--risk-low-bg)] text-[var(--risk-low-fg)]";
  return (
    <span
      className={cn(
        "inline-flex items-center rounded-[2px] border px-1.5 py-0.5 font-mono-code text-[11px] font-medium whitespace-nowrap",
        styles,
      )}
    >
      {tier}
    </span>
  );
}

export function BatchLedgerTable({
  results,
  textById,
  summary,
  model,
}: BatchLedgerTableProps) {
  const [actionFilter, setActionFilter] = useState<"ALL" | RoutingAction>("ALL");
  const [reviewOnly, setReviewOnly] = useState(false);
  const [tierFilter, setTierFilter] = useState<"ALL" | RiskTier>("ALL");
  const [queueFilter, setQueueFilter] = useState<string>("ALL");
  const [searchQuery, setSearchQuery] = useState("");
  const [expandedId, setExpandedId] = useState<string | null>(null);
  const [exportError, setExportError] = useState<string | null>(null);
  const [scrollTop, setScrollTop] = useState(0);
  const scrollContainerRef = useRef<HTMLDivElement>(null);

  const resetScroll = () => {
    setScrollTop(0);
    if (scrollContainerRef.current) {
      scrollContainerRef.current.scrollTop = 0;
    }
  };

  useEffect(() => {
    resetScroll();
    setExpandedId(null);
  }, [results]);

  const modelQualifier =
    model === "baseline"
      ? "Vanilla fine-tune (Rung 0, raw softmax)"
      : "Tuned (calibrated, T fit on OOF)";

  const reviewQueueCount = useMemo(
    () => results.filter((r) => r.prediction?.needs_review).length,
    [results],
  );

  const queueOptions = useMemo(() => {
    const ids = Object.keys(summary.queues).sort();
    return ["ALL", ...ids];
  }, [summary.queues]);

  const enrichedRows = useMemo<BatchExportRow[]>(() => {
    return results.map((row) => ({
      id: row.id,
      text: textById.get(row.id) ?? "",
      ok: row.ok,
      label: row.label,
      label_valid: row.label_valid,
      label_match: row.label_match,
      prediction: row.prediction,
      errorMessage: row.error?.message,
    }));
  }, [results, textById]);

  const filteredRows = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    return enrichedRows.filter((row) => {
      const p = row.prediction;
      if (reviewOnly && !p?.needs_review) return false;
      if (actionFilter !== "ALL") {
        if (!p || p.action !== actionFilter) return false;
      }
      if (tierFilter !== "ALL") {
        if (!p || p.risk_tier !== tierFilter) return false;
      }
      if (queueFilter !== "ALL") {
        if (!p || p.queue.id !== queueFilter) return false;
      }
      if (q) {
        const haystack = [
          row.id,
          row.text,
          row.label ?? "",
          p?.predicted_intent ?? "",
          p?.queue.id ?? "",
          p?.queue.name ?? "",
          ...(p?.reason_codes ?? []),
        ]
          .join(" ")
          .toLowerCase();
        if (!haystack.includes(q)) return false;
      }
      return true;
    });
  }, [enrichedRows, reviewOnly, actionFilter, tierFilter, queueFilter, searchQuery]);

  const useWindowing = filteredRows.length > 0;
  const maxStart = Math.max(0, filteredRows.length - 1);
  const rawStartIdx = useWindowing
    ? Math.max(0, Math.floor(scrollTop / ROW_HEIGHT_PX) - OVERSCAN_ROWS)
    : 0;
  const startIdx = useWindowing ? Math.min(rawStartIdx, maxStart) : 0;
  const rawEndIdx = useWindowing
    ? Math.ceil((scrollTop + VIEWPORT_HEIGHT_PX) / ROW_HEIGHT_PX) + OVERSCAN_ROWS
    : filteredRows.length;
  const endIdx = useWindowing
    ? Math.min(filteredRows.length, Math.max(startIdx + 1, rawEndIdx))
    : filteredRows.length;
  const visibleRows = useWindowing
    ? filteredRows.slice(startIdx, endIdx)
    : filteredRows;
  const topSpacerHeight = useWindowing ? startIdx * ROW_HEIGHT_PX : 0;
  const bottomSpacerHeight = useWindowing
    ? Math.max(0, (filteredRows.length - endIdx) * ROW_HEIGHT_PX)
    : 0;

  const handleExportCsv = () => {
    setExportError(null);
    try {
      const csv = exportPredictionsCsv(filteredRows);
      triggerFileDownload(csv, "intentfit_batch_predictions.csv", "text/csv;charset=utf-8");
    } catch (error) {
      setExportError(error instanceof Error ? error.message : "Failed to export CSV.");
    }
  };

  const handleExportJson = () => {
    setExportError(null);
    try {
      const json = exportPredictionsJson({
        rows: filteredRows,
        summary,
        model,
        exportedAt: new Date().toISOString(),
      });
      triggerFileDownload(json, "intentfit_batch_predictions.json", "application/json");
    } catch (error) {
      setExportError(error instanceof Error ? error.message : "Failed to export JSON.");
    }
  };

  return (
    <section
      aria-label="Routing ledger"
      className="border border-[var(--border-hairline)] bg-[var(--bg-surface)]"
    >
      {exportError && (
        <div
          role="alert"
          className="border-b border-[var(--risk-high-border)] bg-[var(--risk-high-bg)] px-4 py-2 font-mono-code text-xs text-[var(--risk-high-fg)]"
        >
          {exportError}
        </div>
      )}
      <div className="flex flex-col gap-3 border-b border-[var(--border-hairline)] p-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex flex-wrap items-center gap-1" role="group" aria-label="Filter by action">
            <button
              type="button"
              aria-pressed={reviewOnly}
              onClick={() => {
                setReviewOnly((prev) => !prev);
                resetScroll();
              }}
              className={cn(
                "min-h-[44px] cursor-pointer rounded-[2px] border px-3 font-mono-code text-xs font-medium whitespace-nowrap",
                reviewOnly
                  ? "border-[var(--ink-primary)] bg-[var(--ink-primary)] text-[var(--ink-inverse)]"
                  : "border-[var(--border-control)] bg-[var(--bg-subtle)] text-[var(--ink-primary)] hover:opacity-90",
              )}
            >
              Review Queue ({reviewQueueCount})
            </button>
            {ACTION_FILTERS.map((action) => {
              const active = actionFilter === action;
              return (
                <button
                  key={action}
                  type="button"
                  aria-pressed={active}
                  onClick={() => {
                    setActionFilter(action);
                    resetScroll();
                  }}
                  className={cn(
                    "min-h-[44px] cursor-pointer rounded-[2px] border px-3 font-mono-code text-xs font-medium whitespace-nowrap",
                    active
                      ? "border-[var(--ink-primary)] bg-[var(--ink-primary)] text-[var(--ink-inverse)]"
                      : "border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]",
                  )}
                >
                  {action}
                </button>
              );
            })}
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={handleExportCsv}
              className="inline-flex min-h-[44px] cursor-pointer items-center gap-1.5 rounded-[2px] border border-[var(--border-control)] bg-[var(--bg-surface)] px-3 text-xs font-medium text-[var(--ink-primary)] hover:bg-[var(--bg-subtle)]"
            >
              <Download className="h-3.5 w-3.5" aria-hidden="true" />
              Export Filtered CSV
            </button>
            <button
              type="button"
              onClick={handleExportJson}
              className="inline-flex min-h-[44px] cursor-pointer items-center gap-1.5 rounded-[2px] border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-3 text-xs font-medium text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]"
            >
              <Download className="h-3.5 w-3.5" aria-hidden="true" />
              Export JSON
            </button>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <div className="relative min-w-[200px] flex-1">
            <Search
              className="pointer-events-none absolute left-3 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-[var(--ink-muted)]"
              aria-hidden="true"
            />
            <input
              type="search"
              value={searchQuery}
              onChange={(e) => {
                setSearchQuery(e.target.value);
                resetScroll();
              }}
              placeholder="Search id, message, intent, or reason code..."
              aria-label="Search ledger rows"
              className="min-h-[44px] w-full rounded-[2px] border border-[var(--border-control)] bg-[var(--bg-canvas)] pl-9 pr-3 text-xs text-[var(--ink-primary)] placeholder:text-[var(--ink-muted)]"
            />
          </div>

          <select
            aria-label="Filter by risk tier"
            value={tierFilter}
            onChange={(e) => {
              setTierFilter(e.target.value as "ALL" | RiskTier);
              resetScroll();
            }}
            className="min-h-[44px] cursor-pointer rounded-[2px] border border-[var(--border-control)] bg-[var(--bg-canvas)] px-3 text-xs text-[var(--ink-primary)]"
          >
            {TIER_FILTERS.map((t) => (
              <option key={t} value={t}>
                {t === "ALL" ? "All Risk Tiers" : `Tier: ${t}`}
              </option>
            ))}
          </select>

          <select
            aria-label="Filter by queue"
            value={queueFilter}
            onChange={(e) => {
              setQueueFilter(e.target.value);
              resetScroll();
            }}
            className="min-h-[44px] cursor-pointer rounded-[2px] border border-[var(--border-control)] bg-[var(--bg-canvas)] px-3 text-xs text-[var(--ink-primary)]"
          >
            {queueOptions.map((q) => (
              <option key={q} value={q}>
                {q === "ALL" ? "All Queues" : q}
              </option>
            ))}
          </select>

          <span className="font-mono-code text-xs tabular-nums text-[var(--ink-muted)]">
            {filteredRows.length} / {enrichedRows.length} rows
          </span>
        </div>
        <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] text-[var(--ink-secondary)]">
          <span>
            Executed model:{" "}
            <strong className="font-mono-code text-[var(--ink-primary)]">
              {modelQualifier}
            </strong>
          </span>
        </div>
      </div>

      <div
        ref={scrollContainerRef}
        className="max-h-[540px] w-full overflow-auto"
        onScroll={(e) => setScrollTop(e.currentTarget.scrollTop)}
        data-testid="batch-ledger-scroll"
      >
        <table className="w-full min-w-[780px] border-collapse text-left text-xs">
          <thead className="sticky top-0 z-10">
            <tr className="border-b border-[var(--border-hairline)] bg-[var(--bg-canvas)] text-[11px] font-medium uppercase tracking-wide text-[var(--ink-muted)]">
              <th className="w-10 px-3 py-2.5">
                <span className="sr-only">Expand</span>
              </th>
              <th className="px-3 py-2.5">Row</th>
              <th className="px-3 py-2.5">Message</th>
              <th className="px-3 py-2.5">Predicted Intent</th>
              <th className="px-3 py-2.5">Queue / Tier</th>
              <th className="px-3 py-2.5">Verdict</th>
              <th className="px-3 py-2.5 text-right">Conf.</th>
              <th className="px-3 py-2.5">Reason Codes</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-[var(--border-hairline)]">
            {filteredRows.length === 0 ? (
              <tr>
                <td colSpan={8} className="px-4 py-8 text-center text-xs text-[var(--ink-muted)]">
                  No rows match the active filters.
                </td>
              </tr>
            ) : (
              <>
                {topSpacerHeight > 0 ? (
                  <tr aria-hidden="true" data-testid="virtual-spacer-top">
                    <td colSpan={8} style={{ height: topSpacerHeight, padding: 0, border: 0 }} />
                  </tr>
                ) : null}
                {visibleRows.map((row) => {
                const isExpanded = expandedId === row.id;
                const p = row.prediction;
                return (
                  <Fragment key={row.id}>
                    <tr
                      data-testid="batch-ledger-row"
                      className={cn(
                        "h-[48px] cursor-pointer hover:bg-[var(--bg-canvas)]",
                        isExpanded && "bg-[var(--bg-canvas)]",
                      )}
                      onClick={() => setExpandedId(isExpanded ? null : row.id)}
                    >
                      <td className="px-2 py-2.5">
                        <button
                          type="button"
                          aria-expanded={isExpanded}
                          aria-label={`${isExpanded ? "Collapse" : "Expand"} row ${row.id}`}
                          onClick={(e) => {
                            e.stopPropagation();
                            setExpandedId(isExpanded ? null : row.id);
                          }}
                          className="inline-flex h-8 w-8 cursor-pointer items-center justify-center rounded-[2px] text-[var(--ink-secondary)] hover:bg-[var(--bg-subtle)] hover:text-[var(--ink-primary)]"
                        >
                          {isExpanded ? (
                            <ChevronDown className="h-4 w-4" aria-hidden="true" />
                          ) : (
                            <ChevronRight className="h-4 w-4" aria-hidden="true" />
                          )}
                        </button>
                      </td>
                      <td className="px-3 py-2.5 font-mono-code text-[var(--ink-secondary)] whitespace-nowrap">
                        {row.id}
                      </td>
                      <td className="max-w-[260px] truncate px-3 py-2.5 text-[var(--ink-primary)]">
                        {row.text || "—"}
                      </td>
                      <td className="px-3 py-2.5 font-mono-code text-[var(--ink-primary)]">
                        {p ? p.predicted_intent : "ERROR"}
                        {row.label_valid === false ? (
                          <span className="ml-1.5 rounded-[2px] border border-[var(--border-control)] px-1 py-0.5 text-[10px] text-[var(--ink-secondary)]">
                            label_valid:false
                          </span>
                        ) : null}
                      </td>
                      <td className="px-3 py-2.5">
                        {p ? (
                          <div className="flex items-center gap-1.5 whitespace-nowrap">
                            <span className="text-[var(--ink-secondary)]">{p.queue.id}</span>
                            <RiskChip tier={p.risk_tier} />
                          </div>
                        ) : (
                          "—"
                        )}
                      </td>
                      <td className="px-3 py-2.5">
                        {p ? <VerdictBadge action={p.action} /> : (
                          <span className="font-mono-code text-[var(--verdict-escalate-fg)]">
                            VALIDATION_ERROR
                          </span>
                        )}
                      </td>
                      <td className="px-3 py-2.5 text-right font-mono-code tabular-nums text-[var(--ink-primary)]">
                        {p ? `${(p.confidence * 100).toFixed(1)}%` : "—"}
                      </td>
                      <td className="max-w-[220px] truncate px-3 py-2.5 font-mono-code text-[11px] text-[var(--ink-secondary)]">
                        {p ? p.reason_codes.join(", ") : row.errorMessage ?? "—"}
                      </td>
                    </tr>

                    {isExpanded ? (
                      <tr className="bg-[var(--bg-canvas)]">
                        <td colSpan={8} className="border-t border-[var(--border-hairline)] px-6 py-4">
                          <div className="grid gap-4 md:grid-cols-2">
                            <div className="flex flex-col gap-2">
                              <span className="text-[11px] font-medium uppercase tracking-wide text-[var(--ink-muted)]">
                                Full Message
                              </span>
                              <p className="rounded-[2px] border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-3 text-xs leading-relaxed text-[var(--ink-primary)]">
                                {row.text || "—"}
                              </p>
                              {p ? (
                                <p className="text-xs text-[var(--ink-secondary)]">
                                  {p.explanation}
                                </p>
                              ) : null}
                              <div className="flex flex-wrap gap-3 font-mono-code text-[11px] text-[var(--ink-secondary)]">
                                <span>
                                  needs_review:{" "}
                                  <strong className="text-[var(--ink-primary)]">
                                    {p ? String(p.needs_review) : "—"}
                                  </strong>
                                </span>
                                {row.label ? (
                                  <span>
                                    label:{" "}
                                    <strong className="text-[var(--ink-primary)]">
                                      {row.label}
                                    </strong>{" "}
                                    (valid: {String(row.label_valid ?? true)})
                                  </span>
                                ) : null}
                              </div>
                            </div>

                            {p ? (
                              <div className="flex flex-col gap-3">
                                <div>
                                  <span className="text-[11px] font-medium uppercase tracking-wide text-[var(--ink-muted)]">
                                    Top-3 Probabilities
                                  </span>
                                  <ul className="mt-1.5 flex flex-col gap-1">
                                    {p.top3.map((item, i) => (
                                      <li
                                        key={`${row.id}-top3-${i}`}
                                        className="flex items-center justify-between gap-2 rounded-[2px] border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-2.5 py-1.5 font-mono-code text-[11px]"
                                      >
                                        <span className="truncate text-[var(--ink-primary)]">
                                          {i + 1}. {item.intent}
                                        </span>
                                        <span className="tabular-nums text-[var(--ink-secondary)] whitespace-nowrap">
                                          {item.queue_id} · {(item.probability * 100).toFixed(1)}%
                                        </span>
                                      </li>
                                    ))}
                                  </ul>
                                </div>

                                <div className="grid grid-cols-2 gap-2 font-mono-code text-[11px] sm:grid-cols-4">
                                  <div className="border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-2">
                                    <span className="block text-[var(--ink-muted)]">margin</span>
                                    <span className="tabular-nums text-[var(--ink-primary)]">
                                      {p.signals.margin.toFixed(3)}
                                    </span>
                                  </div>
                                  <div className="border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-2">
                                    <span className="block text-[var(--ink-muted)]">entropy_norm</span>
                                    <span className="tabular-nums text-[var(--ink-primary)]">
                                      {p.signals.entropy_norm.toFixed(3)}
                                    </span>
                                  </div>
                                  <div className="border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-2">
                                    <span className="block text-[var(--ink-muted)]">energy</span>
                                    <span className="tabular-nums text-[var(--ink-primary)]">
                                      {p.signals.energy_score.toFixed(2)}
                                    </span>
                                  </div>
                                  <div className="border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-2">
                                    <span className="block text-[var(--ink-muted)]">flags</span>
                                    <span className="text-[var(--ink-primary)]">
                                      {p.signals.oos_flagged ? "OOS" : "in-dist"}
                                      {p.signals.cross_queue_conflict ? " · XQ" : ""}
                                    </span>
                                  </div>
                                </div>
                              </div>
                            ) : null}
                          </div>
                        </td>
                      </tr>
                    ) : null}
                  </Fragment>
                );
              })}
                {bottomSpacerHeight > 0 ? (
                  <tr aria-hidden="true" data-testid="virtual-spacer-bottom">
                    <td colSpan={8} style={{ height: bottomSpacerHeight, padding: 0, border: 0 }} />
                  </tr>
                ) : null}
              </>
            )}
          </tbody>
        </table>
      </div>
    </section>
  );
}
