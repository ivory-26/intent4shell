import { fmtNum, fmtPct, provenanceBadgeLabel } from "@/lib/evidenceMath";
import type { EvalSummaryReport } from "@/lib/evidenceTypes";

export interface ScorecardPanelProps {
  report: EvalSummaryReport;
}

export function ScorecardPanel({ report }: ScorecardPanelProps) {
  const tunedTiers = report.models.tuned.per_tier ?? [];
  const baseTiers = report.models.baseline.per_tier ?? [];
  const baseTierMap = new Map(baseTiers.map((t) => [t.tier, t]));

  const tunedQueues = report.models.tuned.per_queue ?? [];
  const baseQueues = report.models.baseline.per_queue ?? [];
  const baseQueueMap = new Map(baseQueues.map((q) => [q.queue_id, q]));

  if (tunedTiers.length === 0 && tunedQueues.length === 0) {
    return null;
  }

  return (
    <div className="flex flex-col gap-4">
      {tunedTiers.length > 0 ? (
        <section
          aria-label="Per-tier scorecard"
          className="border border-[var(--border-hairline)] bg-[var(--bg-surface)]"
        >
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--border-hairline)] px-4 py-2.5">
            <h2 className="text-sm font-semibold text-[var(--ink-primary)]">
              Per-Tier Scorecard — Tuned (calibrated) vs Vanilla fine-tune (Rung 0)
            </h2>
            <span className="font-mono-code text-[11px] text-[var(--ink-secondary)]">
              {provenanceBadgeLabel(report.provenance)} · split={report.split?.name ?? "—"}
            </span>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full min-w-[780px] border-collapse text-left text-xs">
              <thead>
                <tr className="border-b border-[var(--border-hairline)] bg-[var(--bg-canvas)] text-[11px] font-medium uppercase tracking-wide text-[var(--ink-muted)]">
                  <th className="px-3 py-2">Tier</th>
                  <th className="px-3 py-2 text-right">n</th>
                  <th className="px-3 py-2 text-right">Recall (T / B)</th>
                  <th className="px-3 py-2 text-right">Precision (T / B)</th>
                  <th className="px-3 py-2 text-right">Coverage (T / B)</th>
                  <th className="px-3 py-2 text-right">Auto-Route Prec. (T / B)</th>
                  <th className="px-3 py-2 text-right">Exp. Cost (T / B)</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[var(--border-hairline)] font-mono-code tabular-nums">
                {tunedTiers.map((t) => {
                  const b = baseTierMap.get(t.tier);
                  return (
                    <tr key={t.tier}>
                      <td className="px-3 py-2 font-medium text-[var(--ink-primary)]">
                        {t.tier}
                      </td>
                      <td className="px-3 py-2 text-right">{t.n}</td>
                      <td className="px-3 py-2 text-right">
                        {fmtPct(t.recall)} / {fmtPct(b?.recall)}
                      </td>
                      <td className="px-3 py-2 text-right">
                        {fmtPct(t.precision)} / {fmtPct(b?.precision)}
                      </td>
                      <td className="px-3 py-2 text-right">
                        {fmtPct(t.coverage)} / {fmtPct(b?.coverage)}
                      </td>
                      <td className="px-3 py-2 text-right">
                        {fmtPct(t.auto_route_precision)} / {fmtPct(b?.auto_route_precision)}
                      </td>
                      <td className="px-3 py-2 text-right">
                        {fmtNum(t.expected_cost, 2)} / {fmtNum(b?.expected_cost, 2)}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </section>
      ) : null}

      {tunedQueues.length > 0 ? (
        <section
          aria-label="Per-queue scorecard"
          className="border border-[var(--border-hairline)] bg-[var(--bg-surface)]"
        >
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--border-hairline)] px-4 py-2.5">
            <h2 className="text-sm font-semibold text-[var(--ink-primary)]">
              Per-Queue Scorecard (T = Tuned calibrated · B = Rung 0 raw softmax)
            </h2>
            <span className="font-mono-code text-[11px] text-[var(--ink-secondary)]">
              {tunedQueues.length} queues
            </span>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full min-w-[820px] border-collapse text-left text-xs">
              <thead>
                <tr className="border-b border-[var(--border-hairline)] bg-[var(--bg-canvas)] text-[11px] font-medium uppercase tracking-wide text-[var(--ink-muted)]">
                  <th className="px-3 py-2">Queue</th>
                  <th className="px-3 py-2">Tier</th>
                  <th className="px-3 py-2 text-right">n</th>
                  <th className="px-3 py-2 text-right">Recall (T / B)</th>
                  <th className="px-3 py-2 text-right">Precision (T / B)</th>
                  <th className="px-3 py-2 text-right">Coverage (T / B)</th>
                  <th className="px-3 py-2 text-right">Auto-Route Prec. (T / B)</th>
                  <th className="px-3 py-2 text-right">Exp. Cost (T / B)</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[var(--border-hairline)] font-mono-code tabular-nums">
                {tunedQueues.map((q) => {
                  const b = baseQueueMap.get(q.queue_id);
                  return (
                    <tr key={q.queue_id}>
                      <td className="px-3 py-2 text-[var(--ink-primary)]">{q.queue_id}</td>
                      <td className="px-3 py-2 text-[var(--ink-secondary)]">{q.risk_tier}</td>
                      <td className="px-3 py-2 text-right">{q.n}</td>
                      <td className="px-3 py-2 text-right">
                        {fmtPct(q.recall)} / {fmtPct(b?.recall)}
                      </td>
                      <td className="px-3 py-2 text-right">
                        {fmtPct(q.precision)} / {fmtPct(b?.precision)}
                      </td>
                      <td className="px-3 py-2 text-right">
                        {fmtPct(q.coverage)} / {fmtPct(b?.coverage)}
                      </td>
                      <td className="px-3 py-2 text-right">
                        {fmtPct(q.auto_route_precision)} / {fmtPct(b?.auto_route_precision)}
                      </td>
                      <td className="px-3 py-2 text-right">
                        {fmtNum(q.expected_cost, 2)} / {fmtNum(b?.expected_cost, 2)}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </section>
      ) : null}
    </div>
  );
}
