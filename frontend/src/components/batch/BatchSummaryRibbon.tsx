import * as m from "motion/react-m";
import { TelemetryNumber } from "@/components/TelemetryNumber";
import type { BatchRouteSummary } from "@/lib/types";

export interface BatchSummaryRibbonProps {
  summary: BatchRouteSummary;
  elapsedMs: number | null;
}

export function BatchSummaryRibbon({
  summary,
  elapsedMs,
}: BatchSummaryRibbonProps) {
  const okDenom = Math.max(1, summary.ok);
  const autoCount = summary.actions.AUTO_ROUTE;
  const assistCount = summary.actions.AGENT_ASSIST;
  const escalateCount = summary.actions.HUMAN_ESCALATE;

  const autoRatio = autoCount / okDenom;
  const assistRatio = assistCount / okDenom;
  const escalateRatio = escalateCount / okDenom;

  return (
    <section
      aria-label="Batch routing summary"
      className="border border-[var(--border-hairline)] bg-[var(--bg-surface)]"
    >
      <div className="grid grid-cols-2 divide-x divide-y divide-[var(--border-hairline)] md:grid-cols-4 md:divide-y-0">
        <div className="flex flex-col gap-1 p-4">
          <span className="text-xs font-medium uppercase tracking-wide text-[var(--ink-muted)]">
            Total Processed
          </span>
          <div className="flex items-baseline gap-2">
            <TelemetryNumber
              value={summary.n}
              className="text-2xl font-semibold text-[var(--ink-primary)]"
            />
            {summary.errors > 0 ? (
              <span className="font-mono-code text-xs tabular-nums text-[var(--ink-secondary)]">
                ({summary.errors} err)
              </span>
            ) : null}
          </div>
          <span className="font-mono-code text-xs tabular-nums text-[var(--ink-secondary)]">
            {elapsedMs !== null
              ? `${(elapsedMs / 1000).toFixed(2)}s wall time`
              : `${summary.ok} routed`}
          </span>
        </div>

        <div className="flex flex-col gap-1 p-4">
          <span className="flex items-center gap-1.5 text-xs font-medium uppercase tracking-wide text-[var(--verdict-auto-fg)]">
            <span
              aria-hidden="true"
              className="inline-block h-2 w-2 rounded-[1px] bg-[var(--verdict-auto-border)]"
            />
            AUTO_ROUTE
          </span>
          <TelemetryNumber
            value={autoCount}
            className="text-2xl font-semibold text-[var(--ink-primary)]"
          />
          <span className="font-mono-code text-xs tabular-nums text-[var(--ink-secondary)]">
            {(autoRatio * 100).toFixed(1)}% of routed
          </span>
        </div>

        <div className="flex flex-col gap-1 p-4">
          <span className="flex items-center gap-1.5 text-xs font-medium uppercase tracking-wide text-[var(--verdict-assist-fg)]">
            <span
              aria-hidden="true"
              className="inline-block h-2 w-2 rounded-[1px] bg-[var(--verdict-assist-border)]"
            />
            AGENT_ASSIST
          </span>
          <TelemetryNumber
            value={assistCount}
            className="text-2xl font-semibold text-[var(--ink-primary)]"
          />
          <span className="font-mono-code text-xs tabular-nums text-[var(--ink-secondary)]">
            {(assistRatio * 100).toFixed(1)}% of routed
          </span>
        </div>

        <div className="flex flex-col gap-1 p-4">
          <span className="flex items-center gap-1.5 text-xs font-medium uppercase tracking-wide text-[var(--verdict-escalate-fg)]">
            <span
              aria-hidden="true"
              className="inline-block h-2 w-2 rounded-[1px] bg-[var(--verdict-escalate-border)]"
            />
            HUMAN_ESCALATE
          </span>
          <TelemetryNumber
            value={escalateCount}
            className="text-2xl font-semibold text-[var(--ink-primary)]"
          />
          <span className="font-mono-code text-xs tabular-nums text-[var(--ink-secondary)]">
            {(escalateRatio * 100).toFixed(1)}% of routed
          </span>
        </div>
      </div>

      <div
        className="flex h-2 w-full overflow-hidden border-t border-[var(--border-hairline)] bg-[var(--bg-subtle)]"
        aria-hidden="true"
      >
        {autoCount > 0 ? (
          <m.div
            initial={{ scaleX: 0 }}
            animate={{ scaleX: 1 }}
            transition={{ duration: 0.35, ease: [0.22, 1, 0.36, 1] }}
            className="h-full origin-left bg-[var(--verdict-auto-border)]"
            style={{ flexGrow: autoCount }}
          />
        ) : null}
        {assistCount > 0 ? (
          <m.div
            initial={{ scaleX: 0 }}
            animate={{ scaleX: 1 }}
            transition={{ duration: 0.35, ease: [0.22, 1, 0.36, 1] }}
            className="h-full origin-left bg-[var(--verdict-assist-border)]"
            style={{ flexGrow: assistCount }}
          />
        ) : null}
        {escalateCount > 0 ? (
          <m.div
            initial={{ scaleX: 0 }}
            animate={{ scaleX: 1 }}
            transition={{ duration: 0.35, ease: [0.22, 1, 0.36, 1] }}
            className="h-full origin-left bg-[var(--verdict-escalate-border)]"
            style={{ flexGrow: escalateCount }}
          />
        ) : null}
      </div>

      <div className="flex flex-wrap items-center justify-between gap-x-6 gap-y-2 border-t border-[var(--border-hairline)] bg-[var(--bg-surface)] px-4 py-2.5 text-xs">
        <div className="flex flex-wrap items-center gap-2" aria-label="Risk tier counts">
          <span className="font-medium uppercase tracking-wide text-[var(--ink-muted)]">
            Tiers
          </span>
          {(["HIGH", "MEDIUM", "LOW"] as const).map((tier) => (
            <span
              key={tier}
              className="inline-flex items-center gap-1.5 rounded-[2px] border border-[var(--border-hairline)] bg-[var(--bg-canvas)] px-2 py-0.5 font-mono-code text-[11px] tabular-nums text-[var(--ink-primary)]"
            >
              <span className="text-[var(--ink-secondary)]">{tier}</span>
              <strong>{summary.tiers[tier]}</strong>
            </span>
          ))}
        </div>
        <div className="flex flex-wrap items-center gap-2" aria-label="Queue counts">
          <span className="font-medium uppercase tracking-wide text-[var(--ink-muted)]">
            Queues
          </span>
          {Object.keys(summary.queues)
            .sort()
            .map((queueId) => (
              <span
                key={queueId}
                className="inline-flex items-center gap-1.5 rounded-[2px] border border-[var(--border-hairline)] bg-[var(--bg-canvas)] px-2 py-0.5 font-mono-code text-[11px] tabular-nums text-[var(--ink-primary)]"
              >
                <span className="text-[var(--ink-secondary)]">{queueId}</span>
                <strong>{summary.queues[queueId]}</strong>
              </span>
            ))}
        </div>
      </div>

      {summary.scored ? (
        <div className="flex flex-wrap items-center gap-x-6 gap-y-2 border-t border-[var(--border-hairline)] bg-[var(--bg-canvas)] px-4 py-2.5 text-xs">
          <span className="font-medium uppercase tracking-wide text-[var(--ink-muted)]">
            Scored Metrics (valid labels)
          </span>
          <span className="text-[var(--ink-secondary)]">
            Top-1{" "}
            <strong className="font-mono-code tabular-nums text-[var(--ink-primary)]">
              {(summary.scored.accuracy_top1 * 100).toFixed(1)}%
            </strong>
          </span>
          <span className="text-[var(--ink-secondary)]">
            Top-3{" "}
            <strong className="font-mono-code tabular-nums text-[var(--ink-primary)]">
              {(summary.scored.accuracy_top3 * 100).toFixed(1)}%
            </strong>
          </span>
          <span className="text-[var(--ink-secondary)]">
            Macro-F1{" "}
            <strong className="font-mono-code tabular-nums text-[var(--ink-primary)]">
              {summary.scored.macro_f1.toFixed(3)}
            </strong>
          </span>
          <span className="text-[var(--ink-secondary)]">
            Weighted-F1{" "}
            <strong className="font-mono-code tabular-nums text-[var(--ink-primary)]">
              {summary.scored.weighted_f1.toFixed(3)}
            </strong>
          </span>
          <span className="text-[var(--ink-secondary)]">
            ECE-15{" "}
            <strong className="font-mono-code tabular-nums text-[var(--ink-primary)]">
              {summary.scored.ece15.toFixed(4)}
            </strong>
          </span>
        </div>
      ) : null}
    </section>
  );
}
