import { AlertTriangle, CheckCircle2, ShieldAlert } from "lucide-react";
import * as m from "motion/react-m";
import { TelemetryNumber } from "@/components/TelemetryNumber";
import { cn } from "@/lib/utils";
import type { RouteResponse } from "@/lib/types";

export interface ProbabilityLedgerProps {
  response: RouteResponse;
}

export function ProbabilityLedger({ response }: ProbabilityLedgerProps) {
  const { top3, signals, reason_codes } = response;

  return (
    <section
      aria-label="Top-3 intent probabilities and telemetry ledger"
      className="grid min-w-0 rounded-[var(--radius-xs)] border border-[var(--border-hairline)] bg-[var(--bg-surface)] md:grid-cols-[60%_40%]"
    >
      <div className="flex min-w-0 flex-col gap-2.5 border-b border-[var(--border-hairline)] p-3 md:border-r md:border-b-0">
        <h2 className="text-xs font-semibold uppercase tracking-wide text-[var(--ink-secondary)]">
          Top-3 Calibrated Intents
        </h2>
        <ol className="flex flex-col gap-2.5">
          {top3.map((item, idx) => (
            <li key={`${item.intent}-${idx}`} className="flex flex-col gap-1">
              <div className="flex flex-wrap items-baseline justify-between gap-x-2 gap-y-0.5">
                <div className="flex min-w-0 items-baseline gap-2">
                  <span className="font-mono-code text-[12px] text-[var(--ink-muted)]">
                    {`#${idx + 1}`}
                  </span>
                  <span className="font-mono-code text-[12px] font-medium text-[var(--ink-primary)] truncate">
                    {item.intent}
                  </span>
                </div>
                <div className="flex shrink-0 flex-wrap items-center gap-1.5">
                  <span className="font-mono-code text-[12px] text-[var(--ink-muted)]">
                    {item.queue_id}
                  </span>
                  <span className="rounded-[var(--radius-xs)] border border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-1 font-mono-code text-[12px] text-[var(--ink-secondary)]">
                    {item.risk_tier}
                  </span>
                  <TelemetryNumber
                    value={item.probability * 100}
                    format={{ minimumFractionDigits: 1, maximumFractionDigits: 1 }}
                    suffix="%"
                    className="text-[12px] font-semibold text-[var(--ink-primary)]"
                  />
                </div>
              </div>
              <div className="h-1.5 w-full overflow-hidden rounded-[var(--radius-xs)] bg-[var(--bg-subtle)]">
                <m.div
                  aria-hidden="true"
                  style={{ originX: 0 }}
                  initial={{ scaleX: 0 }}
                  animate={{ scaleX: Math.max(0, Math.min(1, item.probability)) }}
                  transition={{
                    type: "spring",
                    stiffness: 360,
                    damping: 34,
                  }}
                  className={
                    idx === 0
                      ? "h-full w-full bg-[var(--ink-primary)]"
                      : "h-full w-full bg-[var(--border-control)]"
                  }
                />
              </div>
            </li>
          ))}
        </ol>
      </div>

      <div className="flex min-w-0 flex-col gap-2 p-3">
        <h2 className="text-xs font-semibold uppercase tracking-wide text-[var(--ink-secondary)]">
          Signal Telemetry
        </h2>
        <dl className="flex flex-col divide-y divide-[var(--border-hairline)] text-[12px]">
          <div className="flex items-baseline justify-between gap-2 py-1.5">
            <dt className="text-[var(--ink-secondary)]">Top-1 Margin</dt>
            <dd className="font-mono-code text-right font-medium text-[var(--ink-primary)]">
              <TelemetryNumber
                value={signals.margin}
                format={{ minimumFractionDigits: 3, maximumFractionDigits: 3 }}
              />
            </dd>
          </div>
          <div className="flex items-baseline justify-between gap-2 py-1.5">
            <dt className="text-[var(--ink-secondary)]">Norm. Entropy</dt>
            <dd className="font-mono-code text-right font-medium text-[var(--ink-primary)]">
              <TelemetryNumber
                value={signals.entropy_norm}
                format={{ minimumFractionDigits: 3, maximumFractionDigits: 3 }}
              />
            </dd>
          </div>
          <div className="flex items-baseline justify-between gap-2 py-1.5">
            <dt className="text-[var(--ink-secondary)]">Raw Energy</dt>
            <dd className="font-mono-code text-right font-medium text-[var(--ink-primary)]">
              <TelemetryNumber
                value={signals.energy_score}
                format={{ minimumFractionDigits: 2, maximumFractionDigits: 2 }}
              />
            </dd>
          </div>
          <div className="flex flex-wrap items-center gap-1.5 py-1.5">
            <span
              className={cn(
                "inline-flex items-center gap-1 rounded-[var(--radius-xs)] border px-1.5 py-0.5 font-mono-code text-[12px]",
                signals.oos_flagged
                  ? "border-[var(--verdict-escalate-border)] bg-[var(--verdict-escalate-bg)] text-[var(--verdict-escalate-fg)]"
                  : "border-[var(--border-hairline)] bg-[var(--bg-subtle)] text-[var(--ink-secondary)]",
              )}
            >
              {signals.oos_flagged ? (
                <ShieldAlert className="h-3 w-3 shrink-0" aria-hidden="true" />
              ) : (
                <CheckCircle2 className="h-3 w-3 shrink-0" aria-hidden="true" />
              )}
              <span>{`OOS: ${signals.oos_flagged ? "flagged" : "clear"}`}</span>
            </span>
            <span
              className={cn(
                "inline-flex items-center gap-1 rounded-[var(--radius-xs)] border px-1.5 py-0.5 font-mono-code text-[12px]",
                signals.cross_queue_conflict
                  ? "border-[var(--verdict-assist-border)] bg-[var(--verdict-assist-bg)] text-[var(--verdict-assist-fg)]"
                  : "border-[var(--border-hairline)] bg-[var(--bg-subtle)] text-[var(--ink-secondary)]",
              )}
            >
              {signals.cross_queue_conflict ? (
                <AlertTriangle className="h-3 w-3 shrink-0" aria-hidden="true" />
              ) : (
                <CheckCircle2 className="h-3 w-3 shrink-0" aria-hidden="true" />
              )}
              <span>{`Cross-queue: ${signals.cross_queue_conflict ? "conflict" : "clear"}`}</span>
            </span>
          </div>
          <div className="flex flex-col gap-1 py-1.5">
            <dt className="text-[var(--ink-secondary)]">Reason Codes</dt>
            <dd className="flex flex-wrap gap-1">
              {reason_codes.map((code) => (
                <span
                  key={code}
                  className="rounded-[var(--radius-xs)] border border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-1.5 py-0.5 font-mono-code text-[12px] text-[var(--ink-primary)] break-all"
                >
                  {code}
                </span>
              ))}
            </dd>
          </div>
        </dl>
      </div>
    </section>
  );
}
