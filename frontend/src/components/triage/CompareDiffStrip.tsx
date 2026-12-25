import { ArrowRight } from "lucide-react";
import { AnimatePresence } from "motion/react";
import * as m from "motion/react-m";
import { cn } from "@/lib/utils";
import type { CompareResponse, RoutingAction } from "@/lib/types";

export interface CompareDiffStripProps {
  compare: CompareResponse;
}

function actionClass(action: RoutingAction): string {
  if (action === "AUTO_ROUTE") {
    return "border-[var(--verdict-auto-border)] bg-[var(--verdict-auto-bg)] text-[var(--verdict-auto-fg)]";
  }
  if (action === "AGENT_ASSIST") {
    return "border-[var(--verdict-assist-border)] bg-[var(--verdict-assist-bg)] text-[var(--verdict-assist-fg)]";
  }
  return "border-[var(--verdict-escalate-border)] bg-[var(--verdict-escalate-bg)] text-[var(--verdict-escalate-fg)]";
}

function formatDelta(val: number, suffix = ""): string {
  const sign = val >= 0 ? "+" : "";
  return `${sign}${val.toFixed(suffix === "%" ? 1 : 3)}${suffix}`;
}

export function CompareDiffStrip({ compare }: CompareDiffStripProps) {
  const { baseline, tuned, delta_flags } = compare;
  const entropyDelta = tuned.signals.entropy_norm - baseline.signals.entropy_norm;
  const actionChanged = baseline.action !== tuned.action;

  return (
    <AnimatePresence mode="wait">
      <m.section
        key={`${tuned.request_id}-${baseline.action}-${tuned.action}`}
        aria-label="Baseline versus tuned calibration comparison"
        initial={{ opacity: 0, y: 4 }}
        animate={{ opacity: 1, y: 0 }}
        exit={{ opacity: 0, y: -4 }}
        transition={{ duration: 0.16, ease: [0.22, 1, 0.36, 1] }}
        className="min-w-0 overflow-hidden rounded-[var(--radius-xs)] border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-3"
      >
        <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
          <h2 className="text-xs font-semibold uppercase tracking-wide text-[var(--ink-secondary)]">
            Compare · Baseline (Rung 0) vs. Calibrated Tuned
          </h2>
          {actionChanged ? (
            <span className="inline-flex items-center gap-1 rounded-[var(--radius-xs)] border border-[var(--border-control)] bg-[var(--bg-subtle)] px-2 py-0.5 font-mono-code text-[12px] font-medium text-[var(--ink-primary)]">
              <span>{baseline.action}</span>
              <ArrowRight className="h-3 w-3 shrink-0" aria-hidden="true" />
              <span>{tuned.action}</span>
            </span>
          ) : (
            <span className="font-mono-code text-[12px] text-[var(--ink-muted)]">
              {delta_flags.length > 0 ? delta_flags.join(" · ") : "No decision change"}
            </span>
          )}
        </div>

        <div className="overflow-x-auto">
          <table className="w-full border-collapse text-left text-[12px]">
            <thead>
              <tr className="border-b border-[var(--border-hairline)] text-[var(--ink-muted)]">
                <th className="py-1.5 pr-3 font-medium">Model</th>
                <th className="py-1.5 pr-3 font-medium">Verdict</th>
                <th className="py-1.5 pr-3 font-medium">Predicted Intent</th>
                <th className="py-1.5 pr-3 text-right font-medium">Score (basis)</th>
                <th className="py-1.5 text-right font-medium">Entropy</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[var(--border-hairline)]">
              <tr>
                <td className="py-2 pr-3 font-mono-code text-[var(--ink-secondary)] whitespace-nowrap">
                  Vanilla Baseline (Rung 0)
                </td>
                <td className="py-2 pr-3">
                  <span
                    className={cn(
                      "inline-flex rounded-[var(--radius-xs)] border px-1.5 py-0.5 font-mono-code font-medium whitespace-nowrap",
                      actionClass(baseline.action),
                    )}
                  >
                    {baseline.action}
                  </span>
                </td>
                <td className="py-2 pr-3 font-mono-code text-[var(--ink-primary)]">
                  {baseline.predicted_intent}
                </td>
                <td className="py-2 pr-3 text-right font-mono-code tabular-nums text-[var(--ink-primary)] whitespace-nowrap">
                  <span>{`${(baseline.confidence * 100).toFixed(1)}%`}</span>
                  <span className="block text-[11px] text-[var(--ink-muted)]">
                    raw softmax (uncalibrated)
                  </span>
                </td>
                <td className="py-2 text-right font-mono-code tabular-nums text-[var(--ink-primary)] whitespace-nowrap">
                  {baseline.signals.entropy_norm.toFixed(3)}
                </td>
              </tr>
              <tr>
                <td className="py-2 pr-3 font-mono-code font-medium text-[var(--ink-primary)] whitespace-nowrap">
                  Tuned (calibrated, T fit on OOF)
                </td>
                <td className="py-2 pr-3">
                  <span
                    className={cn(
                      "inline-flex rounded-[var(--radius-xs)] border px-1.5 py-0.5 font-mono-code font-medium whitespace-nowrap",
                      actionClass(tuned.action),
                    )}
                  >
                    {tuned.action}
                  </span>
                </td>
                <td className="py-2 pr-3 font-mono-code text-[var(--ink-primary)]">
                  {tuned.predicted_intent}
                </td>
                <td className="py-2 pr-3 text-right font-mono-code tabular-nums text-[var(--ink-primary)] whitespace-nowrap">
                  <span>{`${(tuned.confidence * 100).toFixed(1)}%`}</span>
                  <span className="block text-[11px] text-[var(--ink-muted)]">
                    calibrated (T fit on OOF)
                  </span>
                </td>
                <td className="py-2 text-right font-mono-code tabular-nums text-[var(--ink-primary)] whitespace-nowrap">
                  {`${tuned.signals.entropy_norm.toFixed(3)} `}
                  <span className="text-[var(--ink-muted)]">
                    {`(${formatDelta(entropyDelta)})`}
                  </span>
                </td>
              </tr>
            </tbody>
          </table>
        </div>
      </m.section>
    </AnimatePresence>
  );
}
