import * as m from "motion/react-m";
import { humanizeIntent, humanizeQueue } from "@/lib/humanize";
import { cn } from "@/lib/utils";
import type { CompareResponse, PolicyConfig, QueueMap, RoutingAction } from "@/lib/types";

export interface CompareDiffStripProps {
  compare: CompareResponse;
  policy?: PolicyConfig | null;
  queueMap?: QueueMap | null;
}

function verdictLabel(action: RoutingAction): string {
  if (action === "AUTO_ROUTE") return "Auto-Route";
  if (action === "AGENT_ASSIST") return "Agent Assist";
  return "Human Escalate";
}

function actionBadgeClass(action: RoutingAction): string {
  if (action === "AUTO_ROUTE") {
    return "border-[var(--verdict-auto-border)] bg-[var(--verdict-auto-bg)] text-[var(--verdict-auto-fg)]";
  }
  if (action === "AGENT_ASSIST") {
    return "border-[var(--verdict-assist-border)] bg-[var(--verdict-assist-bg)] text-[var(--verdict-assist-fg)]";
  }
  return "border-[var(--verdict-escalate-border)] bg-[var(--verdict-escalate-bg)] text-[var(--verdict-escalate-fg)]";
}

function divergedStripe(action: RoutingAction): string {
  if (action === "AUTO_ROUTE") return "border-l-[3px] border-l-[var(--verdict-auto-border)]";
  if (action === "AGENT_ASSIST") return "border-l-[3px] border-l-[var(--verdict-assist-border)]";
  return "border-l-[3px] border-l-[var(--verdict-escalate-border)]";
}

/**
 * Symmetric Compare Baseline diff featuring:
 * - Divergence / Safety Catch banner
 * - Locked-height 2-column comparison (Tuned vs. Rung 0 raw softmax)
 * - Dual-Marker Shared Confidence Rail (hollow diamond = Rung 0, solid square = Tuned)
 */
export function CompareDiffStrip({
  compare,
  policy,
  queueMap,
}: CompareDiffStripProps) {
  const { baseline, tuned } = compare;
  const actionChanged = baseline.action !== tuned.action;
  const intentChanged = baseline.predicted_intent !== tuned.predicted_intent;
  const confDelta = (tuned.confidence - baseline.confidence) * 100;
  const tierFloor = policy?.tier_thresholds[tuned.risk_tier]?.auto_min_p1 ?? null;
  const floorPct = tierFloor != null ? tierFloor * 100 : null;

  const isSafetyCatch =
    baseline.action === "AUTO_ROUTE" && tuned.action !== "AUTO_ROUTE";
  const tunedClearedFloor = tierFloor != null && tuned.confidence >= tierFloor;
  const tierLabel = `${tuned.risk_tier.charAt(0)}${tuned.risk_tier.slice(1).toLowerCase()}-risk`;
  const shiftNote =
    baseline.action !== "AUTO_ROUTE" && tuned.action === "AUTO_ROUTE" && tunedClearedFloor
      ? ` (tuned ${(tuned.confidence * 100).toFixed(1)}% cleared ${(tierFloor * 100).toFixed(0)}% ${tierLabel} floor)`
      : "";

  // Match frozen docs/CONTRACTS.md §1 and docs/EVALUATION.md baseline terminology.
  const bannerTitle = isSafetyCatch
    ? tuned.signals.oos_flagged
      ? "Safety Catch: Calibrated IntentFit prevented an uncalibrated Auto-Route via Gate 1 (OOD)."
      : tuned.signals.cross_queue_conflict
        ? "Safety Catch: Calibrated IntentFit prevented an uncalibrated Auto-Route via Gate 2 (Queue Conflict)."
        : "Safety Catch: Calibrated IntentFit held an uncalibrated Auto-Route at Gate 3 (Tier Floor)."
    : actionChanged
      ? `Decision Shift: ${verdictLabel(baseline.action)} -> ${verdictLabel(tuned.action)}${shiftNote}`
      : "Verdicts Match · Calibration Shift";

  return (
    <m.section
      key={`${tuned.request_id}-${baseline.action}-${tuned.action}`}
      aria-label="Baseline versus tuned calibration comparison"
      initial={{ opacity: 0, y: 4 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.16, ease: [0.22, 1, 0.36, 1] }}
      className="flex flex-col gap-3 rounded-[2px] border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-3"
    >
      {/* Divergence Banner */}
      <div
        className={cn(
          "rounded-[2px] border px-3 py-2 text-xs font-medium",
          isSafetyCatch
            ? "border-[var(--verdict-escalate-border)] bg-[var(--verdict-escalate-bg)] text-[var(--verdict-escalate-fg)]"
            : actionChanged
              ? "border-[var(--verdict-assist-border)] bg-[var(--verdict-assist-bg)] text-[var(--verdict-assist-fg)]"
              : "border-[var(--border-subtle)] bg-[var(--bg-subtle)] text-[var(--ink-primary)]",
        )}
      >
        {bannerTitle}
      </div>

      {/* Dual-Marker Shared Confidence Rail */}
      <div className="flex flex-col gap-1.5 rounded-[2px] border border-[var(--border-subtle)] bg-[var(--bg-canvas)] p-2.5">
        <div className="flex flex-wrap items-baseline justify-between gap-2 text-xs">
          <span className="font-medium text-[var(--ink-primary)]">
            Shared Confidence Rail
          </span>
          <span className="font-mono-code text-[11px] tabular-nums text-[var(--ink-secondary)]">
            {`Delta (Tuned - Rung 0): ${confDelta >= 0 ? "+" : ""}${confDelta.toFixed(1)}%`}
            {floorPct != null ? ` · ${tuned.risk_tier} floor ${floorPct.toFixed(0)}%` : ""}
          </span>
        </div>

        <div className="relative my-1 h-7 w-full rounded-[2px] border border-[var(--border-subtle)] bg-[var(--bg-surface)]">
          {/* Tier p_auto floor hairline */}
          {floorPct != null ? (
            <div
              aria-hidden="true"
              className="absolute inset-y-0 w-[2px] -translate-x-1/2 bg-[var(--ink-primary)]"
              style={{ left: `${floorPct}%` }}
            />
          ) : null}

          {/* Connector line between Rung 0 and Tuned */}
          <div
            aria-hidden="true"
            className="absolute top-1/2 h-[2px] -translate-y-1/2 bg-[var(--border-control)]"
            style={{
              left: `${Math.min(baseline.confidence, tuned.confidence) * 100}%`,
              width: `${Math.abs(tuned.confidence - baseline.confidence) * 100}%`,
            }}
          />

          {/* Hollow diamond: Vanilla fine-tune (Rung 0) */}
          <div
            aria-hidden="true"
            title={`Rung 0 raw softmax: ${(baseline.confidence * 100).toFixed(1)}%`}
            className="absolute top-1/2 h-3 w-3 -translate-x-1/2 -translate-y-1/2 rotate-45 border-2 border-[var(--ink-primary)] bg-[var(--bg-surface)]"
            style={{ left: `${baseline.confidence * 100}%` }}
          />

          {/* Solid square: Tuned calibrated */}
          <div
            aria-hidden="true"
            title={`Tuned calibrated: ${(tuned.confidence * 100).toFixed(1)}%`}
            className="absolute top-1/2 h-3 w-3 -translate-x-1/2 -translate-y-1/2 bg-[var(--ink-primary)]"
            style={{ left: `${tuned.confidence * 100}%` }}
          />
        </div>

        <div className="flex flex-wrap items-center gap-4 font-mono-code text-[10px] text-[var(--ink-muted)]">
          <span className="inline-flex items-center gap-1.5">
            <span className="inline-block h-2 w-2 rotate-45 border border-[var(--ink-primary)] bg-[var(--bg-surface)]" />
            {`Rung 0: ${(baseline.confidence * 100).toFixed(1)}%`}
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="inline-block h-2 w-2 bg-[var(--ink-primary)]" />
            {`Tuned: ${(tuned.confidence * 100).toFixed(1)}%`}
          </span>
        </div>
      </div>

      {/* Symmetric 2-column diff */}
      <div className="grid grid-cols-1 gap-px border border-[var(--border-subtle)] bg-[var(--border-subtle)] sm:grid-cols-2">
        {/* Left: Tuned */}
        <div className="flex flex-col divide-y divide-[var(--border-subtle)] bg-[var(--bg-surface)]">
          <div className="flex min-h-[44px] flex-col justify-center px-3 py-2">
            <span className="text-xs font-semibold text-[var(--ink-primary)]">
              Tuned (calibrated, T fit on OOF)
            </span>
            <span className="font-mono-code text-[10px] text-[var(--ink-muted)]">
              calibrated (T fit on OOF)
            </span>
          </div>
          <div
            className={cn(
              "flex min-h-[44px] items-center justify-between gap-2 px-3 py-2",
              actionChanged && divergedStripe(tuned.action),
            )}
          >
            <span className="text-[11px] text-[var(--ink-muted)]">Verdict</span>
            <span
              className={cn(
                "rounded-[2px] border px-2 py-0.5 font-mono-code text-[11px] font-semibold",
                actionBadgeClass(tuned.action),
              )}
            >
              {verdictLabel(tuned.action)}
            </span>
          </div>
          <div
            className={cn(
              "flex min-h-[48px] flex-col justify-center px-3 py-2",
              intentChanged && "border-l-[3px] border-l-[var(--ink-primary)]",
            )}
          >
            <span className="text-[11px] text-[var(--ink-muted)]">Intent</span>
            <span className="text-xs font-medium text-[var(--ink-primary)]">
              {humanizeIntent(tuned.predicted_intent)}
            </span>
          </div>
          <div className="flex min-h-[44px] items-center justify-between gap-2 px-3 py-2">
            <span className="text-[11px] text-[var(--ink-muted)]">Queue</span>
            <span className="text-xs text-[var(--ink-primary)]">
              {humanizeQueue(tuned.queue.id, queueMap)}
            </span>
          </div>
          <div className="flex min-h-[44px] items-center justify-between gap-2 px-3 py-2 font-mono-code text-xs tabular-nums">
            <span className="text-[11px] text-[var(--ink-muted)]">Confidence / Entropy</span>
            <span className="text-[var(--ink-primary)]">
              {`${(tuned.confidence * 100).toFixed(1)}% · ${tuned.signals.entropy_norm.toFixed(2)}`}
            </span>
          </div>
        </div>

        {/* Right: Vanilla fine-tune (Rung 0) */}
        <div className="flex flex-col divide-y divide-[var(--border-subtle)] bg-[var(--bg-surface)]">
          <div className="flex min-h-[44px] flex-col justify-center px-3 py-2">
            <span className="text-xs font-semibold text-[var(--ink-primary)]">
              Vanilla fine-tune (Rung 0, raw softmax)
            </span>
            <span className="font-mono-code text-[10px] text-[var(--ink-muted)]">
              raw softmax (uncalibrated)
            </span>
          </div>
          <div
            className={cn(
              "flex min-h-[44px] items-center justify-between gap-2 px-3 py-2",
              actionChanged && divergedStripe(baseline.action),
            )}
          >
            <span className="text-[11px] text-[var(--ink-muted)]">Verdict</span>
            <span
              className={cn(
                "rounded-[2px] border px-2 py-0.5 font-mono-code text-[11px] font-semibold",
                actionBadgeClass(baseline.action),
              )}
            >
              {verdictLabel(baseline.action)}
            </span>
          </div>
          <div
            className={cn(
              "flex min-h-[48px] flex-col justify-center px-3 py-2",
              intentChanged && "border-l-[3px] border-l-[var(--ink-primary)]",
            )}
          >
            <span className="text-[11px] text-[var(--ink-muted)]">Intent</span>
            <span className="text-xs font-medium text-[var(--ink-primary)]">
              {humanizeIntent(baseline.predicted_intent)}
            </span>
          </div>
          <div className="flex min-h-[44px] items-center justify-between gap-2 px-3 py-2">
            <span className="text-[11px] text-[var(--ink-muted)]">Queue</span>
            <span className="text-xs text-[var(--ink-primary)]">
              {humanizeQueue(baseline.queue.id, queueMap)}
            </span>
          </div>
          <div className="flex min-h-[44px] items-center justify-between gap-2 px-3 py-2 font-mono-code text-xs tabular-nums">
            <span className="text-[11px] text-[var(--ink-muted)]">Confidence / Entropy</span>
            <span className="text-[var(--ink-primary)]">
              {`${(baseline.confidence * 100).toFixed(1)}% · ${baseline.signals.entropy_norm.toFixed(2)}`}
            </span>
          </div>
        </div>
      </div>
    </m.section>
  );
}
