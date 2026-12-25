import { cn } from "@/lib/utils";
import type { PolicyConfig, RouteResponse } from "@/lib/types";

export interface BulletSignalRailProps {
  response: RouteResponse;
  policy?: PolicyConfig | null;
}

interface MeterSpec {
  id: string;
  label: string;
  polarity: "Higher = Safer" | "Lower = Safer" | "Lower = In-Scope";
  value: number;
  threshold: number | null;
  min: number;
  max: number;
  unit: string;
  decimals: number;
  kind: "bar" | "tick";
  breached: boolean;
  isDeciding: boolean;
  deltaText: string | null;
}

function clampPct(value: number, min: number, max: number): number {
  if (max <= min) return 0;
  return Math.max(0, Math.min(100, ((value - min) / (max - min)) * 100));
}

/**
 * Stephen Few monochrome bullet meters for the 4 routing signals.
 * Semantic color is applied strictly to the gate-deciding signal marker.
 */
export function BulletSignalRail({ response, policy }: BulletSignalRailProps) {
  const { signals, action, risk_tier: riskTier } = response;
  const tierCfg = policy?.tier_thresholds[riskTier];
  const energyThr = policy?.oos_guardrail.energy_threshold ?? null;

  // Auto-expanding Energy domain (minimum [-14, 0])
  const energyMin = Math.min(-14, Math.floor(Math.min(signals.energy_score, energyThr ?? -14) - 1));
  const energyMax = Math.max(0, Math.ceil(Math.max(signals.energy_score, energyThr ?? 0) + 0.5));

  const p1Floor = tierCfg?.auto_min_p1 ?? null;
  const assistFloor = tierCfg?.assist_min_p1 ?? null;
  const marginFloor = tierCfg?.auto_min_margin ?? null;
  const conflictWindow = policy?.cross_queue_check.max_margin_for_dual_intent_flag ?? null;
  const entropyMax = tierCfg?.auto_max_entropy ?? null;

  const p1Breached = p1Floor != null && signals.p1 < p1Floor;
  const p1BelowAssist = assistFloor != null && signals.p1 < assistFloor;
  const marginBreached = marginFloor != null && signals.margin < marginFloor;
  const entropyBreached = entropyMax != null && signals.entropy_norm > entropyMax;
  const energyBreached = signals.oos_flagged;
  const conflictP1Decider =
    signals.cross_queue_conflict && !energyBreached && p1BelowAssist && riskTier !== "HIGH";

  // Determine which single signal decided the active verdict (only breached/alert verdicts color a rail)
  let decidingId: string | null = null;
  if (energyBreached) decidingId = "energy";
  else if (conflictP1Decider) decidingId = "p1";
  else if (signals.cross_queue_conflict) decidingId = "margin";
  else if (p1Breached) decidingId = "p1";
  else if (marginBreached) decidingId = "margin";
  else if (entropyBreached) decidingId = "entropy";

  const activeP1Floor = conflictP1Decider ? assistFloor : p1Floor;
  const activeMarginThr = signals.cross_queue_conflict && conflictWindow != null
    ? conflictWindow
    : marginFloor;

  const meters: MeterSpec[] = [
    {
      id: "p1",
      label: "Confidence (p1)",
      polarity: "Higher = Safer",
      value: signals.p1 * 100,
      threshold: activeP1Floor != null ? activeP1Floor * 100 : null,
      min: 0,
      max: 100,
      unit: "%",
      decimals: 1,
      kind: "bar",
      breached: conflictP1Decider ? p1BelowAssist : p1Breached,
      isDeciding: decidingId === "p1",
      deltaText:
        activeP1Floor != null
          ? (() => {
              const diff = (signals.p1 - activeP1Floor) * 100;
              return diff >= 0
                ? `Safe by +${diff.toFixed(1)}%`
                : `Below by ${diff.toFixed(1)}%`;
            })()
          : null,
    },
    {
      id: "margin",
      label: "Top-1 Margin",
      polarity: "Higher = Safer",
      value: signals.margin,
      threshold: activeMarginThr,
      min: 0,
      max: 1,
      unit: "",
      decimals: 2,
      kind: "bar",
      breached: signals.cross_queue_conflict
        ? conflictWindow != null
          ? signals.margin <= conflictWindow
          : true
        : marginBreached,
      isDeciding: decidingId === "margin",
      deltaText:
        signals.cross_queue_conflict && conflictWindow != null
          ? `Conflict <= ${conflictWindow.toFixed(2)}`
          : marginFloor != null
            ? (() => {
                const diff = signals.margin - marginFloor;
                return diff >= 0
                  ? `Safe by +${diff.toFixed(2)}`
                  : `Below by ${diff.toFixed(2)}`;
              })()
            : null,
    },
    {
      id: "energy",
      label: "Raw Energy (E)",
      polarity: "Lower = In-Scope",
      value: signals.energy_score,
      threshold: energyThr,
      min: energyMin,
      max: energyMax,
      unit: "",
      decimals: 2,
      kind: "tick",
      breached: energyBreached,
      isDeciding: decidingId === "energy",
      deltaText:
        energyThr != null
          ? (() => {
              const diff = signals.energy_score - energyThr;
              return diff <= 0
                ? `Safe by ${diff.toFixed(2)}`
                : `Breached +${diff.toFixed(2)}`;
            })()
          : null,
    },
    {
      id: "entropy",
      label: "Norm. Entropy",
      polarity: "Lower = Safer",
      value: signals.entropy_norm,
      threshold: entropyMax,
      min: 0,
      max: 1,
      unit: "",
      decimals: 2,
      kind: "bar",
      breached: entropyBreached,
      isDeciding: decidingId === "entropy",
      deltaText:
        entropyMax != null
          ? (() => {
              const diff = signals.entropy_norm - entropyMax;
              return diff <= 0
                ? `Safe by ${diff.toFixed(2)}`
                : `Breached +${diff.toFixed(2)}`;
            })()
          : null,
    },
  ];

  const decidingColor =
    action === "AUTO_ROUTE"
      ? "bg-[var(--verdict-auto-border)]"
      : action === "AGENT_ASSIST"
        ? "bg-[var(--verdict-assist-border)]"
        : "bg-[var(--verdict-escalate-border)]";

  return (
    <section
      aria-label="Routing signal bullet meters"
      className="rounded-[2px] border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-3"
    >
      <div className="mb-2.5 flex items-center justify-between gap-2">
        <h2 className="text-xs font-semibold uppercase tracking-wide text-[var(--ink-secondary)]">
          Decision Signals
        </h2>
        <span className="font-mono-code text-[11px] text-[var(--ink-muted)]">
          {`Threshold anchor: ${riskTier} tier`}
        </span>
      </div>

      <div className="flex flex-col gap-3">
        {meters.map((meter) => {
          const valuePct = clampPct(meter.value, meter.min, meter.max);
          const thrPct =
            meter.threshold != null
              ? clampPct(meter.threshold, meter.min, meter.max)
              : null;

          const markerClass = meter.isDeciding
            ? decidingColor
            : "bg-[var(--ink-primary)]";

          return (
            <div key={meter.id} className="flex flex-col gap-1">
              <div className="flex flex-wrap items-baseline justify-between gap-x-3 gap-y-0.5 text-xs">
                <div className="flex items-baseline gap-2">
                  <span className="font-medium text-[var(--ink-primary)]">
                    {meter.label}
                  </span>
                  <span className="font-mono-code text-[10px] text-[var(--ink-muted)]">
                    {meter.polarity}
                  </span>
                </div>
                <div className="flex items-baseline gap-2 font-mono-code tabular-nums">
                  <span className="font-semibold text-[var(--ink-primary)]">
                    {`${meter.value.toFixed(meter.decimals)}${meter.unit}`}
                  </span>
                  {meter.deltaText ? (
                    <span
                      className={cn(
                        "rounded-[2px] border px-1.5 py-0.5 text-[10px]",
                        meter.isDeciding && meter.breached
                          ? action === "AGENT_ASSIST"
                            ? "border-[var(--verdict-assist-border)] bg-[var(--verdict-assist-bg)] text-[var(--verdict-assist-fg)]"
                            : "border-[var(--verdict-escalate-border)] bg-[var(--verdict-escalate-bg)] text-[var(--verdict-escalate-fg)]"
                          : "border-[var(--border-subtle)] bg-[var(--bg-subtle)] text-[var(--ink-secondary)]",
                      )}
                    >
                      {meter.deltaText}
                    </span>
                  ) : null}
                </div>
              </div>

              {/* 20px bullet track */}
              <div className="relative h-5 w-full overflow-hidden rounded-[2px] border border-[var(--border-subtle)] bg-[var(--bg-subtle)]">
                {/* Monochrome tonal safe zone hint */}
                {thrPct != null ? (
                  <div
                    aria-hidden="true"
                    className="absolute inset-y-0 bg-[var(--bg-surface)]/65"
                    style={
                      meter.polarity === "Higher = Safer"
                        ? { left: `${thrPct}%`, right: "0%" }
                        : { left: "0%", width: `${thrPct}%` }
                    }
                  />
                ) : null}

                {meter.kind === "bar" ? (
                  <div
                    aria-hidden="true"
                    className={cn("absolute top-1.5 bottom-1.5 left-0", markerClass)}
                    style={{ width: `${valuePct}%` }}
                  />
                ) : (
                  /* Point/tick marker for Raw Energy (never a misleading zero-origin bar) */
                  <div
                    aria-hidden="true"
                    className={cn(
                      "absolute top-0.5 bottom-0.5 w-[6px] -translate-x-1/2 rounded-[1px]",
                      markerClass,
                    )}
                    style={{ left: `${valuePct}%` }}
                  />
                )}

                {/* Live contract threshold hairline */}
                {thrPct != null ? (
                  <div
                    aria-hidden="true"
                    title={`Threshold: ${meter.threshold?.toFixed(meter.decimals)}${meter.unit}`}
                    className="absolute inset-y-0 w-[2px] -translate-x-1/2 bg-[var(--ink-primary)]"
                    style={{ left: `${thrPct}%` }}
                  />
                ) : null}
              </div>
            </div>
          );
        })}
      </div>
    </section>
  );
}
