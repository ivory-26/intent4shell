import { useEffect, useMemo, useRef, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { TelemetryNumber } from "@/components/TelemetryNumber";
import { fmtMs, fmtNum, provenanceBadgeLabel } from "@/lib/evidenceMath";
import type { K6SummaryReport } from "@/lib/evidenceTypes";
import { computeScaleProjection } from "@/lib/scaleMath";
import { cn } from "@/lib/utils";

export interface ScaleWorkbenchPanelProps {
  k6: K6SummaryReport | null;
  defaultReviewRate: number | null;
  defaultCostPerMsg: number | null;
}

export function ScaleWorkbenchPanel({
  k6,
  defaultReviewRate,
  defaultCostPerMsg,
}: ScaleWorkbenchPanelProps) {
  const [volume, setVolume] = useState(100_000);
  const [minutesPerReview, setMinutesPerReview] = useState(
    k6?.capacity?.projection_assumptions?.aht_minutes ?? 6,
  );
  const userEditedAhtRef = useRef(false);
  const [peakMultiplier, setPeakMultiplier] = useState<3 | 5>(3);

  useEffect(() => {
    const reportedAht = k6?.capacity?.projection_assumptions?.aht_minutes;
    if (!userEditedAhtRef.current && reportedAht != null && Number.isFinite(reportedAht)) {
      setMinutesPerReview(reportedAht);
    }
  }, [k6]);

  const measuredRps = k6?.capacity?.measured_rps?.rps ?? null;
  const escalationRate =
    k6?.capacity?.projection_assumptions?.escalation_rate ??
    defaultReviewRate ??
    null;
  const costPerMsg = defaultCostPerMsg ?? 0;

  const hasMeasuredRps = typeof measuredRps === "number" && Number.isFinite(measuredRps) && measuredRps > 0;
  const hasEscalationRate = typeof escalationRate === "number" && Number.isFinite(escalationRate);

  const projection = useMemo(() => {
    const safeEscalation = hasEscalationRate ? escalationRate : 0;
    const autoRate = Math.max(0, 1 - safeEscalation);
    return computeScaleProjection({
      messagesPerDay: volume,
      measuredRpsPerReplica: hasMeasuredRps ? measuredRps : 0,
      autoRouteRate: autoRate,
      agentAssistRate: safeEscalation,
      humanEscalateRate: 0,
      expectedCostPerMessage: costPerMsg,
      minutesPerReview,
      peakMultiplier,
      targetUtilization: k6?.capacity?.measured_rps?.replicas_headroom_factor ?? 0.7,
    });
  }, [volume, measuredRps, hasMeasuredRps, escalationRate, hasEscalationRate, costPerMsg, minutesPerReview, peakMultiplier, k6]);

  const stageRows = useMemo(() => {
    if (!k6) return [];
    return k6.modes.flatMap((mode) =>
      mode.stages.map((st) => ({
        key: `${mode.mode} (${st.label})`,
        mode: mode.mode,
        stage: st.label,
        vus: st.vus,
        p50: st.p50_ms ?? null,
        p95: st.p95_ms ?? null,
        p99: st.p99_ms ?? null,
        rps: st.rps ?? null,
        rss: st.peak_rss_mb ?? null,
      })),
    );
  }, [k6]);

  const chartData = stageRows;

  return (
    <div className="flex flex-col gap-4">
      {k6 ? (
        <section
          aria-label="k6 benchmark results"
          className="flex flex-col gap-3 border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-4"
        >
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h2 className="text-sm font-semibold text-[var(--ink-primary)]">
              k6 Latency Quantiles & Throughput
            </h2>
            <span className="font-mono-code text-[11px] text-[var(--ink-secondary)]">
              {provenanceBadgeLabel(k6.provenance)} · {k6.hardware?.cpu_model ?? "CPU"}
            </span>
          </div>

          {chartData.length > 0 ? (
            <div className="h-[220px] w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={chartData}>
                  <CartesianGrid stroke="var(--border-hairline)" strokeDasharray="3 3" />
                  <XAxis dataKey="key" tick={{ fontSize: 10, fill: "var(--ink-muted)" }} />
                  <YAxis unit="ms" tick={{ fontSize: 11, fill: "var(--ink-muted)" }} />
                  <Tooltip />
                  <Bar dataKey="p50" name="p50 (ms)" fill="var(--border-hairline)" />
                  <Bar dataKey="p95" name="p95 (ms)" fill="var(--ink-muted)" />
                  <Bar dataKey="p99" name="p99 (ms)" fill="var(--ink-primary)" />
                </BarChart>
              </ResponsiveContainer>
            </div>
          ) : null}

          <div className="overflow-x-auto">
            <table className="w-full min-w-[640px] border-collapse text-left text-xs">
              <thead>
                <tr className="border-b border-[var(--border-hairline)] bg-[var(--bg-canvas)] text-[11px] font-medium uppercase tracking-wide text-[var(--ink-muted)]">
                  <th className="px-3 py-2">Mode</th>
                  <th className="px-3 py-2">Stage</th>
                  <th className="px-3 py-2 text-right">p50</th>
                  <th className="px-3 py-2 text-right">p95</th>
                  <th className="px-3 py-2 text-right">p99</th>
                  <th className="px-3 py-2 text-right">RPS</th>
                  <th className="px-3 py-2 text-right">Peak RSS</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[var(--border-hairline)] font-mono-code tabular-nums">
                {stageRows.map((row) => (
                  <tr key={row.key}>
                    <td className="px-3 py-2 text-[var(--ink-primary)]">{row.mode}</td>
                    <td className="px-3 py-2">{row.stage} ({row.vus} VU)</td>
                    <td className="px-3 py-2 text-right">{fmtMs(row.p50)}</td>
                    <td className="px-3 py-2 text-right">{fmtMs(row.p95)}</td>
                    <td className="px-3 py-2 text-right">{fmtMs(row.p99)}</td>
                    <td className="px-3 py-2 text-right">{fmtNum(row.rps, 1)}</td>
                    <td className="px-3 py-2 text-right">
                      {row.rss != null ? `${row.rss} MB` : "—"}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      ) : null}

      <section
        aria-label="Volume scaling calculator"
        className="flex flex-col gap-4 border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-4"
      >
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h2 className="text-sm font-semibold text-[var(--ink-primary)]">
            Volume Scaling Calculator (1k–500k msgs/day)
          </h2>
          <span className="rounded-[2px] border border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-2 py-0.5 font-mono-code text-[11px] text-[var(--ink-secondary)]">
            projected (measured R={measuredRps != null ? `${measuredRps} RPS` : "—"})
          </span>
        </div>

        <div className="grid gap-4 md:grid-cols-3">
          <div className="flex flex-col gap-1.5">
            <label
              htmlFor="scale-volume-slider"
              className="flex justify-between text-xs font-medium text-[var(--ink-secondary)]"
            >
              <span>Daily Volume</span>
              <span className="font-mono-code tabular-nums text-[var(--ink-primary)]">
                {volume.toLocaleString("en-US")} msgs/day
              </span>
            </label>
            <input
              id="scale-volume-slider"
              type="range"
              min={1000}
              max={500000}
              step={1000}
              value={volume}
              onChange={(e) => setVolume(Number(e.target.value))}
              className="min-h-[44px] w-full cursor-pointer accent-[var(--ink-primary)]"
            />
          </div>

          <div className="flex flex-col gap-1.5">
            <label
              htmlFor="scale-aht-slider"
              className="flex justify-between text-xs font-medium text-[var(--ink-secondary)]"
            >
              <span>Minutes / Review (AHT)</span>
              <span className="font-mono-code tabular-nums text-[var(--ink-primary)]">
                {minutesPerReview.toFixed(1)} min
              </span>
            </label>
            <input
              id="scale-aht-slider"
              type="range"
              min={1}
              max={20}
              step={0.5}
              value={minutesPerReview}
              onChange={(e) => {
                userEditedAhtRef.current = true;
                setMinutesPerReview(Number(e.target.value));
              }}
              className="min-h-[44px] w-full cursor-pointer accent-[var(--ink-primary)]"
            />
          </div>

          <div className="flex flex-col gap-1.5">
            <span className="text-xs font-medium text-[var(--ink-secondary)]">
              Peak Multiplier
            </span>
            <div className="flex items-center gap-2" role="group" aria-label="Peak multiplier">
              {([3, 5] as const).map((mult) => (
                <button
                  key={mult}
                  type="button"
                  aria-pressed={peakMultiplier === mult}
                  onClick={() => setPeakMultiplier(mult)}
                  className={cn(
                    "min-h-[44px] flex-1 cursor-pointer rounded-[2px] border px-3 font-mono-code text-xs font-medium",
                    peakMultiplier === mult
                      ? "border-[var(--ink-primary)] bg-[var(--ink-primary)] text-[var(--ink-inverse)]"
                      : "border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--ink-secondary)]",
                  )}
                >
                  {mult}x Peak
                </button>
              ))}
            </div>
          </div>
        </div>

        <div className="grid grid-cols-2 divide-x divide-y divide-[var(--border-hairline)] border border-[var(--border-hairline)] md:grid-cols-4 md:divide-y-0">
          <div className="flex flex-col gap-1 p-3">
            <span className="text-[11px] uppercase tracking-wide text-[var(--ink-muted)]">
              Peak RPS ({peakMultiplier}x)
            </span>
            <TelemetryNumber
              value={projection.peakRps}
              format={{ maximumFractionDigits: 2 }}
              className="text-xl font-semibold text-[var(--ink-primary)]"
            />
          </div>
          <div className="flex flex-col gap-1 p-3">
            <span className="text-[11px] uppercase tracking-wide text-[var(--ink-muted)]">
              CPU Replicas (70% cap)
            </span>
            {hasMeasuredRps ? (
              <TelemetryNumber
                value={projection.replicasNeeded}
                className="text-xl font-semibold text-[var(--ink-primary)]"
              />
            ) : (
              <>
                <span className="font-mono-code text-xl font-semibold text-[var(--ink-primary)]">—</span>
                <span className="text-[10px] text-[var(--ink-muted)]">Requires k6_summary</span>
              </>
            )}
          </div>
          <div className="flex flex-col gap-1 p-3">
            <span className="text-[11px] uppercase tracking-wide text-[var(--ink-muted)]">
              Reviews / Day
            </span>
            {hasEscalationRate ? (
              <TelemetryNumber
                value={Math.round(projection.reviewsPerDay)}
                className="text-xl font-semibold text-[var(--ink-primary)]"
              />
            ) : (
              <>
                <span className="font-mono-code text-xl font-semibold text-[var(--ink-primary)]">—</span>
                <span className="text-[10px] text-[var(--ink-muted)]">Requires eval_summary</span>
              </>
            )}
          </div>
          <div className="flex flex-col gap-1 p-3">
            <span className="text-[11px] uppercase tracking-wide text-[var(--ink-muted)]">
              Staffing (FTE, 8h shift)
            </span>
            {hasEscalationRate ? (
              <TelemetryNumber
                value={projection.fteNeeded}
                format={{ maximumFractionDigits: 1 }}
                className="text-xl font-semibold text-[var(--ink-primary)]"
              />
            ) : (
              <>
                <span className="font-mono-code text-xl font-semibold text-[var(--ink-primary)]">—</span>
                <span className="text-[10px] text-[var(--ink-muted)]">Requires eval_summary</span>
              </>
            )}
          </div>
        </div>

        <p className="font-mono-code text-[11px] text-[var(--ink-muted)]">
          Formulas: avg_rps = volume / 86400 · peak_rps = avg_rps × {peakMultiplier} · replicas =
          ceil(peak_rps / (R_measured × 0.70)) · FTE = (reviews × AHT / 60) / 8
        </p>
      </section>
    </div>
  );
}
