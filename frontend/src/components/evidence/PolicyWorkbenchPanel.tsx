import { useMemo, useState } from "react";
import { RotateCcw, Send } from "lucide-react";
import { getApiMode, getPolicy, resetPolicy, updatePolicy } from "@/lib/api";
import { applyPolicyPreset, fmtNum, fmtPct, type PolicyPresetId } from "@/lib/evidenceMath";
import type { EvalSummaryReport } from "@/lib/evidenceTypes";
import type { LabelMapData, QueueMapData, SweepRecord } from "@/lib/policyMath";
import { usePolicySweep } from "@/lib/usePolicySweep";
import type { PolicyConfig, RiskTier } from "@/lib/types";
import { cn } from "@/lib/utils";

export interface PolicyWorkbenchPanelProps {
  basePolicy: PolicyConfig;
  evalSummary?: EvalSummaryReport | null;
  records: SweepRecord[];
  /** Active split used for interactive sweeps (strictly "val", never sealed "test"). */
  sweepSplit?: string;
  labelMap: LabelMapData | null;
  queueMap: QueueMapData | null;
  /** Optional callback to sync parent state with the server-returned base policy after live reset. */
  onPolicyReset?: (policy: PolicyConfig) => void;
}

interface DiffRow {
  field: string;
  base: number;
  draft: number;
}

const TIERS: readonly RiskTier[] = ["HIGH", "MEDIUM", "LOW"];

export function computePolicyDiff(base: PolicyConfig, draft: PolicyConfig): DiffRow[] {
  const rows: DiffRow[] = [];
  const check = (field: string, b: number, d: number) => {
    if (Math.abs(d - b) > 1e-6) {
      rows.push({ field, base: b, draft: d });
    }
  };
  for (const tier of TIERS) {
    check(
      `tier_thresholds.${tier}.auto_min_p1`,
      base.tier_thresholds[tier].auto_min_p1,
      draft.tier_thresholds[tier].auto_min_p1,
    );
    check(
      `tier_thresholds.${tier}.assist_min_p1`,
      base.tier_thresholds[tier].assist_min_p1,
      draft.tier_thresholds[tier].assist_min_p1,
    );
    check(
      `tier_thresholds.${tier}.auto_min_margin`,
      base.tier_thresholds[tier].auto_min_margin,
      draft.tier_thresholds[tier].auto_min_margin,
    );
    check(
      `tier_thresholds.${tier}.auto_max_entropy`,
      base.tier_thresholds[tier].auto_max_entropy,
      draft.tier_thresholds[tier].auto_max_entropy,
    );
    check(
      `cost_matrix.wrong_auto_route.${tier}`,
      base.cost_matrix.wrong_auto_route[tier],
      draft.cost_matrix.wrong_auto_route[tier],
    );
  }
  check(
    "cost_matrix.missed_oos_auto_route",
    base.cost_matrix.missed_oos_auto_route,
    draft.cost_matrix.missed_oos_auto_route,
  );
  check(
    "cost_matrix.unnecessary_agent_assist",
    base.cost_matrix.unnecessary_agent_assist,
    draft.cost_matrix.unnecessary_agent_assist,
  );
  check(
    "cost_matrix.unnecessary_human_escalate",
    base.cost_matrix.unnecessary_human_escalate,
    draft.cost_matrix.unnecessary_human_escalate,
  );
  check("calibration.temperature", base.calibration.temperature, draft.calibration.temperature);
  check(
    "oos_guardrail.energy_threshold",
    base.oos_guardrail.energy_threshold,
    draft.oos_guardrail.energy_threshold,
  );
  return rows;
}

export function PolicyWorkbenchPanel({
  basePolicy,
  evalSummary,
  records,
  sweepSplit = "val",
  labelMap,
  queueMap,
  onPolicyReset,
}: PolicyWorkbenchPanelProps) {
  const apiMode = getApiMode();
  const [preset, setPreset] = useState<PolicyPresetId>("balanced");
  const [draft, setDraft] = useState<PolicyConfig>(() => structuredClone(basePolicy));
  const [statusMessage, setStatusMessage] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  const { summary, isComputing } = usePolicySweep({
    records,
    policy: draft,
    labelMap,
    queueMap,
  });

  const diffRows = useMemo(() => computePolicyDiff(basePolicy, draft), [basePolicy, draft]);
  const stability = evalSummary?.policy?.tuned?.nested_cv_stability;
  const intervals = stability?.threshold_intervals ?? [];
  const highAutoMinFloor = Math.max(0.5, draft.tier_thresholds.HIGH.assist_min_p1);

  const handlePreset = (nextPreset: PolicyPresetId) => {
    setPreset(nextPreset);
    setDraft(applyPolicyPreset(basePolicy, nextPreset));
    setStatusMessage(null);
  };

  const handleApply = async () => {
    if (apiMode === "mock") return;
    setBusy(true);
    setStatusMessage(null);
    try {
      await updatePolicy({
        model: "tuned",
        tier_thresholds: {
          HIGH: { ...draft.tier_thresholds.HIGH },
          MEDIUM: { ...draft.tier_thresholds.MEDIUM },
          LOW: { ...draft.tier_thresholds.LOW },
        },
        calibration: { temperature: draft.calibration.temperature },
        oos_guardrail: { energy_threshold: draft.oos_guardrail.energy_threshold },
        cost_matrix: {
          wrong_auto_route: { ...draft.cost_matrix.wrong_auto_route },
          missed_oos_auto_route: draft.cost_matrix.missed_oos_auto_route,
          unnecessary_agent_assist: draft.cost_matrix.unnecessary_agent_assist,
          unnecessary_human_escalate: draft.cost_matrix.unnecessary_human_escalate,
        },
      });
      setStatusMessage("Overlay applied to live API (PUT /v1/policy). Base OOF metrics unchanged.");
    } catch (err) {
      setStatusMessage(err instanceof Error ? err.message : "Failed to apply policy overlay.");
    } finally {
      setBusy(false);
    }
  };

  const handleReset = async () => {
    setPreset("balanced");
    if (apiMode === "mock") {
      setDraft(structuredClone(basePolicy));
      setStatusMessage("Draft reset to base policy.");
      return;
    }
    setBusy(true);
    try {
      await resetPolicy("tuned");
      // Re-fetch active base policy so draft matches server state instead of a stale prop.
      const fresh = await getPolicy("tuned");
      setDraft(structuredClone(fresh.policy));
      onPolicyReset?.(fresh.policy);
      setStatusMessage("Live policy overlay reset (DELETE /v1/policy).");
    } catch (err) {
      setStatusMessage(err instanceof Error ? err.message : "Failed to reset live policy.");
    } finally {
      setBusy(false);
    }
  };

  return (
    <section
      aria-label="Policy Workbench"
      className="flex flex-col gap-4 border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-4"
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h2 className="text-sm font-semibold text-[var(--ink-primary)]">
            Policy Workbench
          </h2>
          <p className="text-xs text-[var(--ink-secondary)]">
            Interactive threshold simulation via policyMath. Base OOF metrics are never overwritten.{" "}
            <span className="font-mono-code text-[11px] text-[var(--ink-primary)]">
              Split: {sweepSplit} (n={records.length})
            </span>
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-1" role="group" aria-label="Policy presets">
          {(["conservative", "balanced", "throughput"] as const).map((id) => (
            <button
              key={id}
              type="button"
              aria-pressed={preset === id}
              onClick={() => handlePreset(id)}
              className={cn(
                "min-h-[44px] cursor-pointer rounded-[2px] border px-3 text-xs font-medium capitalize",
                preset === id
                  ? "border-[var(--ink-primary)] bg-[var(--ink-primary)] text-[var(--ink-inverse)]"
                  : "border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--ink-secondary)]",
              )}
            >
              {id}
            </button>
          ))}
        </div>
      </div>

      <div className="grid gap-4 md:grid-cols-2 lg:grid-cols-4">
        <div className="flex flex-col gap-1">
          <label htmlFor="pw-high-p1" className="flex justify-between text-xs text-[var(--ink-secondary)]">
            <span>HIGH auto_min_p1</span>
            <span className="font-mono-code tabular-nums text-[var(--ink-primary)]">
              {draft.tier_thresholds.HIGH.auto_min_p1.toFixed(2)}
            </span>
          </label>
          <input
            id="pw-high-p1"
            type="range"
            min={highAutoMinFloor}
            max={0.99}
            step={0.01}
            value={Math.max(highAutoMinFloor, draft.tier_thresholds.HIGH.auto_min_p1)}
            onChange={(e) => {
              const nextVal = Math.max(highAutoMinFloor, Number(e.target.value));
              setDraft((prev) => ({
                ...prev,
                tier_thresholds: {
                  ...prev.tier_thresholds,
                  HIGH: { ...prev.tier_thresholds.HIGH, auto_min_p1: nextVal },
                },
              }));
            }}
            className="min-h-[44px] cursor-pointer accent-[var(--ink-primary)]"
          />
        </div>

        <div className="flex flex-col gap-1">
          <label htmlFor="pw-energy" className="flex justify-between text-xs text-[var(--ink-secondary)]">
            <span>OOS energy_threshold</span>
            <span className="font-mono-code tabular-nums text-[var(--ink-primary)]">
              {draft.oos_guardrail.energy_threshold.toFixed(1)}
            </span>
          </label>
          <input
            id="pw-energy"
            type="range"
            min={-12}
            max={0}
            step={0.2}
            value={draft.oos_guardrail.energy_threshold}
            onChange={(e) =>
              setDraft((prev) => ({
                ...prev,
                oos_guardrail: {
                  ...prev.oos_guardrail,
                  energy_threshold: Number(e.target.value),
                },
              }))
            }
            className="min-h-[44px] cursor-pointer accent-[var(--ink-primary)]"
          />
        </div>

        <div className="flex flex-col gap-1">
          <label htmlFor="pw-temp" className="flex justify-between text-xs text-[var(--ink-secondary)]">
            <span>Calibration Temp (T)</span>
            <span className="font-mono-code tabular-nums text-[var(--ink-primary)]">
              {draft.calibration.temperature.toFixed(2)}
            </span>
          </label>
          <input
            id="pw-temp"
            type="range"
            min={0.3}
            max={3.0}
            step={0.05}
            value={draft.calibration.temperature}
            onChange={(e) =>
              setDraft((prev) => ({
                ...prev,
                calibration: { ...prev.calibration, temperature: Number(e.target.value) },
              }))
            }
            className="min-h-[44px] cursor-pointer accent-[var(--ink-primary)]"
          />
        </div>

        <div className="flex flex-col gap-1">
          <label htmlFor="pw-cost-high" className="flex justify-between text-xs text-[var(--ink-secondary)]">
            <span>HIGH wrong auto cost</span>
            <span className="font-mono-code tabular-nums text-[var(--ink-primary)]">
              {draft.cost_matrix.wrong_auto_route.HIGH.toFixed(1)}
            </span>
          </label>
          <input
            id="pw-cost-high"
            type="range"
            min={1}
            max={30}
            step={0.5}
            value={draft.cost_matrix.wrong_auto_route.HIGH}
            onChange={(e) =>
              setDraft((prev) => ({
                ...prev,
                cost_matrix: {
                  ...prev.cost_matrix,
                  wrong_auto_route: {
                    ...prev.cost_matrix.wrong_auto_route,
                    HIGH: Number(e.target.value),
                  },
                },
              }))
            }
            className="min-h-[44px] cursor-pointer accent-[var(--ink-primary)]"
          />
        </div>
      </div>

      <div className="grid gap-4 lg:grid-cols-2">
        <section
          aria-label="Policy diff view"
          className="border border-[var(--border-hairline)] bg-[var(--bg-canvas)] p-3 text-xs"
        >
          <h3 className="mb-2 text-[11px] font-medium uppercase tracking-wide text-[var(--ink-muted)]">
            Base vs Draft Diff
          </h3>
          {diffRows.length === 0 ? (
            <p className="text-[var(--ink-secondary)]">No changes from active policy</p>
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full border-collapse text-left font-mono-code text-[11px] tabular-nums">
                <thead>
                  <tr className="border-b border-[var(--border-hairline)] text-[var(--ink-muted)]">
                    <th className="py-1 pr-2">Field</th>
                    <th className="py-1 px-2 text-right">Base</th>
                    <th className="py-1 px-2 text-right">Draft</th>
                    <th className="py-1 pl-2 text-right">Delta</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[var(--border-hairline)]">
                  {diffRows.map((row) => {
                    const delta = row.draft - row.base;
                    return (
                      <tr key={row.field}>
                        <td className="py-1 pr-2 text-[var(--ink-primary)]">{row.field}</td>
                        <td className="py-1 px-2 text-right">{row.base.toFixed(2)}</td>
                        <td className="py-1 px-2 text-right">{row.draft.toFixed(2)}</td>
                        <td className="py-1 pl-2 text-right">
                          {delta > 0 ? `+${delta.toFixed(2)}` : delta.toFixed(2)}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          )}
        </section>

        <section
          aria-label="Nested-CV stability bands"
          className="border border-[var(--border-hairline)] bg-[var(--bg-canvas)] p-3 text-xs"
        >
          <div className="mb-2 flex items-center justify-between gap-2">
            <h3 className="text-[11px] font-medium uppercase tracking-wide text-[var(--ink-muted)]">
              Nested-CV Stability Bands
            </h3>
            <span className="font-mono-code text-[11px] tabular-nums text-[var(--ink-secondary)]">
              stability={fmtPct(stability?.selection_stability)} ({stability?.n_folds ?? "—"} folds)
            </span>
          </div>
          {intervals.length === 0 ? (
            <p className="text-[var(--ink-secondary)]">No stability intervals reported.</p>
          ) : (
            <div className="flex flex-col gap-2">
              {intervals.map((iv) => {
                const lo = iv.ci_low ?? 0;
                const hi = iv.ci_high ?? lo;
                const widthPct = Math.max(2, Math.min(100, (hi - lo) * 100));
                const leftPct = Math.max(0, Math.min(100 - widthPct, lo * 100));
                return (
                  <div key={`${iv.tier}-${iv.field}`} className="flex flex-col gap-1">
                    <div className="flex justify-between font-mono-code text-[11px] tabular-nums">
                      <span className="text-[var(--ink-primary)]">
                        {iv.tier} · {iv.field}
                      </span>
                      <span className="text-[var(--ink-secondary)]">
                        [{fmtNum(iv.ci_low, 2)}, {fmtNum(iv.ci_high, 2)}]
                      </span>
                    </div>
                    <div className="relative h-1.5 w-full bg-[var(--bg-subtle)]">
                      <div
                        className="absolute inset-y-0 bg-[var(--ink-primary)]"
                        style={{ left: `${leftPct}%`, width: `${widthPct}%` }}
                      />
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </section>
      </div>

      <div className="flex flex-wrap items-center justify-between gap-3 border-t border-[var(--border-hairline)] pt-3 text-xs">
        <div className="flex flex-wrap items-center gap-4 font-mono-code tabular-nums text-[var(--ink-secondary)]">
          <span>
            {isComputing ? "Computing sweep…" : `Coverage: ${fmtPct(summary?.autoRouteCoverage)}`}
          </span>
          <span>Queue Precision: {fmtPct(summary?.autoRouteQueuePrecision)}</span>
          <span>Expected Cost: {fmtNum(summary?.expectedCostMean, 3)}</span>
          <span>HIGH Errors: {summary?.highRiskAutoErrors ?? "—"}</span>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={() => void handleReset()}
            disabled={busy}
            className="inline-flex min-h-[44px] cursor-pointer items-center gap-1.5 rounded-[2px] border border-[var(--border-control)] bg-[var(--bg-surface)] px-3 text-xs font-medium text-[var(--ink-primary)] hover:bg-[var(--bg-subtle)]"
          >
            <RotateCcw className="h-3.5 w-3.5" aria-hidden="true" />
            Reset
          </button>
          <button
            type="button"
            onClick={() => void handleApply()}
            disabled={busy || apiMode === "mock"}
            title={apiMode === "mock" ? "Disabled in mock mode" : undefined}
            className={cn(
              "inline-flex min-h-[44px] items-center gap-1.5 rounded-[2px] border px-4 text-xs font-medium",
              apiMode === "mock"
                ? "cursor-not-allowed border-[var(--border-hairline)] bg-[var(--bg-subtle)] text-[var(--ink-muted)]"
                : "cursor-pointer border-[var(--ink-primary)] bg-[var(--ink-primary)] text-[var(--ink-inverse)] hover:opacity-90",
            )}
          >
            <Send className="h-3.5 w-3.5" aria-hidden="true" />
            Apply to live API
          </button>
        </div>
      </div>

      {apiMode === "mock" ? (
        <p className="text-[11px] text-[var(--ink-muted)]">
          Apply to live API (PUT /v1/policy) is disabled in mock mode.
        </p>
      ) : null}
      {statusMessage ? (
        <p role="status" className="text-xs text-[var(--ink-primary)]">
          {statusMessage}
        </p>
      ) : null}
    </section>
  );
}
