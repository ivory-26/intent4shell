import { useState } from "react";
import { RotateCcw, Send } from "lucide-react";
import { getApiMode, resetPolicy, updatePolicy } from "@/lib/api";
import { applyPolicyPreset, fmtNum, fmtPct, type PolicyPresetId } from "@/lib/evidenceMath";
import type { LabelMapData, QueueMapData, SweepRecord } from "@/lib/policyMath";
import { usePolicySweep } from "@/lib/usePolicySweep";
import type { PolicyConfig } from "@/lib/types";
import { cn } from "@/lib/utils";

export interface PolicyWorkbenchPanelProps {
  basePolicy: PolicyConfig;
  records: SweepRecord[];
  labelMap: LabelMapData | null;
  queueMap: QueueMapData | null;
}

export function PolicyWorkbenchPanel({
  basePolicy,
  records,
  labelMap,
  queueMap,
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
        tier_thresholds: { HIGH: draft.tier_thresholds.HIGH },
        calibration: { temperature: draft.calibration.temperature },
        oos_guardrail: { energy_threshold: draft.oos_guardrail.energy_threshold },
        cost_matrix: { wrong_auto_route: { HIGH: draft.cost_matrix.wrong_auto_route.HIGH } },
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
    setDraft(structuredClone(basePolicy));
    if (apiMode === "mock") {
      setStatusMessage("Draft reset to base policy.");
      return;
    }
    setBusy(true);
    try {
      await resetPolicy("tuned");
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
            Interactive threshold simulation via policyMath. Base OOF metrics are never overwritten.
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
            min={0.5}
            max={0.99}
            step={0.01}
            value={draft.tier_thresholds.HIGH.auto_min_p1}
            onChange={(e) =>
              setDraft((prev) => ({
                ...prev,
                tier_thresholds: {
                  ...prev.tier_thresholds,
                  HIGH: { ...prev.tier_thresholds.HIGH, auto_min_p1: Number(e.target.value) },
                },
              }))
            }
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
