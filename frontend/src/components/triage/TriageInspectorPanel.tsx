import { Loader2, RotateCcw } from "lucide-react";
import * as m from "motion/react-m";
import { ErrorState } from "@/components/States";
import { BulletSignalRail } from "@/components/console/BulletSignalRail";
import { GatePrecedenceStepper } from "@/components/console/GatePrecedenceStepper";
import { SegmentedSwitch } from "@/components/console/SegmentedSwitch";
import { TechnicalAuditCollapsible } from "@/components/console/TechnicalAuditCollapsible";
import { CompareDiffStrip } from "@/components/triage/CompareDiffStrip";
import { TriageVerdictCard } from "@/components/triage/TriageVerdictCard";
import type { TriageInspectorPanelProps } from "@/components/triage/triageChat.types";

function TriageSkeleton() {
  return (
    <div
      role="status"
      aria-live="polite"
      aria-label="Routing message"
      className="flex flex-col gap-3"
    >
      <div className="h-[140px] animate-pulse rounded-[2px] border border-[var(--border-hairline)] bg-[var(--bg-subtle)]" />
      <div className="h-[120px] animate-pulse rounded-[2px] border border-[var(--border-hairline)] bg-[var(--bg-subtle)]" />
      <div className="h-[160px] animate-pulse rounded-[2px] border border-[var(--border-hairline)] bg-[var(--bg-subtle)]" />
    </div>
  );
}

export function TriageInspectorPanel({
  selectedTurn,
  isLatestTurn,
  runMode,
  compareLoading,
  policy,
  queueMap,
  intentLabels,
  labelMapError,
  feedback,
  feedbackStats,
  onModeChange,
  onRetryTurn,
  onRetryCompare,
  onConfirm,
  onOverride,
}: TriageInspectorPanelProps) {
  const activeRoute = selectedTurn?.tunedResult ?? null;
  const activeCompare = selectedTurn?.compareResult ?? null;

  return (
    <section
      aria-label="IntentFit triage inspector"
      className="flex min-w-0 flex-col gap-3"
    >
      {/* Inspector header houses model-evaluation controls away from the customer chat */}
      <header className="flex flex-wrap items-center justify-between gap-3 rounded-[2px] border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-4 py-3">
        <div className="flex min-w-0 flex-col gap-1">
          <div className="flex flex-wrap items-center gap-2">
            <h2 className="text-[16px] font-semibold leading-tight tracking-tight text-[var(--ink-primary)]">
              IntentFit Triage Inspector
            </h2>
            <span className="rounded-[2px] border border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-1.5 py-0.5 font-mono-code text-[10px] font-medium uppercase tracking-wider text-[var(--ink-secondary)]">
              Engine View
            </span>
            {selectedTurn ? (
              <span className="rounded-[2px] border border-[var(--verdict-auto-border)] bg-[var(--verdict-auto-bg)] px-1.5 py-0.5 font-mono-code text-[10px] font-medium text-[var(--verdict-auto-fg)]">
                {isLatestTurn
                  ? `Turn #${selectedTurn.turnNumber} · Latest`
                  : `Turn #${selectedTurn.turnNumber}`}
              </span>
            ) : null}
          </div>
          <span className="font-mono-code text-[10px] text-[var(--ink-muted)]">
            {runMode === "tuned"
              ? "Tuned (calibrated, T fit on OOF)"
              : "Tuned (calibrated, T fit on OOF) vs. Baseline (Rung 0, temp-calibrated)"}
          </span>
        </div>

        <div className="w-full sm:w-auto sm:min-w-[260px]">
          <SegmentedSwitch
            ariaLabel="Routing evaluation mode"
            value={runMode}
            onChange={onModeChange}
            options={[
              {
                value: "tuned",
                label: "Tuned",
                title: "Tuned (calibrated, T fit on OOF)",
                ariaLabel: "Tuned (calibrated, T fit on OOF)",
              },
              {
                value: "compare",
                label: "Compare Baseline",
                title: "Compare vs Baseline (Rung 0, temp-calibrated)",
                ariaLabel: "Compare vs Baseline (Rung 0, temp-calibrated)",
              },
            ]}
          />
        </div>
      </header>

      {/* Idle state: preserve live pipeline preview and frozen gate thresholds */}
      {!selectedTurn ? (
        <m.div
          key="idle-preview"
          initial={{ opacity: 0, y: 4 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.16 }}
          className="flex flex-col gap-3"
        >
          <GatePrecedenceStepper preview policy={policy} queueMap={queueMap} />

          <div className="grid grid-cols-1 gap-px border border-[var(--border-hairline)] bg-[var(--border-hairline)] sm:grid-cols-3">
            <div className="flex flex-col gap-1 bg-[var(--bg-surface)] p-3">
              <span className="font-mono-code text-[10px] uppercase tracking-wider text-[var(--ink-muted)]">
                Gate 1 · Scope
              </span>
              <span className="text-xs font-medium text-[var(--ink-primary)]">
                {policy
                  ? `Energy <= ${policy.oos_guardrail.energy_threshold.toFixed(1)}`
                  : "OOD Energy Guardrail"}
              </span>
            </div>
            <div className="flex flex-col gap-1 bg-[var(--bg-surface)] p-3">
              <span className="font-mono-code text-[10px] uppercase tracking-wider text-[var(--ink-muted)]">
                Gate 2 · Conflict
              </span>
              <span className="text-xs font-medium text-[var(--ink-primary)]">
                {policy
                  ? `Margin <= ${policy.cross_queue_check.max_margin_for_dual_intent_flag.toFixed(2)}`
                  : "Cross-Queue Check"}
              </span>
            </div>
            <div className="flex flex-col gap-1 bg-[var(--bg-surface)] p-3">
              <span className="font-mono-code text-[10px] uppercase tracking-wider text-[var(--ink-muted)]">
                Gate 3 · Tier Floor
              </span>
              <span className="text-xs font-medium text-[var(--ink-primary)]">
                {policy
                  ? `HIGH ${(policy.tier_thresholds.HIGH.auto_min_p1 * 100).toFixed(0)}% · MED ${(policy.tier_thresholds.MEDIUM.auto_min_p1 * 100).toFixed(0)}%`
                  : "Risk-Tier Thresholds"}
              </span>
            </div>
          </div>

          <div className="rounded-[2px] border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-4 py-6 text-center text-xs text-[var(--ink-secondary)]">
            Send a customer message or pick a guided scenario on the left to inspect
            its 3-gate routing verdict, signal rails, and contract trace.
          </div>
        </m.div>
      ) : null}

      {selectedTurn?.status === "sending" ? <TriageSkeleton /> : null}

      {selectedTurn?.status === "error" ? (
        <ErrorState
          title="Routing request failed"
          message={selectedTurn.errorMessage ?? "Unable to complete routing request."}
          onRetry={() => onRetryTurn(selectedTurn.id)}
        />
      ) : null}

      {selectedTurn?.status === "ready" && activeRoute ? (
        <m.div
          key={`${selectedTurn.id}-${activeRoute.request_id}-${runMode}`}
          initial={{ opacity: 0, y: 4 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.16, ease: [0.22, 1, 0.36, 1] }}
          className="flex flex-col gap-3"
        >
          <TriageVerdictCard
            routeResult={activeRoute}
            policy={policy}
            queueMap={queueMap}
            intentLabels={intentLabels}
            labelMapError={labelMapError}
            feedback={feedback}
            feedbackStats={feedbackStats}
            onConfirm={onConfirm}
            onOverride={onOverride}
          />

          {/* On-demand baseline comparison banner keeps chat turns intact during fetch/error */}
          {runMode === "compare" && compareLoading && !activeCompare ? (
            <div
              role="status"
              className="flex items-center gap-2 rounded-[2px] border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-3 py-2.5 text-xs text-[var(--ink-secondary)]"
            >
              <Loader2 className="h-3.5 w-3.5 shrink-0 animate-spin" aria-hidden="true" />
              <span>Fetching baseline comparison for this turn…</span>
            </div>
          ) : null}

          {runMode === "compare" && selectedTurn.compareError && !activeCompare ? (
            <div
              role="alert"
              className="flex flex-wrap items-center justify-between gap-2 rounded-[2px] border border-[var(--verdict-escalate-border)] bg-[var(--verdict-escalate-bg)] px-3 py-2.5 text-xs text-[var(--verdict-escalate-fg)]"
            >
              <span>{selectedTurn.compareError}</span>
              <button
                type="button"
                onClick={() => onRetryCompare(selectedTurn.id)}
                className="inline-flex min-h-[34px] cursor-pointer items-center gap-1 rounded-[2px] border border-[var(--verdict-escalate-border)] bg-[var(--bg-surface)] px-2.5 text-[11px] font-medium"
              >
                <RotateCcw className="h-3 w-3" aria-hidden="true" />
                <span>Retry compare</span>
              </button>
            </div>
          ) : null}

          {runMode === "compare" && activeCompare ? (
            <CompareDiffStrip
              compare={activeCompare}
              policy={policy}
              queueMap={queueMap}
            />
          ) : null}

          <GatePrecedenceStepper
            response={activeRoute}
            policy={policy}
            queueMap={queueMap}
          />

          <BulletSignalRail response={activeRoute} policy={policy} />

          <TechnicalAuditCollapsible
            response={activeRoute}
            requestText={selectedTurn.customerText}
            queueMap={queueMap}
          />
        </m.div>
      ) : null}
    </section>
  );
}
