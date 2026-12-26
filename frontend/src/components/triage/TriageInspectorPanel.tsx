import { ArrowLeft, Loader2, MessageSquare, RotateCcw } from "lucide-react";
import * as m from "motion/react-m";
import { ErrorState } from "@/components/States";
import { BulletSignalRail } from "@/components/console/BulletSignalRail";
import { EditorialButton } from "@/components/console/EditorialButton";
import { GatePrecedenceStepper } from "@/components/console/GatePrecedenceStepper";
import { SegmentedSwitch } from "@/components/console/SegmentedSwitch";
import { TechnicalAuditCollapsible } from "@/components/console/TechnicalAuditCollapsible";
import { CompareDiffStrip } from "@/components/triage/CompareDiffStrip";
import { GuidedScenariosStrip } from "@/components/triage/GuidedScenariosStrip";
import { TriageVerdictCard } from "@/components/triage/TriageVerdictCard";
import { formatTurnTimestamp } from "@/components/triage/triageChatReplies";
import type { TriageInspectorPanelProps } from "@/components/triage/triageChat.types";
import { cn } from "@/lib/utils";

// Static Tailwind v4 lookup keeps selected turn button styling deterministic.
const TURN_CHIP_CLASS = {
  selected:
    "border-[var(--verdict-auto-border)] bg-[var(--verdict-auto-bg)]/55 text-[var(--ink-primary)]",
  idle: "border-[var(--border-hairline)] bg-[var(--bg-canvas)] text-[var(--ink-secondary)] hover:border-[var(--border-control)] hover:text-[var(--ink-primary)]",
} as const;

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

/**
 * Full-width standalone IntentFit Triage Inspector (`#triage`).
 * Displays operator diagnostics strictly decoupled from the customer Chat tab.
 */
export function TriageInspectorPanel({
  turns,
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
  onSelectTurn,
  onModeChange,
  onRetryTurn,
  onRetryCompare,
  onConfirm,
  onOverride,
  onGoToChat,
  onRunPreset,
}: TriageInspectorPanelProps) {
  const activeRoute = selectedTurn?.tunedResult ?? null;
  const activeCompare = selectedTurn?.compareResult ?? null;

  return (
    <section
      aria-label="IntentFit triage inspector"
      className="flex w-full min-w-0 flex-col gap-3"
    >
      {/* Full-width Inspector header with single page H1 and model-evaluation toggle */}
      <header className="flex flex-wrap items-center justify-between gap-3 rounded-[2px] border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-4 py-3">
        <div className="flex min-w-0 flex-col gap-1">
          <div className="flex flex-wrap items-center gap-2">
            <h1 className="text-[20px] font-semibold leading-tight tracking-tight text-[var(--ink-primary)]">
              IntentFit Triage Inspector
            </h1>
            {selectedTurn ? (
              <span className="rounded-[2px] border border-[var(--verdict-auto-border)] bg-[var(--verdict-auto-bg)] px-1.5 py-0.5 font-mono-code text-[10px] font-medium text-[var(--verdict-auto-fg)]">
                {isLatestTurn
                  ? `Turn #${selectedTurn.turnNumber} · Latest`
                  : `Turn #${selectedTurn.turnNumber}`}
              </span>
            ) : null}
          </div>
          <span className="font-mono-code text-[10px] text-[var(--ink-muted)]">
            Tuned (calibrated, T fit on OOF)
          </span>
          <span className="font-mono-code text-[10px] text-[var(--ink-muted)]">
            {runMode === "compare"
              ? "Comparing vs. Vanilla fine-tune (Rung 0, raw softmax)"
              : "Baseline available: Vanilla fine-tune (Rung 0, raw softmax)"}
          </span>
        </div>

        <div className="w-full sm:w-auto sm:min-w-[270px]">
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
                title: "Compare vs Vanilla fine-tune (Rung 0, raw softmax)",
                ariaLabel: "Compare vs Vanilla fine-tune (Rung 0, raw softmax)",
              },
            ]}
          />
        </div>
      </header>

      {/* Operator-only 1-click strip for all 5 val-verified Guided Scenarios */}
      <GuidedScenariosStrip
        activeText={selectedTurn?.customerText ?? null}
        onSelectPreset={(preset) => onRunPreset(preset.text)}
      />

      {/* Compact top switcher bar lets operators jump across analyzed customer messages */}
      {turns.length > 0 ? (
        <div
          aria-label="Analyzed customer messages"
          className="flex flex-col gap-2 rounded-[2px] border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-4 py-3"
        >
          <div className="flex flex-wrap items-center justify-between gap-2">
            <span className="text-xs font-medium text-[var(--ink-secondary)]">
              Analyzed Customer Messages
            </span>
            <button
              type="button"
              onClick={onGoToChat}
              className="inline-flex min-h-[32px] cursor-pointer items-center gap-1 rounded-[2px] border border-[var(--border-hairline)] bg-transparent px-2.5 text-[11px] font-medium text-[var(--ink-secondary)] hover:border-[var(--border-control)] hover:text-[var(--ink-primary)]"
            >
              <ArrowLeft className="h-3 w-3" aria-hidden="true" />
              <span>Back to Chat</span>
            </button>
          </div>
          <div className="flex items-stretch gap-2 overflow-x-auto pb-0.5">
            {turns.map((turn) => {
              const isSelected = turn.id === selectedTurn?.id;
              const timeLabel = formatTurnTimestamp(turn.timestamp);
              return (
                <button
                  key={turn.id}
                  type="button"
                  aria-pressed={isSelected}
                  onClick={() => onSelectTurn(turn.id)}
                  className={cn(
                    "flex min-w-[200px] max-w-[280px] shrink-0 cursor-pointer flex-col gap-0.5 rounded-[2px] border px-3 py-2 text-left transition-colors motion-reduce:transition-none focus-visible:ring-2 focus-visible:ring-[var(--focus-ring)]",
                    TURN_CHIP_CLASS[isSelected ? "selected" : "idle"],
                  )}
                >
                  <span className="font-mono-code text-[10px] font-medium uppercase tracking-wider text-[var(--ink-muted)]">
                    {`Turn #${turn.turnNumber}${timeLabel ? ` · ${timeLabel}` : ""}`}
                  </span>
                  <span className="truncate text-xs text-[var(--ink-primary)]">
                    {turn.customerText}
                  </span>
                </button>
              );
            })}
          </div>
        </div>
      ) : null}

      {/* Empty state: preserve live pipeline preview with direct CTA to Chat */}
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

          <div className="flex flex-col items-center gap-3 rounded-[2px] border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-4 py-7 text-center">
            <p className="max-w-md text-xs leading-relaxed text-[var(--ink-secondary)]">
              No customer messages analyzed yet. Start a conversation in the Banking
              Support Chat tab to inspect its 3-gate routing verdict, signal rails, and
              contract trace here.
            </p>
            <EditorialButton type="button" onClick={onGoToChat} className="min-h-[38px] px-4 text-xs">
              <MessageSquare className="h-3.5 w-3.5" aria-hidden="true" />
              <span>Go to Chat</span>
            </EditorialButton>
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

      {selectedTurn?.status === "negated" ? (
        <m.section
          key={`${selectedTurn.id}-negated`}
          aria-label="Pre-guard negated input"
          initial={{ opacity: 0, y: 4 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.16 }}
          className="flex flex-col gap-2.5 rounded-[2px] border border-[var(--verdict-assist-border)] bg-[var(--bg-surface)] p-4"
        >
          <div className="flex flex-wrap items-center gap-2">
            <span className="rounded-[2px] border border-[var(--verdict-assist-border)] bg-[var(--verdict-assist-bg)] px-2 py-0.5 font-mono-code text-[11px] font-semibold text-[var(--verdict-assist-fg)]">
              Pre-Guard Negated
            </span>
            <span className="rounded-[2px] border border-[var(--verdict-assist-border)] bg-[var(--verdict-assist-bg)] px-1.5 py-0.5 font-mono-code text-[10px] font-medium text-[var(--verdict-assist-fg)]">
              Handling Source: deterministic_negated
            </span>
          </div>
          <h2 className="text-[22px] font-semibold leading-tight tracking-tight text-[var(--ink-primary)]">
            Predicted Intent: None (Pre-Guard Negated)
          </h2>
          <p className="font-mono-code text-[11px] text-[var(--ink-muted)]">
            {`guard_reason: ${selectedTurn.guardReason ?? "blocked"} · inference: skipped (0 external calls)`}
          </p>
          <p className="text-sm leading-snug text-[var(--ink-secondary)]">
            {selectedTurn.botReply ?? "Input was blocked deterministically before local ONNX/DistilBERT inference."}
          </p>
        </m.section>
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
            handlingSource={selectedTurn.handlingSource ?? undefined}
            guardReason={selectedTurn.guardReason ?? "ok"}
            policy={policy}
            queueMap={queueMap}
            intentLabels={intentLabels}
            labelMapError={labelMapError}
            feedback={feedback}
            feedbackStats={feedbackStats}
            onConfirm={onConfirm}
            onOverride={onOverride}
          />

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
            <CompareDiffStrip compare={activeCompare} policy={policy} queueMap={queueMap} />
          ) : null}

          <GatePrecedenceStepper response={activeRoute} policy={policy} queueMap={queueMap} />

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
