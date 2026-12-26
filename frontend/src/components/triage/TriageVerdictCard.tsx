import { useEffect, useMemo, useState } from "react";
import { AlertTriangle, Check, CheckCircle2, Loader2, Pencil, ShieldAlert } from "lucide-react";
import { TelemetryNumber } from "@/components/TelemetryNumber";
import { EditorialButton } from "@/components/console/EditorialButton";
import { deriveHandlingSource } from "@/components/triage/triageChatReplies";
import type { HandlingSource, TriageVerdictCardProps } from "@/components/triage/triageChat.types";
import {
  humanizeIntent,
  humanizeQueue,
  synthesizeRationale,
} from "@/lib/humanize";
import { cn } from "@/lib/utils";
import type { RoutingAction } from "@/lib/types";

// Static Tailwind v4 map keeps handling provenance badge colors safe from purge.
const HANDLING_SOURCE_CLASS: Record<HandlingSource, string> = {
  onnx_local: "border-[var(--verdict-auto-border)] bg-[var(--verdict-auto-bg)]/45 text-[var(--verdict-auto-fg)]",
  pytorch_local: "border-[var(--verdict-auto-border)] bg-[var(--verdict-auto-bg)]/45 text-[var(--verdict-auto-fg)]",
  stub_local: "border-[var(--verdict-assist-border)] bg-[var(--verdict-assist-bg)]/60 text-[var(--verdict-assist-fg)]",
  model_local: "border-[var(--border-control)] bg-[var(--bg-subtle)] text-[var(--ink-secondary)]",
  classic_menu: "border-[var(--border-control)] bg-[var(--bg-subtle)] text-[var(--ink-secondary)]",
  deterministic_negated: "border-[var(--verdict-assist-border)] bg-[var(--verdict-assist-bg)] text-[var(--verdict-assist-fg)]",
};

// Static Tailwind v4 map keeps verdict colors safe from dynamic purge stripping.
const VERDICT_META: Record<
  RoutingAction,
  {
    label: string;
    badgeClass: string;
    borderClass: string;
    Icon: typeof CheckCircle2;
  }
> = {
  AUTO_ROUTE: {
    label: "Auto-Route",
    badgeClass:
      "border-[var(--verdict-auto-border)] bg-[var(--verdict-auto-bg)] text-[var(--verdict-auto-fg)]",
    borderClass: "border-[var(--border-hairline)]",
    Icon: CheckCircle2,
  },
  AGENT_ASSIST: {
    label: "Agent Assist",
    badgeClass:
      "border-[var(--verdict-assist-border)] bg-[var(--verdict-assist-bg)] text-[var(--verdict-assist-fg)]",
    borderClass: "border-[var(--verdict-assist-border)]",
    Icon: AlertTriangle,
  },
  HUMAN_ESCALATE: {
    label: "Human Escalate",
    badgeClass:
      "border-[var(--verdict-escalate-border)] bg-[var(--verdict-escalate-bg)] text-[var(--verdict-escalate-fg)]",
    borderClass: "border-[var(--verdict-escalate-border)]",
    Icon: ShieldAlert,
  },
};

export function TriageVerdictCard({
  routeResult,
  handlingSource,
  guardReason,
  policy,
  queueMap,
  intentLabels,
  labelMapError,
  feedback,
  feedbackStats,
  onConfirm,
  onOverride,
}: TriageVerdictCardProps) {
  const [overrideOpen, setOverrideOpen] = useState(false);
  const [overrideFilter, setOverrideFilter] = useState("");
  const [selectedIntent, setSelectedIntent] = useState("");
  const [overrideNote, setOverrideNote] = useState("");

  // Reset inline override draft whenever the operator switches to a different turn.
  useEffect(() => {
    setOverrideOpen(false);
    setOverrideFilter("");
    setSelectedIntent("");
    setOverrideNote("");
  }, [routeResult.request_id]);

  // Close override form once the submission saves cleanly so the saved toast owns focus.
  useEffect(() => {
    if (feedback.status === "saved" && feedback.type === "override") {
      setOverrideOpen(false);
    }
  }, [feedback.status, feedback.type]);

  const overrideOptions = useMemo(() => {
    const q = overrideFilter.trim().toLowerCase();
    return intentLabels
      .filter((label) => label !== routeResult.predicted_intent)
      .filter((label) => !q || label.toLowerCase().includes(q));
  }, [intentLabels, overrideFilter, routeResult.predicted_intent]);

  const meta = VERDICT_META[routeResult.action];
  const VerdictIcon = meta.Icon;
  const submitting = feedback.status === "submitting";
  const resolvedSource = handlingSource ?? deriveHandlingSource(routeResult.runtime_used);
  // Match frozen docs/CONTRACTS.md §1 and GatePrecedenceStepper/TechnicalAuditCollapsible.
  const modelTag = routeResult.model === "tuned" ? "Tuned · Calibrated" : "Rung 0 · Raw";

  const handleSubmitOverride = (e: React.FormEvent) => {
    e.preventDefault();
    if (!selectedIntent || selectedIntent === routeResult.predicted_intent) return;
    onOverride(selectedIntent, overrideNote.trim());
  };

  return (
    <section
      aria-label="Routing verdict"
      aria-live="polite"
      className={cn(
        "rounded-[2px] border bg-[var(--bg-surface)] p-4",
        meta.borderClass,
      )}
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-2">
          <span
            className={cn(
              "inline-flex items-center gap-1.5 rounded-[2px] border px-2 py-0.5 font-mono-code text-[11px] font-semibold",
              meta.badgeClass,
            )}
          >
            <VerdictIcon className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
            <span>{meta.label}</span>
          </span>
          <span className="text-xs font-medium text-[var(--ink-primary)]">
            {humanizeQueue(routeResult.queue.id, queueMap)}
          </span>
          <span className="rounded-[2px] border border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-1.5 py-0.5 font-mono-code text-[10px] font-medium text-[var(--ink-secondary)]">
            {`${routeResult.risk_tier} Risk`}
          </span>
        </div>
        <span className="font-mono-code text-[11px] tabular-nums text-[var(--ink-muted)]">
          {`${modelTag} · ${routeResult.latency_ms.toFixed(1)} ms`}
        </span>
      </div>

      <div className="mt-2.5 flex flex-wrap items-end justify-between gap-3">
        <h2 className="text-[26px] font-semibold leading-tight tracking-tight text-[var(--ink-primary)] sm:text-[30px]">
          {humanizeIntent(routeResult.predicted_intent)}
        </h2>
        <div className="flex shrink-0 items-baseline gap-2">
          <span className="font-mono-code text-[11px] text-[var(--ink-muted)]">
            Calibrated
          </span>
          <TelemetryNumber
            value={routeResult.confidence * 100}
            format={{ minimumFractionDigits: 1, maximumFractionDigits: 1 }}
            suffix="%"
            className="text-xl font-semibold text-[var(--ink-primary)]"
          />
        </div>
      </div>

      <div className="mt-1 flex flex-wrap items-center gap-x-3 gap-y-1 font-mono-code text-[11px] text-[var(--ink-muted)]">
        <span>{`Predicted Intent: ${routeResult.predicted_intent}`}</span>
        <span
          className={cn(
            "rounded-[2px] border px-1.5 py-0.5 text-[10px] font-medium",
            HANDLING_SOURCE_CLASS[resolvedSource],
          )}
        >
          {`Handling Source: ${resolvedSource}`}
        </span>
        {guardReason && guardReason !== "ok" ? <span>{`guard_reason: ${guardReason}`}</span> : null}
        <span>{`review_recommendation: ${routeResult.review_recommendation}`}</span>
        <span>{`needs_review: ${routeResult.needs_review ? "yes" : "no"}`}</span>
        {routeResult.reason_codes.length > 0 ? (
          <span>{`reason: ${routeResult.reason_codes.join(", ")}`}</span>
        ) : null}
      </div>
      <p className="mt-1.5 text-sm leading-snug text-[var(--ink-secondary)]">
        {synthesizeRationale(routeResult, policy, queueMap)}
      </p>

      {/* Quiet operator feedback actions */}
      <div className="mt-3 flex flex-wrap items-center justify-between gap-2 border-t border-[var(--border-hairline)] pt-2.5">
        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={onConfirm}
            disabled={submitting || (feedback.status === "saved" && feedback.type === "confirm")}
            className="inline-flex min-h-[40px] cursor-pointer items-center gap-1.5 rounded-[2px] border border-[var(--border-control)] bg-transparent px-3 text-xs font-medium text-[var(--ink-primary)] hover:bg-[var(--bg-subtle)] disabled:opacity-45"
          >
            {submitting && feedback.type === "confirm" ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />
            ) : (
              <Check className="h-3.5 w-3.5" aria-hidden="true" />
            )}
            <span>Confirm</span>
          </button>
          <button
            type="button"
            onClick={() => setOverrideOpen((prev) => !prev)}
            disabled={submitting}
            aria-expanded={overrideOpen}
            className="inline-flex min-h-[40px] cursor-pointer items-center gap-1.5 rounded-[2px] border border-[var(--border-control)] bg-transparent px-3 text-xs font-medium text-[var(--ink-primary)] hover:bg-[var(--bg-subtle)] disabled:opacity-45"
          >
            <Pencil className="h-3.5 w-3.5" aria-hidden="true" />
            <span>Override</span>
          </button>
        </div>

        {feedbackStats ? (
          <span
            title="Session-wide saved feedback totals across all turns"
            className="font-mono-code text-[11px] tabular-nums text-[var(--ink-muted)]"
          >
            {`${feedbackStats.confirms} confirm · ${feedbackStats.overrides} override`}
          </span>
        ) : null}
      </div>

      {overrideOpen ? (
        <form
          onSubmit={handleSubmitOverride}
          className="mt-2.5 flex flex-col gap-2 rounded-[2px] border border-[var(--border-hairline)] bg-[var(--bg-subtle)] p-2.5"
        >
          <div className="grid gap-2 sm:grid-cols-2">
            <label className="flex flex-col gap-1 text-xs text-[var(--ink-secondary)]">
              <span>Filter intents</span>
              <input
                type="search"
                value={overrideFilter}
                onChange={(e) => setOverrideFilter(e.target.value)}
                placeholder="Search intent..."
                className="min-h-[40px] rounded-[2px] border border-[var(--border-control)] bg-[var(--bg-surface)] px-2.5 text-xs text-[var(--ink-primary)]"
              />
            </label>
            <label className="flex flex-col gap-1 text-xs text-[var(--ink-secondary)]">
              <span>Corrected intent</span>
              <select
                value={selectedIntent}
                onChange={(e) => setSelectedIntent(e.target.value)}
                required
                disabled={labelMapError || intentLabels.length === 0}
                className="min-h-[40px] rounded-[2px] border border-[var(--border-control)] bg-[var(--bg-surface)] px-2 font-mono-code text-xs text-[var(--ink-primary)] disabled:opacity-50"
              >
                <option value="">
                  {labelMapError
                    ? "Failed to load label_map.json"
                    : intentLabels.length === 0
                      ? "Loading intents..."
                      : "Select intent..."}
                </option>
                {overrideOptions.map((intent) => (
                  <option key={intent} value={intent}>
                    {intent}
                  </option>
                ))}
              </select>
            </label>
          </div>
          <label className="flex flex-col gap-1 text-xs text-[var(--ink-secondary)]">
            <span>Operator note (optional — no personal data)</span>
            <input
              type="text"
              maxLength={500}
              value={overrideNote}
              onChange={(e) => setOverrideNote(e.target.value)}
              placeholder="Reason for override"
              className="min-h-[40px] rounded-[2px] border border-[var(--border-control)] bg-[var(--bg-surface)] px-2.5 text-xs text-[var(--ink-primary)]"
            />
          </label>
          <div className="flex items-center justify-end gap-2">
            <button
              type="button"
              onClick={() => setOverrideOpen(false)}
              className="min-h-[38px] cursor-pointer px-3 text-xs text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]"
            >
              Cancel
            </button>
            <EditorialButton
              type="submit"
              disabled={!selectedIntent || submitting}
              className="min-h-[38px] px-3 text-xs"
            >
              Submit Override
            </EditorialButton>
          </div>
        </form>
      ) : null}
    </section>
  );
}
