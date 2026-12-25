import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  AlertTriangle,
  Check,
  CheckCircle2,
  Loader2,
  Pencil,
  Send,
  ShieldAlert,
  X,
} from "lucide-react";
import * as m from "motion/react-m";
import { ErrorState } from "@/components/States";
import { TelemetryNumber } from "@/components/TelemetryNumber";
import { BulletSignalRail } from "@/components/console/BulletSignalRail";
import { EditorialButton } from "@/components/console/EditorialButton";
import { GatePrecedenceStepper } from "@/components/console/GatePrecedenceStepper";
import { SegmentedSwitch } from "@/components/console/SegmentedSwitch";
import { TechnicalAuditCollapsible } from "@/components/console/TechnicalAuditCollapsible";
import { CompareDiffStrip } from "@/components/triage/CompareDiffStrip";
import {
  ApiError,
  compareMessage,
  getFeedbackStats,
  getLabelMap,
  getPolicy,
  getQueueMap,
  routeMessage,
  submitFeedback,
} from "@/lib/api";
import {
  humanizeIntent,
  humanizeQueue,
  synthesizeRationale,
} from "@/lib/humanize";
import { TRIAGE_PRESETS, type TriagePreset } from "@/lib/triagePresets";
import { cn } from "@/lib/utils";
import type {
  CompareResponse,
  FeedbackStatsResponse,
  PolicyConfig,
  QueueMap,
  RouteResponse,
  RoutingAction,
} from "@/lib/types";

const MAX_TEXT_LEN = 2000;

export interface FeedbackState {
  status: "idle" | "submitting" | "saved" | "error";
  type?: "confirm" | "override";
  persisted?: boolean;
  message?: string;
}

type RunMode = "tuned" | "compare";

function TriageSkeleton() {
  return (
    <div
      role="status"
      aria-live="polite"
      aria-label="Routing message"
      className="flex flex-col gap-3"
    >
      <div className="h-[140px] animate-pulse rounded-[2px] border border-[var(--border-subtle)] bg-[var(--bg-subtle)]" />
      <div className="h-[120px] animate-pulse rounded-[2px] border border-[var(--border-subtle)] bg-[var(--bg-subtle)]" />
      <div className="h-[160px] animate-pulse rounded-[2px] border border-[var(--border-subtle)] bg-[var(--bg-subtle)]" />
    </div>
  );
}

function verdictMeta(action: RoutingAction) {
  if (action === "AUTO_ROUTE") {
    return {
      label: "Auto-Route",
      badgeClass:
        "border-[var(--verdict-auto-border)] bg-[var(--verdict-auto-bg)] text-[var(--verdict-auto-fg)]",
      stripeClass: "",
      Icon: CheckCircle2,
    };
  }
  if (action === "AGENT_ASSIST") {
    return {
      label: "Agent Assist",
      badgeClass:
        "border-[var(--verdict-assist-border)] bg-[var(--verdict-assist-bg)] text-[var(--verdict-assist-fg)]",
      stripeClass: "border-l-[3px] border-l-[var(--verdict-assist-border)]",
      Icon: AlertTriangle,
    };
  }
  return {
    label: "Human Escalate",
    badgeClass:
      "border-[var(--verdict-escalate-border)] bg-[var(--verdict-escalate-bg)] text-[var(--verdict-escalate-fg)]",
    stripeClass: "border-l-[3px] border-l-[var(--verdict-escalate-border)]",
    Icon: ShieldAlert,
  };
}

export function TriageWorkspace() {
  const [text, setText] = useState("");
  const [runMode, setRunMode] = useState<RunMode>("tuned");
  const [policy, setPolicy] = useState<PolicyConfig | null>(null);
  const [queueMap, setQueueMap] = useState<QueueMap | null>(null);
  const [intentLabels, setIntentLabels] = useState<string[]>([]);
  const [activePresetId, setActivePresetId] = useState<string | null>(null);

  const [status, setStatus] = useState<"idle" | "loading" | "success" | "error">("idle");
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [routeResult, setRouteResult] = useState<RouteResponse | null>(null);
  const [compareResult, setCompareResult] = useState<CompareResponse | null>(null);
  const [feedback, setFeedback] = useState<FeedbackState>({ status: "idle" });
  const [feedbackStats, setFeedbackStats] = useState<FeedbackStatsResponse | null>(null);
  const [lastSubmittedText, setLastSubmittedText] = useState("");
  const [labelMapError, setLabelMapError] = useState(false);

  // Override UI state
  const [overrideOpen, setOverrideOpen] = useState(false);
  const [overrideFilter, setOverrideFilter] = useState("");
  const [selectedIntent, setSelectedIntent] = useState("");
  const [overrideNote, setOverrideNote] = useState("");
  const [toastDismissed, setToastDismissed] = useState(false);

  const abortRef = useRef<AbortController | null>(null);
  const lastSubmittedRef = useRef<{ text: string; mode: RunMode } | null>(null);
  const presetRefs = useRef<(HTMLButtonElement | null)[]>([]);

  const refreshFeedbackStats = useCallback(async (signal?: AbortSignal) => {
    try {
      const stats = await getFeedbackStats({ signal });
      if (!signal?.aborted) setFeedbackStats(stats);
    } catch {
      // Non-fatal in mock mode or when stats endpoint is unavailable
    }
  }, []);

  const loadLabelMap = useCallback(async (signal?: AbortSignal) => {
    setLabelMapError(false);
    try {
      const map = await getLabelMap({ signal });
      const labels = Object.values(map.id2label).sort((a, b) => a.localeCompare(b));
      if (!signal?.aborted) setIntentLabels(labels);
    } catch {
      if (!signal?.aborted) {
        setIntentLabels([]);
        setLabelMapError(true);
      }
    }
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    getPolicy("tuned", { signal: controller.signal })
      .then((res) => setPolicy(res.policy))
      .catch(() => {
        // Non-fatal: pipeline renders cleanly without policy thresholds
      });
    getQueueMap({ signal: controller.signal })
      .then((qm) => setQueueMap(qm))
      .catch(() => {
        // Non-fatal: humanizeQueue falls back deterministically
      });
    void loadLabelMap(controller.signal);
    void refreshFeedbackStats(controller.signal);
    return () => controller.abort();
  }, [loadLabelMap, refreshFeedbackStats]);

  useEffect(() => () => abortRef.current?.abort(), []);
  useEffect(() => setToastDismissed(false), [feedback.status, feedback.message]);

  const executeRoute = useCallback(async (message: string, mode: RunMode) => {
    const trimmed = message.trim();
    if (!trimmed) return;

    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;
    lastSubmittedRef.current = { text: trimmed, mode };
    setLastSubmittedText(trimmed);

    setStatus("loading");
    setErrorMessage(null);
    setFeedback({ status: "idle" });
    setOverrideOpen(false);
    setOverrideFilter("");
    setSelectedIntent("");
    setOverrideNote("");

    try {
      if (mode === "compare") {
        const res = await compareMessage(trimmed, { signal: controller.signal });
        if (controller.signal.aborted) return;
        setCompareResult(res);
        setRouteResult(res.tuned);
      } else {
        const res = await routeMessage(
          { text: trimmed, model: "tuned" },
          { signal: controller.signal },
        );
        if (controller.signal.aborted) return;
        setCompareResult(null);
        setRouteResult(res);
      }
      setStatus("success");
    } catch (err) {
      if (err instanceof DOMException && err.name === "AbortError") return;
      if (controller.signal.aborted) return;
      setErrorMessage(
        err instanceof ApiError
          ? err.message
          : "Unable to route message. Check connection and try again.",
      );
      setStatus("error");
    }
  }, []);

  const handleSubmit = (e?: React.FormEvent) => {
    e?.preventDefault();
    void executeRoute(text, runMode);
  };

  const handlePresetClick = (preset: TriagePreset) => {
    setActivePresetId(preset.id);
    setText(preset.text);
    void executeRoute(preset.text, runMode);
  };

  const handlePresetKeyDown = (
    e: React.KeyboardEvent<HTMLButtonElement>,
    idx: number,
  ) => {
    let nextIdx: number | null = null;
    if (e.key === "ArrowDown" || e.key === "ArrowRight")
      nextIdx = (idx + 1) % TRIAGE_PRESETS.length;
    else if (e.key === "ArrowUp" || e.key === "ArrowLeft")
      nextIdx = (idx - 1 + TRIAGE_PRESETS.length) % TRIAGE_PRESETS.length;
    else if (e.key === "Home") nextIdx = 0;
    else if (e.key === "End") nextIdx = TRIAGE_PRESETS.length - 1;
    if (nextIdx === null) return;
    e.preventDefault();
    const targetPreset = TRIAGE_PRESETS[nextIdx];
    handlePresetClick(targetPreset);
    presetRefs.current[nextIdx]?.focus();
  };

  const handleModeChange = (nextMode: RunMode) => {
    setRunMode(nextMode);
    if (text.trim() && status === "success") {
      void executeRoute(text, nextMode);
    }
  };

  const handleKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if ((e.metaKey || e.ctrlKey) && e.key === "Enter") {
      e.preventDefault();
      if (text.trim()) void executeRoute(text, runMode);
    }
  };

  const handleConfirm = async () => {
    if (!routeResult) return;
    setFeedback({ status: "submitting", type: "confirm" });
    try {
      const res = await submitFeedback({
        request_id: routeResult.request_id,
        feedback_type: "confirm",
      });
      setFeedback({
        status: "saved",
        type: "confirm",
        persisted: res.persisted,
        message: res.persisted
          ? "Confirmed & persisted"
          : "Confirmed (storage disabled)",
      });
      void refreshFeedbackStats();
    } catch (err) {
      setFeedback({
        status: "error",
        type: "confirm",
        message: err instanceof ApiError ? err.message : "Failed to record confirmation.",
      });
    }
  };

  const handleOverride = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!routeResult || !selectedIntent || selectedIntent === routeResult.predicted_intent) {
      return;
    }
    setFeedback({ status: "submitting", type: "override" });
    try {
      const trimmedNote = overrideNote.trim();
      const res = await submitFeedback({
        request_id: routeResult.request_id,
        feedback_type: "override",
        corrected_intent: selectedIntent,
        ...(trimmedNote ? { note: trimmedNote } : {}),
      });
      setFeedback({
        status: "saved",
        type: "override",
        persisted: res.persisted,
        message: res.persisted
          ? `Override saved (${selectedIntent})`
          : `Override accepted (${selectedIntent})`,
      });
      setOverrideOpen(false);
      void refreshFeedbackStats();
    } catch (err) {
      setFeedback({
        status: "error",
        type: "override",
        message: err instanceof ApiError ? err.message : "Failed to record override.",
      });
    }
  };

  const overrideOptions = useMemo(() => {
    const q = overrideFilter.trim().toLowerCase();
    return intentLabels
      .filter((label) => label !== routeResult?.predicted_intent)
      .filter((label) => !q || label.toLowerCase().includes(q));
  }, [intentLabels, overrideFilter, routeResult?.predicted_intent]);

  const submitting = feedback.status === "submitting";
  const vMeta = routeResult ? verdictMeta(routeResult.action) : null;
  const VerdictIcon = vMeta?.Icon ?? CheckCircle2;

  return (
    <div className="grid grid-cols-1 gap-5 lg:grid-cols-12 lg:items-start">
      {/* Left 5 cols (42%): Input & Guided Demo Driver */}
      <div className="flex min-w-0 flex-col gap-3 rounded-[2px] border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-4 lg:col-span-5">
        <div className="flex flex-col gap-1 border-b border-[var(--border-subtle)] pb-2.5">
          <h1 className="text-[22px] font-semibold leading-tight tracking-tight text-[var(--ink-primary)]">
            Support Intent Triage
          </h1>
          <p className="text-xs text-[var(--ink-secondary)]">
            Test any banking ticket through the calibrated 3-gate routing engine.
          </p>
        </div>

        <form onSubmit={handleSubmit} className="flex flex-col gap-3">
          <div className="flex flex-col gap-1.5">
            <div className="flex items-baseline justify-between gap-2">
              <label
                htmlFor="triage-message-input"
                className="text-xs font-medium text-[var(--ink-primary)]"
              >
                Customer message
              </label>
              <span className="font-mono-code text-[11px] tabular-nums text-[var(--ink-muted)]">
                {`${text.length} / ${MAX_TEXT_LEN}`}
              </span>
            </div>
            <textarea
              id="triage-message-input"
              value={text}
              onChange={(e) => {
                setText(e.target.value);
                setActivePresetId(null);
              }}
              onKeyDown={handleKeyDown}
              maxLength={MAX_TEXT_LEN}
              placeholder="Describe a banking issue (Cmd/Ctrl+Enter to route)..."
              rows={4}
              className="min-h-[112px] w-full resize-y rounded-[2px] border border-[var(--border-control)] bg-[var(--bg-canvas)] p-2.5 text-sm text-[var(--ink-primary)] placeholder:text-[var(--ink-muted)] outline-hidden focus-visible:ring-2 focus-visible:ring-[var(--focus-ring)]"
            />
            <p className="text-[11px] text-[var(--ink-muted)]">
              Demo only — do not paste real personal data.
            </p>
          </div>

          <div className="flex flex-col gap-1">
            <SegmentedSwitch
              ariaLabel="Routing evaluation mode"
              value={runMode}
              onChange={handleModeChange}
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
            <span className="font-mono-code text-[10px] text-[var(--ink-muted)]">
              {runMode === "tuned"
                ? "Tuned (calibrated, T fit on OOF)"
                : "Tuned (calibrated, T fit on OOF) vs. Vanilla fine-tune (Rung 0, raw softmax)"}
            </span>
          </div>

          <EditorialButton
            type="submit"
            disabled={!text.trim() || status === "loading"}
            className="w-full"
          >
            {status === "loading" ? (
              <Loader2 className="h-4 w-4 animate-spin" aria-hidden="true" />
            ) : (
              <Send className="h-4 w-4" aria-hidden="true" />
            )}
            <span>{status === "loading" ? "Routing..." : "Route Message"}</span>
          </EditorialButton>
        </form>

        {/* 5 uniform full-width Scenario Cards */}
        <div className="flex flex-col gap-2 border-t border-[var(--border-subtle)] pt-3">
          <span className="text-xs font-medium text-[var(--ink-secondary)]">
            Guided Scenarios
          </span>
          <div role="radiogroup" aria-label="Guided demo scenarios" className="flex flex-col gap-1.5">
            {TRIAGE_PRESETS.map((preset, idx) => {
              const selected = activePresetId === preset.id;
              const isTabStop = selected || (activePresetId === null && idx === 0);
              return (
                <button
                  key={preset.id}
                  ref={(el) => {
                    presetRefs.current[idx] = el;
                  }}
                  type="button"
                  role="radio"
                  tabIndex={isTabStop ? 0 : -1}
                  aria-checked={selected}
                  onClick={() => handlePresetClick(preset)}
                  onKeyDown={(e) => handlePresetKeyDown(e, idx)}
                  className={cn(
                    "flex min-h-[48px] w-full cursor-pointer flex-col gap-0.5 rounded-[2px] border border-l-[3px] px-3 py-2 text-left outline-hidden transition-colors motion-reduce:transition-none focus-visible:ring-2 focus-visible:ring-[var(--focus-ring)]",
                    selected
                      ? "border-[var(--border-control)] border-l-[var(--ink-primary)] bg-[var(--bg-subtle)]"
                      : "border-[var(--border-subtle)] border-l-transparent bg-[var(--bg-canvas)] hover:border-[var(--border-control)]",
                  )}
                >
                  <div className="flex w-full items-center justify-between gap-2">
                    <div className="flex min-w-0 items-baseline gap-2">
                      <span className="font-mono-code text-[11px] tabular-nums text-[var(--ink-muted)]">
                        {preset.num}
                      </span>
                      <span className="truncate text-xs font-semibold text-[var(--ink-primary)]">
                        {preset.shortLabel}
                      </span>
                    </div>
                    <span className="shrink-0 rounded-[2px] border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-1.5 py-0.5 font-mono-code text-[10px] text-[var(--ink-secondary)]">
                      {preset.lessonTag}
                    </span>
                  </div>
                  <span className="truncate text-[11px] text-[var(--ink-muted)]">
                    {preset.text}
                  </span>
                </button>
              );
            })}
          </div>
        </div>
      </div>

      {/* Right 7 cols (58%): Live Stage */}
      <div className="flex min-w-0 flex-col gap-3 lg:col-span-7">
        {status === "idle" ? (
          <m.div
            key="idle-preview"
            initial={{ opacity: 0, y: 4 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.16 }}
            className="flex flex-col gap-3"
          >
            <GatePrecedenceStepper preview policy={policy} queueMap={queueMap} />

            <div className="grid grid-cols-1 gap-px border border-[var(--border-subtle)] bg-[var(--border-subtle)] sm:grid-cols-3">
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

            <div className="rounded-[2px] border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-4 py-6 text-center text-xs text-[var(--ink-secondary)]">
              Select a guided scenario on the left or press{" "}
              <kbd className="rounded-[2px] border border-[var(--border-control)] bg-[var(--bg-subtle)] px-1.5 py-0.5 font-mono-code text-[11px] text-[var(--ink-primary)]">
                ⌘↵
              </kbd>{" "}
              to route a custom banking message.
            </div>
          </m.div>
        ) : null}

        {status === "loading" ? <TriageSkeleton /> : null}

        {status === "error" ? (
          <ErrorState
            title="Routing request failed"
            message={errorMessage ?? "Unable to complete routing request."}
            onRetry={() => {
              const last = lastSubmittedRef.current;
              if (last) void executeRoute(last.text, last.mode);
            }}
          />
        ) : null}

        {status === "success" && routeResult && vMeta ? (
          <m.div
            key={`${routeResult.request_id}-${runMode}`}
            initial={{ opacity: 0, y: 4 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.16, ease: [0.22, 1, 0.36, 1] }}
            className="flex flex-col gap-3"
          >
            {/* Layer 1 Verdict Header */}
            <section
              aria-label="Routing verdict"
              aria-live="polite"
              className={cn(
                "rounded-[2px] border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-4",
                vMeta.stripeClass,
              )}
            >
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex flex-wrap items-center gap-2">
                  <span
                    className={cn(
                      "inline-flex items-center gap-1.5 rounded-[2px] border px-2 py-0.5 font-mono-code text-[11px] font-semibold",
                      vMeta.badgeClass,
                    )}
                  >
                    <VerdictIcon className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
                    <span>{vMeta.label}</span>
                  </span>
                  <span className="text-xs font-medium text-[var(--ink-primary)]">
                    {humanizeQueue(routeResult.queue.id, queueMap)}
                  </span>
                  <span className="rounded-[2px] border border-[var(--border-subtle)] bg-[var(--bg-subtle)] px-1.5 py-0.5 font-mono-code text-[10px] font-medium text-[var(--ink-secondary)]">
                    {`${routeResult.risk_tier} Risk`}
                  </span>
                </div>
                <span className="font-mono-code text-[11px] tabular-nums text-[var(--ink-muted)]">
                  {`${routeResult.model === "tuned" ? "Tuned · Calibrated" : "Rung 0 · Raw"} · ${routeResult.latency_ms.toFixed(1)} ms`}
                </span>
              </div>

              <div className="mt-2.5 flex flex-wrap items-end justify-between gap-3">
                <h2 className="text-[28px] font-semibold leading-tight tracking-tight text-[var(--ink-primary)] sm:text-[32px]">
                  {humanizeIntent(routeResult.predicted_intent)}
                </h2>
                <div className="flex shrink-0 items-baseline gap-2">
                  <span className="font-mono-code text-[11px] text-[var(--ink-muted)]">
                    {routeResult.model === "tuned" ? "Calibrated" : "Raw"}
                  </span>
                  <TelemetryNumber
                    value={routeResult.confidence * 100}
                    format={{ minimumFractionDigits: 1, maximumFractionDigits: 1 }}
                    suffix="%"
                    className="text-xl font-semibold text-[var(--ink-primary)]"
                  />
                </div>
              </div>
              <div className="mt-1 flex flex-wrap items-center gap-x-3 gap-y-0.5 font-mono-code text-[11px] text-[var(--ink-muted)]">
                <span>{`review_recommendation: ${routeResult.review_recommendation}`}</span>
                <span>{`needs_review: ${routeResult.needs_review ? "yes" : "no"}`}</span>
              </div>
              <p className="mt-1.5 text-sm leading-snug text-[var(--ink-secondary)]">
                {synthesizeRationale(routeResult, policy, queueMap)}
              </p>

              {/* Quiet operator feedback actions */}
              <div className="mt-3 flex flex-wrap items-center justify-between gap-2 border-t border-[var(--border-subtle)] pt-2.5">
                <div className="flex flex-wrap items-center gap-2">
                  <button
                    type="button"
                    onClick={() => void handleConfirm()}
                    disabled={submitting || (feedback.status === "saved" && feedback.type === "confirm")}
                    className="inline-flex min-h-[44px] cursor-pointer items-center gap-1.5 rounded-[2px] border border-[var(--border-control)] bg-transparent px-3 text-xs font-medium text-[var(--ink-primary)] hover:bg-[var(--bg-subtle)] disabled:opacity-45"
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
                    className="inline-flex min-h-[44px] cursor-pointer items-center gap-1.5 rounded-[2px] border border-[var(--border-control)] bg-transparent px-3 text-xs font-medium text-[var(--ink-primary)] hover:bg-[var(--bg-subtle)] disabled:opacity-45"
                  >
                    <Pencil className="h-3.5 w-3.5" aria-hidden="true" />
                    <span>Override</span>
                  </button>
                </div>

                {feedbackStats ? (
                  <span className="font-mono-code text-[11px] tabular-nums text-[var(--ink-muted)]">
                    {`${feedbackStats.confirms} confirm · ${feedbackStats.overrides} override`}
                  </span>
                ) : null}
              </div>

              {overrideOpen ? (
                <form
                  onSubmit={(e) => void handleOverride(e)}
                  className="mt-2.5 flex flex-col gap-2 rounded-[2px] border border-[var(--border-subtle)] bg-[var(--bg-subtle)] p-2.5"
                >
                  <div className="grid gap-2 sm:grid-cols-2">
                    <label className="flex flex-col gap-1 text-xs text-[var(--ink-secondary)]">
                      <span>Filter intents</span>
                      <input
                        type="search"
                        value={overrideFilter}
                        onChange={(e) => setOverrideFilter(e.target.value)}
                        placeholder="Search intent..."
                        className="min-h-[44px] rounded-[2px] border border-[var(--border-control)] bg-[var(--bg-surface)] px-2.5 text-xs text-[var(--ink-primary)]"
                      />
                    </label>
                    <label className="flex flex-col gap-1 text-xs text-[var(--ink-secondary)]">
                      <span>Corrected intent</span>
                      <select
                        value={selectedIntent}
                        onChange={(e) => setSelectedIntent(e.target.value)}
                        required
                        disabled={labelMapError || intentLabels.length === 0}
                        className="min-h-[44px] rounded-[2px] border border-[var(--border-control)] bg-[var(--bg-surface)] px-2 font-mono-code text-xs text-[var(--ink-primary)] disabled:opacity-50"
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
                      className="min-h-[44px] rounded-[2px] border border-[var(--border-control)] bg-[var(--bg-surface)] px-2.5 text-xs text-[var(--ink-primary)]"
                    />
                  </label>
                  <div className="flex items-center justify-end gap-2">
                    <button
                      type="button"
                      onClick={() => setOverrideOpen(false)}
                      className="min-h-[44px] cursor-pointer px-3 text-xs text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]"
                    >
                      Cancel
                    </button>
                    <EditorialButton
                      type="submit"
                      disabled={!selectedIntent || submitting}
                      className="px-3 text-xs"
                    >
                      Submit Override
                    </EditorialButton>
                  </div>
                </form>
              ) : null}
            </section>

            {/* Compare Baseline Diff (when compare mode active) */}
            {runMode === "compare" && compareResult ? (
              <CompareDiffStrip
                compare={compareResult}
                policy={policy}
                queueMap={queueMap}
              />
            ) : null}

            {/* 3-Gate SVG Stepper */}
            <GatePrecedenceStepper
              response={routeResult}
              policy={policy}
              queueMap={queueMap}
            />

            {/* Stephen Few Bullet Signal Rails */}
            <BulletSignalRail response={routeResult} policy={policy} />

            {/* Layer 2 Technical Audit Collapsible */}
            <TechnicalAuditCollapsible
              response={routeResult}
              requestText={lastSubmittedText}
              queueMap={queueMap}
            />
          </m.div>
        ) : null}
      </div>

      {/* Feedback Toast */}
      {!toastDismissed && (feedback.status === "saved" || feedback.status === "error") ? (
        <div
          role={feedback.status === "error" ? "alert" : "status"}
          aria-live="polite"
          className={cn(
            "fixed right-4 bottom-4 z-50 flex max-w-sm items-center gap-2 rounded-[2px] border px-3 py-2 font-mono-code text-xs font-medium",
            feedback.status === "error"
              ? "border-[var(--verdict-escalate-border)] bg-[var(--verdict-escalate-bg)] text-[var(--verdict-escalate-fg)]"
              : "border-[var(--verdict-auto-border)] bg-[var(--verdict-auto-bg)] text-[var(--verdict-auto-fg)]",
          )}
        >
          <span>
            {feedback.message ??
              (feedback.status === "error"
                ? "Feedback submission failed"
                : "Feedback recorded")}
          </span>
          <button
            type="button"
            aria-label="Dismiss notification"
            onClick={() => setToastDismissed(true)}
            className="inline-flex h-6 w-6 shrink-0 cursor-pointer items-center justify-center hover:opacity-75"
          >
            <X className="h-3.5 w-3.5" aria-hidden="true" />
          </button>
        </div>
      ) : null}
    </div>
  );
}
