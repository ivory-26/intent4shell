import { useEffect, useMemo, useState } from "react";
import {
  AlertTriangle,
  Check,
  CheckCircle2,
  Copy,
  Loader2,
  Pencil,
  ShieldAlert,
  Terminal,
  X,
} from "lucide-react";
import { AnimatePresence } from "motion/react";
import * as m from "motion/react-m";
import { TelemetryNumber } from "@/components/TelemetryNumber";
import { Button } from "@/components/ui/button";
import { getApiBaseUrl } from "@/lib/api";
import { cn } from "@/lib/utils";
import type {
  FeedbackStatsResponse,
  RiskTier,
  RouteResponse,
  RoutingAction,
} from "@/lib/types";

export interface FeedbackState {
  status: "idle" | "submitting" | "saved" | "error";
  type?: "confirm" | "override";
  persisted?: boolean;
  message?: string;
}

export interface VerdictStripProps {
  response: RouteResponse;
  requestText?: string;
  intentLabels: string[];
  labelMapError?: boolean;
  onRetryLabelMap?: () => void;
  feedback: FeedbackState;
  feedbackStats?: FeedbackStatsResponse | null;
  onConfirm: () => void;
  onOverride: (correctedIntent: string, note: string) => void;
}

function actionStyle(action: RoutingAction) {
  if (action === "AUTO_ROUTE") {
    return {
      bar: "border-l-[var(--verdict-auto-border)]",
      bg: "bg-[var(--verdict-auto-bg)]",
      fg: "text-[var(--verdict-auto-fg)]",
      border: "border-[var(--verdict-auto-border)]",
      Icon: CheckCircle2,
    };
  }
  if (action === "AGENT_ASSIST") {
    return {
      bar: "border-l-[var(--verdict-assist-border)]",
      bg: "bg-[var(--verdict-assist-bg)]",
      fg: "text-[var(--verdict-assist-fg)]",
      border: "border-[var(--verdict-assist-border)]",
      Icon: AlertTriangle,
    };
  }
  return {
    bar: "border-l-[var(--verdict-escalate-border)]",
    bg: "bg-[var(--verdict-escalate-bg)]",
    fg: "text-[var(--verdict-escalate-fg)]",
    border: "border-[var(--verdict-escalate-border)]",
    Icon: ShieldAlert,
  };
}

function riskChipClass(tier: RiskTier): string {
  if (tier === "HIGH") {
    return "border-[var(--risk-high-border)] bg-[var(--risk-high-bg)] text-[var(--risk-high-fg)]";
  }
  if (tier === "MEDIUM") {
    return "border-[var(--risk-medium-border)] bg-[var(--risk-medium-bg)] text-[var(--risk-medium-fg)]";
  }
  return "border-[var(--risk-low-border)] bg-[var(--risk-low-bg)] text-[var(--risk-low-fg)]";
}

export function VerdictStrip({
  response,
  requestText = "",
  intentLabels,
  labelMapError = false,
  onRetryLabelMap,
  feedback,
  feedbackStats,
  onConfirm,
  onOverride,
}: VerdictStripProps) {
  const [overrideOpen, setOverrideOpen] = useState(false);
  const [filter, setFilter] = useState("");
  const [selectedIntent, setSelectedIntent] = useState("");
  const [note, setNote] = useState("");
  const [copied, setCopied] = useState<"json" | "curl" | null>(null);
  const [toastDismissed, setToastDismissed] = useState(false);

  useEffect(() => {
    setToastDismissed(false);
  }, [feedback.status, feedback.message]);

  useEffect(() => {
    setOverrideOpen(false);
    setFilter("");
    setSelectedIntent("");
    setNote("");
    setCopied(null);
  }, [response.request_id, response.model]);

  const handleCopy = async (kind: "json" | "curl") => {
    const apiBase = getApiBaseUrl() || "http://localhost:8000";
    const content =
      kind === "json"
        ? JSON.stringify(response, null, 2)
        : `curl -X POST ${apiBase}/v1/route -H "Content-Type: application/json" -d '${JSON.stringify({ text: requestText || response.predicted_intent, model: response.model }).replace(/'/g, "'\\''")}'`;
    try {
      await navigator.clipboard.writeText(content);
      setCopied(kind);
      window.setTimeout(() => setCopied(null), 1600);
    } catch {
      // Clipboard API unavailable in restricted contexts
    }
  };

  const overrideOptions = useMemo(() => {
    const q = filter.trim().toLowerCase();
    return intentLabels
      .filter((label) => label !== response.predicted_intent)
      .filter((label) => !q || label.toLowerCase().includes(q));
  }, [intentLabels, filter, response.predicted_intent]);

  const style = actionStyle(response.action);
  const VerdictIcon = style.Icon;
  const submitting = feedback.status === "submitting";

  const handleSubmitOverride = (e: React.FormEvent) => {
    e.preventDefault();
    if (!selectedIntent || selectedIntent === response.predicted_intent) return;
    onOverride(selectedIntent, note.trim());
  };

  return (
    <div className="rounded-[var(--radius-xs)] border border-[var(--border-hairline)] bg-[var(--bg-surface)]">
      <AnimatePresence mode="wait">
        <m.div
          key={`${response.request_id}-${response.model}`}
          initial={{ opacity: 0, y: 4 }}
          animate={{ opacity: 1, y: 0 }}
          exit={{ opacity: 0, y: -4 }}
          transition={{ duration: 0.16, ease: [0.22, 1, 0.36, 1] }}
          className={cn("border-l-[3px] p-3 sm:p-4", style.bar)}
        >
          <div
            aria-live="polite"
            aria-atomic="true"
            className="flex flex-wrap items-start justify-between gap-3"
          >
            <div className="flex min-w-0 flex-1 flex-col gap-1.5">
              <div className="flex flex-wrap items-center gap-2">
                <span
                  className={cn(
                    "inline-flex items-center gap-1.5 rounded-[var(--radius-xs)] border px-2 py-0.5 font-mono-code text-[12px] font-semibold",
                    style.bg,
                    style.fg,
                    style.border,
                  )}
                >
                  <VerdictIcon className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
                  <span>{response.action}</span>
                </span>
                <span
                  className={cn(
                    "inline-flex items-center rounded-[var(--radius-xs)] border px-2 py-0.5 font-mono-code text-[12px] font-medium",
                    riskChipClass(response.risk_tier),
                  )}
                >
                  {`${response.risk_tier} RISK`}
                </span>
                <span className="font-mono-code text-[12px] text-[var(--ink-muted)]">
                  {`needs_review: ${response.needs_review ? "yes" : "no"}`}
                </span>
                <span className="font-mono-code text-[12px] text-[var(--ink-muted)]">
                  {response.model === "tuned"
                    ? "Tuned (calibrated, T fit on OOF)"
                    : "Vanilla fine-tune (Rung 0, raw softmax)"}
                </span>
              </div>

              <div className="flex flex-wrap items-baseline gap-x-2.5 gap-y-0.5">
                <span className="font-mono-code text-sm font-semibold text-[var(--ink-primary)] break-all">
                  {response.predicted_intent}
                </span>
                <span className="text-xs text-[var(--ink-secondary)]">
                  {response.queue.name}
                </span>
              </div>

              <p className="text-xs leading-snug text-[var(--ink-secondary)]">
                {response.explanation}
              </p>
            </div>

            <div className="flex shrink-0 items-baseline gap-5 sm:flex-col sm:items-end sm:gap-1">
              <div className="flex flex-col sm:items-end">
                <span className="text-[12px] text-[var(--ink-muted)]">
                  Confidence
                </span>
                <TelemetryNumber
                  value={response.confidence * 100}
                  format={{ minimumFractionDigits: 1, maximumFractionDigits: 1 }}
                  suffix="%"
                  className="text-lg font-semibold text-[var(--ink-primary)] leading-tight"
                />
              </div>
              <div className="flex flex-col sm:items-end">
                <span className="text-[12px] text-[var(--ink-muted)]">
                  Latency
                </span>
                <TelemetryNumber
                  value={response.latency_ms}
                  format={{ minimumFractionDigits: 1, maximumFractionDigits: 1 }}
                  suffix=" ms"
                  className="text-xs font-medium text-[var(--ink-secondary)]"
                />
              </div>
            </div>
          </div>

          <div className="mt-3 flex flex-wrap items-center justify-between gap-2 border-t border-[var(--border-hairline)] pt-2.5">
            <div className="flex flex-wrap items-center gap-2">
              <Button
                type="button"
                variant="outline"
                onClick={onConfirm}
                disabled={submitting || (feedback.status === "saved" && feedback.type === "confirm")}
                className="min-h-[44px] px-3 text-xs"
              >
                {submitting && feedback.type === "confirm" ? (
                  <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />
                ) : (
                  <Check className="h-3.5 w-3.5" aria-hidden="true" />
                )}
                <span>Confirm</span>
              </Button>

              <Button
                type="button"
                variant="outline"
                onClick={() => setOverrideOpen((prev) => !prev)}
                disabled={submitting}
                aria-expanded={overrideOpen}
                className="min-h-[44px] px-3 text-xs"
              >
                <Pencil className="h-3.5 w-3.5" aria-hidden="true" />
                <span>Override</span>
              </Button>

              <Button
                type="button"
                variant="ghost"
                onClick={() => void handleCopy("json")}
                className="min-h-[44px] px-2.5 text-xs"
              >
                <Copy className="h-3.5 w-3.5" aria-hidden="true" />
                <span>{copied === "json" ? "Copied JSON" : "Copy JSON"}</span>
              </Button>

              <Button
                type="button"
                variant="ghost"
                onClick={() => void handleCopy("curl")}
                className="min-h-[44px] px-2.5 text-xs"
              >
                <Terminal className="h-3.5 w-3.5" aria-hidden="true" />
                <span>{copied === "curl" ? "Copied curl" : "Copy curl"}</span>
              </Button>
            </div>

            <div className="flex flex-wrap items-center gap-2 text-[12px]">
              {feedbackStats ? (
                <span className="font-mono-code text-[var(--ink-muted)]">
                  {`stats: ${feedbackStats.confirms} confirm · ${feedbackStats.overrides} override`}
                </span>
              ) : null}
            </div>
          </div>

          {!toastDismissed && (feedback.status === "saved" || feedback.status === "error") ? (
            <div
              role={feedback.status === "error" ? "alert" : "status"}
              aria-live="polite"
              className={cn(
                "fixed right-4 bottom-4 z-50 flex max-w-sm items-center gap-2 rounded-[var(--radius-xs)] border px-3 py-2 font-mono-code text-[12px] font-medium",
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
                className="inline-flex h-6 w-6 shrink-0 items-center justify-center rounded-[var(--radius-xs)] hover:opacity-75 cursor-pointer"
              >
                <X className="h-3.5 w-3.5" aria-hidden="true" />
              </button>
            </div>
          ) : null}

          {overrideOpen ? (
            <form
              onSubmit={handleSubmitOverride}
              className="mt-2.5 flex flex-col gap-2 rounded-[var(--radius-xs)] border border-[var(--border-hairline)] bg-[var(--bg-subtle)] p-2.5"
            >
              <div className="grid gap-2 sm:grid-cols-2">
                <label className="flex flex-col gap-1 text-[12px] text-[var(--ink-secondary)]">
                  <span>Filter intents (77 BANKING77)</span>
                  <input
                    type="search"
                    value={filter}
                    onChange={(e) => setFilter(e.target.value)}
                    placeholder="Search intent..."
                    className="min-h-[44px] rounded-[var(--radius-xs)] border border-[var(--border-control)] bg-[var(--bg-surface)] px-2.5 text-xs text-[var(--ink-primary)]"
                  />
                </label>
                <label className="flex flex-col gap-1 text-[12px] text-[var(--ink-secondary)]">
                  <span>Corrected intent</span>
                  <select
                    value={selectedIntent}
                    onChange={(e) => setSelectedIntent(e.target.value)}
                    required
                    disabled={labelMapError || intentLabels.length === 0}
                    className="min-h-[44px] rounded-[var(--radius-xs)] border border-[var(--border-control)] bg-[var(--bg-surface)] px-2 font-mono-code text-xs text-[var(--ink-primary)] disabled:opacity-50"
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
                  {labelMapError && onRetryLabelMap ? (
                    <button
                      type="button"
                      onClick={onRetryLabelMap}
                      className="self-start text-[12px] underline text-[var(--ink-primary)] cursor-pointer"
                    >
                      Retry loading 77 intents
                    </button>
                  ) : null}
                </label>
              </div>
              <label className="flex flex-col gap-1 text-[12px] text-[var(--ink-secondary)]">
                <span>Operator note (optional, max 500 chars — do not include PII)</span>
                <input
                  type="text"
                  maxLength={500}
                  value={note}
                  onChange={(e) => setNote(e.target.value)}
                  placeholder="Reason for override"
                  className="min-h-[44px] rounded-[var(--radius-xs)] border border-[var(--border-control)] bg-[var(--bg-surface)] px-2.5 text-xs text-[var(--ink-primary)]"
                />
              </label>
              <div className="flex items-center justify-end gap-2">
                <Button
                  type="button"
                  variant="ghost"
                  onClick={() => setOverrideOpen(false)}
                  className="min-h-[44px] px-3 text-xs"
                >
                  Cancel
                </Button>
                <Button
                  type="submit"
                  disabled={!selectedIntent || submitting}
                  className="min-h-[44px] px-3 text-xs"
                >
                  {submitting && feedback.type === "override" ? (
                    <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />
                  ) : null}
                  <span>Submit override</span>
                </Button>
              </div>
            </form>
          ) : null}
        </m.div>
      </AnimatePresence>
    </div>
  );
}
