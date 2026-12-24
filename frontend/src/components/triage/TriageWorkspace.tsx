import { useCallback, useEffect, useRef, useState } from "react";
import { Loader2, Send } from "lucide-react";
import * as m from "motion/react-m";
import { EmptyState, ErrorState } from "@/components/States";
import { CompareDiffStrip } from "@/components/triage/CompareDiffStrip";
import { ProbabilityLedger } from "@/components/triage/ProbabilityLedger";
import { RoutingPipelineSvg } from "@/components/triage/RoutingPipelineSvg";
import {
  VerdictStrip,
  type FeedbackState,
} from "@/components/triage/VerdictStrip";
import {
  ApiError,
  compareMessage,
  getFeedbackStats,
  getLabelMap,
  getPolicy,
  routeMessage,
  submitFeedback,
} from "@/lib/api";
import { TRIAGE_PRESETS, type TriagePreset } from "@/lib/triagePresets";
import { cn } from "@/lib/utils";
import type {
  CompareResponse,
  FeedbackStatsResponse,
  PolicyConfig,
  RouteResponse,
} from "@/lib/types";

const MAX_TEXT_LEN = 2000;

type RunMode = "tuned" | "compare";

function TriageSkeleton() {
  return (
    <div
      role="status"
      aria-live="polite"
      aria-label="Routing message"
      className="flex flex-col gap-3"
    >
      <div className="h-[132px] animate-pulse rounded-[var(--radius-xs)] border border-[var(--border-hairline)] bg-[var(--bg-subtle)]" />
      <div className="h-[118px] animate-pulse rounded-[var(--radius-xs)] border border-[var(--border-hairline)] bg-[var(--bg-subtle)]" />
      <div className="h-[146px] animate-pulse rounded-[var(--radius-xs)] border border-[var(--border-hairline)] bg-[var(--bg-subtle)]" />
    </div>
  );
}

export function TriageWorkspace() {
  const [text, setText] = useState("");
  const [runMode, setRunMode] = useState<RunMode>("tuned");
  const [policy, setPolicy] = useState<PolicyConfig | null>(null);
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

  const abortRef = useRef<AbortController | null>(null);
  const lastSubmittedRef = useRef<{ text: string; mode: RunMode } | null>(null);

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
      const labels = Object.values(map.id2label).sort((a, b) =>
        a.localeCompare(b),
      );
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
    void loadLabelMap(controller.signal);
    void refreshFeedbackStats(controller.signal);
    return () => controller.abort();
  }, [loadLabelMap, refreshFeedbackStats]);

  useEffect(() => {
    return () => {
      abortRef.current?.abort();
    };
  }, []);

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
      const msg =
        err instanceof ApiError
          ? err.message
          : "Unable to route message. Check connection and try again.";
      setErrorMessage(msg);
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

  const handleModeChange = (nextMode: RunMode) => {
    setRunMode(nextMode);
    if (text.trim() && status === "success") {
      void executeRoute(text, nextMode);
    }
  };

  const handleKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if ((e.metaKey || e.ctrlKey) && e.key === "Enter") {
      e.preventDefault();
      if (text.trim()) {
        void executeRoute(text, runMode);
      }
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
      const message =
        err instanceof ApiError
          ? err.message
          : "Failed to record confirmation.";
      setFeedback({ status: "error", type: "confirm", message });
    }
  };

  const handleOverride = async (correctedIntent: string, note: string) => {
    if (!routeResult) return;
    setFeedback({ status: "submitting", type: "override" });
    try {
      const res = await submitFeedback({
        request_id: routeResult.request_id,
        feedback_type: "override",
        corrected_intent: correctedIntent,
        ...(note ? { note } : {}),
      });
      setFeedback({
        status: "saved",
        type: "override",
        persisted: res.persisted,
        message: res.persisted
          ? `Override saved (${correctedIntent})`
          : `Override accepted (${correctedIntent})`,
      });
      void refreshFeedbackStats();
    } catch (err) {
      const message =
        err instanceof ApiError ? err.message : "Failed to record override.";
      setFeedback({ status: "error", type: "override", message });
    }
  };

  return (
    <div className="grid grid-cols-1 gap-5 lg:grid-cols-12 lg:items-start">
      {/* Left 5 cols: Triage Composer */}
      <div className="flex min-w-0 flex-col gap-3 rounded-[var(--radius-xs)] border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-4 lg:col-span-5">
        <div className="flex flex-col gap-1 border-b border-[var(--border-hairline)] pb-2.5">
          <h1 className="text-[22px] font-semibold tracking-tight text-[var(--ink-primary)] leading-tight">
            Support Intent Triage
          </h1>
          <p className="text-xs text-[var(--ink-secondary)]">
            Route a BANKING77 support message through the calibrated 3-gate precedence policy.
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
              <span className="font-mono-code text-[12px] text-[var(--ink-muted)]">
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
              className="min-h-[88px] w-full resize-y rounded-[var(--radius-xs)] border border-[var(--border-control)] bg-[var(--bg-canvas)] p-2.5 text-sm text-[var(--ink-primary)] placeholder:text-[var(--ink-muted)] md:min-h-[108px]"
            />
          </div>

          <div
            role="group"
            aria-label="Routing evaluation mode"
            className="grid grid-cols-2 rounded-[var(--radius-xs)] border border-[var(--border-control)] bg-[var(--bg-subtle)] p-0.5"
          >
            <button
              type="button"
              aria-pressed={runMode === "tuned"}
              aria-label="Tuned (calibrated, T fit on OOF)"
              onClick={() => handleModeChange("tuned")}
              className={cn(
                "min-h-[44px] rounded-[var(--radius-xs)] px-2.5 py-1 text-left text-xs font-medium cursor-pointer",
                runMode === "tuned"
                  ? "bg-[var(--bg-surface)] text-[var(--ink-primary)] border border-[var(--border-hairline)]"
                  : "text-[var(--ink-secondary)] hover:text-[var(--ink-primary)] border border-transparent",
              )}
            >
              <span className="block leading-tight">Tuned</span>
              <span className="block text-[11px] font-normal text-[var(--ink-muted)] leading-tight truncate">
                calibrated, T fit on OOF
              </span>
            </button>
            <button
              type="button"
              aria-pressed={runMode === "compare"}
              aria-label="Compare vs Vanilla fine-tune (Rung 0, raw softmax)"
              onClick={() => handleModeChange("compare")}
              className={cn(
                "min-h-[44px] rounded-[var(--radius-xs)] px-2.5 py-1 text-left text-xs font-medium cursor-pointer",
                runMode === "compare"
                  ? "bg-[var(--bg-surface)] text-[var(--ink-primary)] border border-[var(--border-hairline)]"
                  : "text-[var(--ink-secondary)] hover:text-[var(--ink-primary)] border border-transparent",
              )}
            >
              <span className="block leading-tight">Compare Baseline</span>
              <span className="block text-[11px] font-normal text-[var(--ink-muted)] leading-tight">
                Vanilla fine-tune (Rung 0, raw softmax)
              </span>
            </button>
          </div>

          <m.button
            type="submit"
            whileTap={{ scale: 0.985 }}
            disabled={!text.trim() || status === "loading"}
            className="inline-flex min-h-[44px] w-full items-center justify-center gap-2 rounded-[var(--radius-xs)] border border-[var(--bg-inverse)] bg-[var(--bg-inverse)] px-4 text-sm font-medium text-[var(--ink-inverse)] cursor-pointer disabled:pointer-events-none disabled:opacity-50"
          >
            {status === "loading" ? (
              <Loader2 className="h-4 w-4 animate-spin" aria-hidden="true" />
            ) : (
              <Send className="h-4 w-4" aria-hidden="true" />
            )}
            <span>{status === "loading" ? "Routing..." : "Route message"}</span>
          </m.button>
        </form>

        <div className="flex flex-col gap-2 border-t border-[var(--border-hairline)] pt-3">
          <div className="flex items-baseline justify-between gap-2">
            <span className="text-[12px] font-medium text-[var(--ink-secondary)]">
              Scenario presets (docs/DEMO_SCRIPT.md)
            </span>
            <span className="font-mono-code text-[11px] text-[var(--ink-muted)]">
              verify on val
            </span>
          </div>
          <div className="flex flex-wrap gap-1.5">
            {TRIAGE_PRESETS.map((preset) => {
              const selected = activePresetId === preset.id;
              return (
                <button
                  key={preset.id}
                  type="button"
                  onClick={() => handlePresetClick(preset)}
                  className={cn(
                    "min-h-[44px] rounded-[var(--radius-xs)] border px-2.5 py-1.5 text-left text-xs cursor-pointer",
                    selected
                      ? "border-[var(--ink-primary)] bg-[var(--bg-inverse)] text-[var(--ink-inverse)]"
                      : "border-[var(--border-hairline)] bg-[var(--bg-canvas)] text-[var(--ink-primary)] hover:border-[var(--border-control)]",
                  )}
                >
                  <span className="block font-medium leading-tight">
                    {preset.shortLabel}
                  </span>
                  <span
                    className={cn(
                      "block font-mono-code text-[12px] leading-tight",
                      selected
                        ? "text-[var(--ink-inverse)] opacity-80"
                        : "text-[var(--ink-muted)]",
                    )}
                  >
                    {preset.categoryLabel}
                  </span>
                </button>
              );
            })}
          </div>
        </div>
      </div>

      {/* Right 7 cols: Live Output Stack */}
      <div className="flex min-w-0 flex-col gap-3 lg:col-span-7">
        {status === "idle" ? (
          <EmptyState
            title="Ready to route"
            description="Enter a customer support message or choose one of the five scenario presets on the left to inspect calibrated confidence, 3-gate precedence, Top-3 intents, and baseline comparisons."
          />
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

        {status === "success" && routeResult ? (
          <>
            <VerdictStrip
              response={routeResult}
              requestText={lastSubmittedText}
              intentLabels={intentLabels}
              labelMapError={labelMapError}
              onRetryLabelMap={() => void loadLabelMap()}
              feedback={feedback}
              feedbackStats={feedbackStats}
              onConfirm={() => void handleConfirm()}
              onOverride={(intent, note) => void handleOverride(intent, note)}
            />
            <RoutingPipelineSvg response={routeResult} policy={policy} />
            <ProbabilityLedger response={routeResult} />
            {runMode === "compare" && compareResult ? (
              <CompareDiffStrip compare={compareResult} />
            ) : null}
          </>
        ) : null}
      </div>
    </div>
  );
}
