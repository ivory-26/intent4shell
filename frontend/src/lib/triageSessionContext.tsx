import { createContext, useCallback, useContext, useEffect, useRef, useState, type ReactNode } from "react";
import { buildCustomerSupportReply, buildNegatedGuardReply, deriveHandlingSource } from "@/components/triage/triageChatReplies";
import type { ChatTurn, FeedbackState, RunMode } from "@/components/triage/triageChat.types";
import { ApiError, compareMessage, getFeedbackStats, getLabelMap, getPolicy, getQueueMap, routeMessage, submitFeedback } from "@/lib/api";
import type { FeedbackStatsResponse, PolicyConfig, QueueMap } from "@/lib/types";

const IDLE_FEEDBACK: FeedbackState = { status: "idle" };

function nextTurnId(turnNumber: number): string {
  return `turn-${turnNumber}-${Date.now()}`;
}

export interface TriageSessionValue {
  turns: readonly ChatTurn[]; selectedTurn: ChatTurn | null; isLatestTurn: boolean;
  isSending: boolean; draftText: string; runMode: RunMode; unseenTriageCount: number;
  policy: PolicyConfig | null; queueMap: QueueMap | null; intentLabels: readonly string[];
  labelMapError: boolean; feedbackStats: FeedbackStatsResponse | null;
  activeFeedback: FeedbackState; compareLoading: boolean;
  toast: { turnId: string; state: FeedbackState } | null;
  setDraftText: (value: string) => void; dismissToast: () => void;
  sendCustomerMessage: (rawMessage: string) => void; retryTurn: (turnId: string) => void;
  changeMode: (nextMode: RunMode) => void; retryCompare: (turnId: string) => void;
  selectTurn: (turnId: string) => void; resetChat: () => void;
  confirmSelectedTurn: () => Promise<void>;
  overrideSelectedTurn: (correctedIntent: string, note: string) => Promise<void>;
  markTriageViewed: () => void;
}

const TriageSessionContext = createContext<TriageSessionValue | null>(null);

export interface TriageSessionProviderProps {
  /** Active top-level tab used to track unread completions while away from Triage. */
  activeTab: string;
  children: ReactNode;
}

export function TriageSessionProvider({ activeTab, children }: TriageSessionProviderProps) {
  const [turns, setTurns] = useState<ChatTurn[]>([]);
  const [selectedTurnId, setSelectedTurnId] = useState<string | null>(null);
  const [draftText, setDraftText] = useState("");
  const [runMode, setRunMode] = useState<RunMode>("tuned");
  const [unseenTriageCount, setUnseenTriageCount] = useState(0);

  const [policy, setPolicy] = useState<PolicyConfig | null>(null);
  const [queueMap, setQueueMap] = useState<QueueMap | null>(null);
  const [intentLabels, setIntentLabels] = useState<string[]>([]);
  const [labelMapError, setLabelMapError] = useState(false);

  const [feedbackByTurn, setFeedbackByTurn] = useState<Record<string, FeedbackState>>({});
  const [feedbackStats, setFeedbackStats] = useState<FeedbackStatsResponse | null>(null);
  const [toast, setToast] = useState<{ turnId: string; state: FeedbackState } | null>(null);
  const [compareLoadingId, setCompareLoadingId] = useState<string | null>(null);

  const routeAbortRef = useRef<AbortController | null>(null);
  const compareAbortRef = useRef<AbortController | null>(null);
  const turnSeqRef = useRef(0);
  // Mirror latest queueMap and activeTab in refs so async completions stay race-safe.
  const queueMapRef = useRef<QueueMap | null>(null);
  const activeTabRef = useRef(activeTab);
  const policyVersionRef = useRef<string | null>(null);
  queueMapRef.current = queueMap;
  activeTabRef.current = activeTab;

  const refreshPolicy = useCallback((signal?: AbortSignal) => {
    getPolicy("tuned", { signal })
      .then((res) => {
        if (signal?.aborted) return;
        policyVersionRef.current = res.policy_overridden ? res.overlay_version : res.policy.model_version;
        setPolicy(res.policy);
      })
      .catch(() => { /* Non-fatal: preview still renders without threshold overlays. */ });
  }, []);

  const markTriageViewed = useCallback(() => setUnseenTriageCount(0), []);

  // Clear the unread badge automatically whenever the operator enters the Triage tab.
  useEffect(() => {
    if (activeTab === "triage") setUnseenTriageCount(0);
  }, [activeTab]);

  const refreshFeedbackStats = useCallback(async (signal?: AbortSignal) => {
    try {
      const stats = await getFeedbackStats({ signal });
      if (!signal?.aborted) setFeedbackStats(stats);
    } catch {
      // Non-fatal in mock mode or when feedback storage is disabled.
    }
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    refreshPolicy(controller.signal);
    getQueueMap({ signal: controller.signal })
      .then((qm) => setQueueMap(qm))
      .catch(() => { /* Non-fatal: humanizeQueue falls back deterministically. */ });
    getLabelMap({ signal: controller.signal })
      .then((map) => {
        if (!controller.signal.aborted) {
          setIntentLabels(Object.values(map.id2label).sort((a, b) => a.localeCompare(b)));
          setLabelMapError(false);
        }
      })
      .catch(() => {
        if (!controller.signal.aborted) {
          setIntentLabels([]);
          setLabelMapError(true);
        }
      });
    void refreshFeedbackStats(controller.signal);
    return () => controller.abort();
  }, [refreshFeedbackStats, refreshPolicy]);

  useEffect(() => () => {
    routeAbortRef.current?.abort();
    compareAbortRef.current?.abort();
  }, []);

  const selectedTurn = turns.find((t) => t.id === selectedTurnId) ?? turns[turns.length - 1] ?? null;
  const isLatestTurn =
    selectedTurn !== null && turns.length > 0 && selectedTurn.id === turns[turns.length - 1].id;
  const isSending = turns.some((t) => t.status === "sending");

  const updateTurn = useCallback((turnId: string, patch: (turn: ChatTurn) => ChatTurn) => {
    setTurns((prev) => prev.map((t) => (t.id === turnId ? patch(t) : t)));
  }, []);

  const executeTurnRequest = useCallback(
    async (turnId: string, message: string, mode: RunMode) => {
      routeAbortRef.current?.abort();
      const controller = new AbortController();
      routeAbortRef.current = controller;

      try {
        if (mode === "compare") {
          const res = await compareMessage(message, { signal: controller.signal });
          if (controller.signal.aborted) return;
          if (res.tuned.policy_version !== policyVersionRef.current) refreshPolicy();
          updateTurn(turnId, (t) => ({
            ...t, status: "ready", tunedResult: res.tuned, baselineResult: res.baseline,
            compareResult: res, botReply: buildCustomerSupportReply(res.tuned, queueMapRef.current, message),
            handlingSource: deriveHandlingSource(res.tuned.runtime_used, message),
            guardReason: "ok", errorMessage: null, compareError: null,
          }));
        } else {
          const res = await routeMessage({ text: message, model: "tuned" }, { signal: controller.signal });
          if (controller.signal.aborted) return;
          if (res.policy_version !== policyVersionRef.current) refreshPolicy();
          updateTurn(turnId, (t) => ({
            ...t, status: "ready", tunedResult: res, baselineResult: null, compareResult: null,
            botReply: buildCustomerSupportReply(res, queueMapRef.current, message),
            handlingSource: deriveHandlingSource(res.runtime_used, message),
            guardReason: "ok", errorMessage: null, compareError: null,
          }));
        }
        // Increment unseen counter only when the user is away from Triage.
        if (activeTabRef.current !== "triage") setUnseenTriageCount((n) => n + 1);
      } catch (err) {
        if (err instanceof DOMException && err.name === "AbortError") return;
        if (controller.signal.aborted) return;
        // Pre-inference offline negation returns HTTP 422 with handling_mode=deterministic_negated.
        if (err instanceof ApiError && err.status === 422 && err.details?.handling_mode === "deterministic_negated") {
          const reason = typeof err.details.guard_reason === "string" ? err.details.guard_reason : "blocked";
          updateTurn(turnId, (t) => ({
            ...t, status: "negated", tunedResult: null, baselineResult: null, compareResult: null,
            botReply: buildNegatedGuardReply(reason, err.message),
            handlingSource: "deterministic_negated", guardReason: reason,
            errorMessage: null, compareError: null,
          }));
          if (activeTabRef.current !== "triage") setUnseenTriageCount((n) => n + 1);
          return;
        }
        const msg =
          err instanceof ApiError
            ? err.message
            : "Unable to send your message right now. Please try again.";
        updateTurn(turnId, (t) => ({ ...t, status: "error", errorMessage: msg }));
      }
    },
    [refreshPolicy, updateTurn],
  );

  // Lazily fetch baseline comparison when switching to Compare on a tuned-only turn.
  const fetchCompareForTurn = useCallback(
    async (turn: ChatTurn) => {
      compareAbortRef.current?.abort();
      const controller = new AbortController();
      compareAbortRef.current = controller;
      setCompareLoadingId(turn.id);
      updateTurn(turn.id, (t) => ({ ...t, compareError: null }));

      try {
        const res = await compareMessage(turn.customerText, { signal: controller.signal });
        if (controller.signal.aborted) return;
        if (res.tuned.policy_version !== policyVersionRef.current) refreshPolicy();
        updateTurn(turn.id, (t) => ({
          ...t,
          baselineResult: res.baseline,
          compareResult: res,
          compareError: null,
        }));
      } catch (err) {
        if (err instanceof DOMException && err.name === "AbortError") return;
        if (controller.signal.aborted) return;
        const msg =
          err instanceof ApiError
            ? err.message
            : "Unable to load baseline comparison for this turn.";
        updateTurn(turn.id, (t) => ({ ...t, compareError: msg }));
      } finally {
        if (!controller.signal.aborted) setCompareLoadingId(null);
      }
    },
    [refreshPolicy, updateTurn],
  );

  const cancelSendingExcept = (keepId?: string) => (prev: ChatTurn[]) =>
    prev.map((t) =>
      t.id !== keepId && t.status === "sending"
        ? { ...t, status: "error" as const, errorMessage: "Cancelled when a newer message was sent." }
        : t,
    );

  const sendCustomerMessage = useCallback(
    (rawMessage: string) => {
      const trimmed = rawMessage.trim();
      if (!trimmed) return;
      const turnNumber = (turnSeqRef.current += 1);
      const id = nextTurnId(turnNumber);
      const pendingTurn: ChatTurn = {
        id, turnNumber, customerText: trimmed, timestamp: new Date().toISOString(),
        status: "sending", botReply: null, tunedResult: null, baselineResult: null,
        compareResult: null, errorMessage: null, compareError: null,
      };
      compareAbortRef.current?.abort();
      setCompareLoadingId(null);
      setDraftText("");
      setTurns((prev) => [...cancelSendingExcept()(prev), pendingTurn]);
      setSelectedTurnId(id);
      void executeTurnRequest(id, trimmed, runMode);
    },
    [executeTurnRequest, runMode],
  );

  // Cancel any other in-flight turn before retrying so isSending never stays stuck true.
  const retryTurn = (turnId: string) => {
    const target = turns.find((t) => t.id === turnId);
    if (!target) return;
    compareAbortRef.current?.abort();
    setCompareLoadingId(null);
    setSelectedTurnId(turnId);
    setTurns((prev) =>
      cancelSendingExcept(turnId)(prev).map((t) =>
        t.id === turnId ? { ...t, status: "sending" as const, errorMessage: null } : t,
      ),
    );
    void executeTurnRequest(turnId, target.customerText, runMode);
  };

  // Auto-fetch baseline comparison when selected turn is ready (handles toggle-while-sending).
  useEffect(() => {
    if (
      runMode === "compare" && selectedTurn?.status === "ready" &&
      !selectedTurn.compareResult && !selectedTurn.compareError &&
      compareLoadingId !== selectedTurn.id
    ) {
      void fetchCompareForTurn(selectedTurn);
    }
  }, [runMode, selectedTurn, compareLoadingId, fetchCompareForTurn]);

  const changeMode = (nextMode: RunMode) => setRunMode(nextMode);
  const selectTurn = (turnId: string) => setSelectedTurnId(turnId);
  const retryCompare = (turnId: string) => {
    const target = turns.find((t) => t.id === turnId);
    if (target) void fetchCompareForTurn(target);
  };

  const resetChat = () => {
    routeAbortRef.current?.abort();
    compareAbortRef.current?.abort();
    // Reset monotonic turn counter so the next conversation restarts cleanly at Turn #1.
    turnSeqRef.current = 0;
    setCompareLoadingId(null);
    setTurns([]);
    setSelectedTurnId(null);
    setDraftText("");
    setUnseenTriageCount(0);
    setFeedbackByTurn({});
    setToast(null);
  };

  const submitTurnFeedback = async (
    type: "confirm" | "override",
    correctedIntent?: string,
    note?: string,
  ) => {
    if (!selectedTurn?.tunedResult) return;
    const turnId = selectedTurn.id;
    const setStatus = (state: FeedbackState) => {
      setFeedbackByTurn((prev) => ({ ...prev, [turnId]: state }));
      if (state.status === "saved" || state.status === "error") setToast({ turnId, state });
    };
    setStatus({ status: "submitting", type });
    try {
      const payload =
        type === "override" && correctedIntent
          ? {
              request_id: selectedTurn.tunedResult.request_id,
              feedback_type: "override" as const,
              corrected_intent: correctedIntent,
              ...(note ? { note } : {}),
            }
          : { request_id: selectedTurn.tunedResult.request_id, feedback_type: "confirm" as const };
      const res = await submitFeedback(payload);
      const message =
        type === "override" && correctedIntent
          ? res.persisted ? `Override saved (${correctedIntent})` : `Override accepted (${correctedIntent})`
          : res.persisted ? "Confirmed & persisted" : "Confirmed (storage disabled)";
      setStatus({ status: "saved", type, persisted: res.persisted, message });
      void refreshFeedbackStats();
    } catch (err) {
      setStatus({
        status: "error",
        type,
        message: err instanceof ApiError ? err.message : `Failed to record ${type}.`,
      });
    }
  };

  const value: TriageSessionValue = {
    turns, selectedTurn, isLatestTurn, isSending, draftText, runMode, unseenTriageCount,
    policy, queueMap, intentLabels, labelMapError, feedbackStats,
    activeFeedback: selectedTurn ? feedbackByTurn[selectedTurn.id] ?? IDLE_FEEDBACK : IDLE_FEEDBACK,
    compareLoading: selectedTurn !== null && compareLoadingId === selectedTurn.id,
    toast, setDraftText, dismissToast: () => setToast(null),
    sendCustomerMessage, retryTurn, changeMode, retryCompare, selectTurn, resetChat,
    confirmSelectedTurn: () => submitTurnFeedback("confirm"),
    overrideSelectedTurn: (intent, note) => submitTurnFeedback("override", intent, note),
    markTriageViewed,
  };

  return <TriageSessionContext.Provider value={value}>{children}</TriageSessionContext.Provider>;
}

/** Reads shared Chat/Triage session state; throws clearly if used outside the provider. */
export function useTriageSession(): TriageSessionValue {
  const ctx = useContext(TriageSessionContext);
  if (!ctx) throw new Error("useTriageSession must be used inside <TriageSessionProvider>.");
  return ctx;
}
