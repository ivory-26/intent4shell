import { useCallback, useEffect, useRef, useState } from "react";
import { buildCustomerSupportReply } from "@/components/triage/triageChatReplies";
import type { ChatTurn, FeedbackState, RunMode } from "@/components/triage/triageChat.types";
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
import type { TriagePreset } from "@/lib/triagePresets";
import type { FeedbackStatsResponse, PolicyConfig, QueueMap } from "@/lib/types";

const IDLE_FEEDBACK: FeedbackState = { status: "idle" };

function nextTurnId(turnNumber: number): string {
  // Combine sequence and timestamp so rapid resets never collide on React keys.
  return `turn-${turnNumber}-${Date.now()}`;
}

/**
 * Stateful hook owning the multi-turn support chat thread, inspector selection,
 * per-turn feedback state, and AbortController cancellation for route/compare calls.
 */
export function useTriageChat() {
  const [turns, setTurns] = useState<ChatTurn[]>([]);
  const [selectedTurnId, setSelectedTurnId] = useState<string | null>(null);
  const [draftText, setDraftText] = useState("");
  const [runMode, setRunMode] = useState<RunMode>("tuned");
  const [activePresetId, setActivePresetId] = useState<string | null>(null);

  const [policy, setPolicy] = useState<PolicyConfig | null>(null);
  const [queueMap, setQueueMap] = useState<QueueMap | null>(null);
  const [intentLabels, setIntentLabels] = useState<string[]>([]);
  const [labelMapError, setLabelMapError] = useState(false);

  // Store feedback per turn ID so inspecting an older turn reflects its own saved action.
  const [feedbackByTurn, setFeedbackByTurn] = useState<Record<string, FeedbackState>>({});
  const [feedbackStats, setFeedbackStats] = useState<FeedbackStatsResponse | null>(null);
  const [toast, setToast] = useState<{ turnId: string; state: FeedbackState } | null>(null);
  const [compareLoadingId, setCompareLoadingId] = useState<string | null>(null);

  // Separate AbortControllers keep on-demand compare loads independent from new turn routes.
  const routeAbortRef = useRef<AbortController | null>(null);
  const compareAbortRef = useRef<AbortController | null>(null);
  const turnSeqRef = useRef(0);
  // Mirror queueMap in a ref so async reply builders read the latest display names.
  const queueMapRef = useRef<QueueMap | null>(null);
  queueMapRef.current = queueMap;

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
    getPolicy("tuned", { signal: controller.signal })
      .then((res) => setPolicy(res.policy))
      .catch(() => {
        // Non-fatal: pipeline preview still renders without threshold overlays.
      });
    getQueueMap({ signal: controller.signal })
      .then((qm) => setQueueMap(qm))
      .catch(() => {
        // Non-fatal: humanizeQueue falls back deterministically from queue IDs.
      });
    getLabelMap({ signal: controller.signal })
      .then((map) => {
        const labels = Object.values(map.id2label).sort((a, b) => a.localeCompare(b));
        if (!controller.signal.aborted) {
          setIntentLabels(labels);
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
  }, [refreshFeedbackStats]);

  // Abort pending requests on unmount to avoid state updates on a torn-down view.
  useEffect(
    () => () => {
      routeAbortRef.current?.abort();
      compareAbortRef.current?.abort();
    },
    [],
  );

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
          updateTurn(turnId, (t) => ({
            ...t,
            status: "ready",
            tunedResult: res.tuned,
            baselineResult: res.baseline,
            compareResult: res,
            botReply: buildCustomerSupportReply(res.tuned, queueMapRef.current),
            errorMessage: null,
            compareError: null,
          }));
        } else {
          const res = await routeMessage(
            { text: message, model: "tuned" },
            { signal: controller.signal },
          );
          if (controller.signal.aborted) return;
          updateTurn(turnId, (t) => ({
            ...t,
            status: "ready",
            tunedResult: res,
            baselineResult: null,
            compareResult: null,
            botReply: buildCustomerSupportReply(res, queueMapRef.current),
            errorMessage: null,
            compareError: null,
          }));
        }
      } catch (err) {
        if (err instanceof DOMException && err.name === "AbortError") return;
        if (controller.signal.aborted) return;
        const msg =
          err instanceof ApiError
            ? err.message
            : "Unable to route message. Check connection and try again.";
        updateTurn(turnId, (t) => ({ ...t, status: "error", errorMessage: msg }));
      }
    },
    [updateTurn],
  );

  // Lazily fetch baseline comparison when toggling Compare on a tuned-only historical turn.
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
    [updateTurn],
  );

  const sendCustomerMessage = useCallback(
    (rawMessage: string, presetId: string | null = null) => {
      const trimmed = rawMessage.trim();
      if (!trimmed) return;
      const turnNumber = (turnSeqRef.current += 1);
      const id = nextTurnId(turnNumber);
      const pendingTurn: ChatTurn = {
        id,
        turnNumber,
        customerText: trimmed,
        timestamp: new Date().toISOString(),
        status: "sending",
        botReply: null,
        tunedResult: null,
        baselineResult: null,
        compareResult: null,
        errorMessage: null,
        compareError: null,
      };
      compareAbortRef.current?.abort();
      setCompareLoadingId(null);
      setActivePresetId(presetId);
      setDraftText("");
      // Mark superseded in-flight turns as cancelled so no spinner hangs indefinitely.
      setTurns((prev) => [
        ...prev.map((t) =>
          t.status === "sending"
            ? { ...t, status: "error" as const, errorMessage: "Cancelled when a newer message was sent." }
            : t,
        ),
        pendingTurn,
      ]);
      setSelectedTurnId(id);
      void executeTurnRequest(id, trimmed, runMode);
    },
    [executeTurnRequest, runMode],
  );

  const handleSelectPreset = (preset: TriagePreset) => sendCustomerMessage(preset.text, preset.id);

  const handleRetryTurn = (turnId: string) => {
    const target = turns.find((t) => t.id === turnId);
    if (!target) return;
    setSelectedTurnId(turnId);
    updateTurn(turnId, (t) => ({ ...t, status: "sending", errorMessage: null }));
    void executeTurnRequest(turnId, target.customerText, runMode);
  };

  const handleModeChange = (nextMode: RunMode) => {
    setRunMode(nextMode);
    if (nextMode === "compare" && selectedTurn?.status === "ready" && !selectedTurn.compareResult) {
      void fetchCompareForTurn(selectedTurn);
    }
  };

  const handleRetryCompare = (turnId: string) => {
    const target = turns.find((t) => t.id === turnId);
    if (target) void fetchCompareForTurn(target);
  };

  const handleSelectTurn = (turnId: string) => {
    setSelectedTurnId(turnId);
    const target = turns.find((t) => t.id === turnId);
    if (runMode === "compare" && target?.status === "ready" && !target.compareResult) {
      void fetchCompareForTurn(target);
    }
  };

  const handleResetChat = () => {
    routeAbortRef.current?.abort();
    compareAbortRef.current?.abort();
    setCompareLoadingId(null);
    setTurns([]);
    setSelectedTurnId(null);
    setDraftText("");
    setActivePresetId(null);
    setFeedbackByTurn({});
    setToast(null);
  };

  const recordFeedbackState = (turnId: string, state: FeedbackState) => {
    setFeedbackByTurn((prev) => ({ ...prev, [turnId]: state }));
    if (state.status === "saved" || state.status === "error") setToast({ turnId, state });
  };

  // Shared submit path for Confirm and Override avoids duplicating error/toast handling.
  const submitTurnFeedback = async (
    type: "confirm" | "override",
    correctedIntent?: string,
    note?: string,
  ) => {
    if (!selectedTurn?.tunedResult) return;
    const turnId = selectedTurn.id;
    recordFeedbackState(turnId, { status: "submitting", type });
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
      const savedMsg =
        type === "override" && correctedIntent
          ? res.persisted
            ? `Override saved (${correctedIntent})`
            : `Override accepted (${correctedIntent})`
          : res.persisted
            ? "Confirmed & persisted"
            : "Confirmed (storage disabled)";
      recordFeedbackState(turnId, { status: "saved", type, persisted: res.persisted, message: savedMsg });
      void refreshFeedbackStats();
    } catch (err) {
      recordFeedbackState(turnId, {
        status: "error",
        type,
        message:
          err instanceof ApiError
            ? err.message
            : `Failed to record ${type === "confirm" ? "confirmation" : "override"}.`,
      });
    }
  };

  const handleConfirm = () => submitTurnFeedback("confirm");
  const handleOverride = (correctedIntent: string, note: string) =>
    submitTurnFeedback("override", correctedIntent, note);

  return {
    turns, selectedTurn, isLatestTurn, isSending, draftText, runMode, activePresetId,
    policy, queueMap, intentLabels, labelMapError, feedbackStats,
    activeFeedback: selectedTurn ? feedbackByTurn[selectedTurn.id] ?? IDLE_FEEDBACK : IDLE_FEEDBACK,
    compareLoading: selectedTurn !== null && compareLoadingId === selectedTurn.id,
    toast, setDraftText, setActivePresetId,
    dismissToast: () => setToast(null),
    sendCustomerMessage, handleSelectPreset, handleRetryTurn, handleModeChange,
    handleRetryCompare, handleSelectTurn, handleResetChat, handleConfirm, handleOverride,
  };
}
