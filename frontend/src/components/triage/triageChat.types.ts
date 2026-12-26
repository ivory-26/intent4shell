import type {
  CompareResponse,
  FeedbackStatsResponse,
  PolicyConfig,
  QueueMap,
  RouteResponse,
} from "@/lib/types";
import type { TriagePreset } from "@/lib/triagePresets";

/** Lifecycle state of a single customer message turn in the support thread. */
export type ChatTurnStatus = "sending" | "ready" | "error";

/** Operator model-evaluation mode controlled inside the right Inspector panel. */
export type RunMode = "tuned" | "compare";

/** Per-turn Confirm / Override feedback status shown in the Inspector verdict card. */
export interface FeedbackState {
  status: "idle" | "submitting" | "saved" | "error";
  type?: "confirm" | "override";
  persisted?: boolean;
  message?: string;
}

/**
 * Single customer-to-support exchange stored in chronological thread order.
 * Keeping each turn's tuned and compare results attached lets operators click
 * any historical customer message without re-fetching its routing trace.
 */
export interface ChatTurn {
  id: string;
  turnNumber: number;
  customerText: string;
  timestamp: string;
  status: ChatTurnStatus;
  botReply: string | null;
  tunedResult: RouteResponse | null;
  baselineResult: RouteResponse | null;
  compareResult: CompareResponse | null;
  errorMessage: string | null;
  /** Non-null when an on-demand baseline comparison fails for an older turn. */
  compareError: string | null;
}

export interface CustomerChatPanelProps {
  turns: readonly ChatTurn[];
  selectedTurnId: string | null;
  draftText: string;
  maxTextLen: number;
  isSending: boolean;
  presets: readonly TriagePreset[];
  activePresetId: string | null;
  onDraftChange: (value: string) => void;
  onSendMessage: (message: string) => void;
  onSelectPreset: (preset: TriagePreset) => void;
  onSelectTurn: (turnId: string) => void;
  onRetryTurn: (turnId: string) => void;
  onResetChat: () => void;
}

export interface TriageVerdictCardProps {
  routeResult: RouteResponse;
  policy: PolicyConfig | null;
  queueMap: QueueMap | null;
  intentLabels: readonly string[];
  labelMapError: boolean;
  feedback: FeedbackState;
  feedbackStats: FeedbackStatsResponse | null;
  onConfirm: () => void;
  onOverride: (correctedIntent: string, note: string) => void;
}

export interface TriageInspectorPanelProps {
  selectedTurn: ChatTurn | null;
  isLatestTurn: boolean;
  runMode: RunMode;
  compareLoading: boolean;
  policy: PolicyConfig | null;
  queueMap: QueueMap | null;
  intentLabels: readonly string[];
  labelMapError: boolean;
  feedback: FeedbackState;
  feedbackStats: FeedbackStatsResponse | null;
  onModeChange: (nextMode: RunMode) => void;
  onRetryTurn: (turnId: string) => void;
  onRetryCompare: (turnId: string) => void;
  onConfirm: () => void;
  onOverride: (correctedIntent: string, note: string) => void;
}
