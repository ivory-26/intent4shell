import type {
  CompareResponse,
  FeedbackStatsResponse,
  PolicyConfig,
  QueueMap,
  RouteResponse,
} from "@/lib/types";

/** Lifecycle state of a single customer message turn in the shared session thread. */
export type ChatTurnStatus = "sending" | "ready" | "negated" | "error";

/** Provenance label showing how a customer turn was handled offline/locally. */
export type HandlingSource =
  | "onnx_local"
  | "pytorch_local"
  | "stub_local"
  | "model_local"
  | "classic_menu"
  | "deterministic_negated";

/** Operator model-evaluation mode controlled inside the Triage Inspector tab. */
export type RunMode = "tuned" | "compare";

/** Per-turn Confirm / Override feedback status shown in the Inspector verdict card. */
export interface FeedbackState {
  status: "idle" | "submitting" | "saved" | "error";
  type?: "confirm" | "override";
  persisted?: boolean;
  message?: string;
}

/**
 * Single customer-to-support exchange stored in shared session context so
 * navigating between `Chat` and `Triage` preserves full routing traces.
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
  compareError: string | null;
  handlingSource?: HandlingSource | null;
  guardReason?: string | null;
}

export interface TriageVerdictCardProps {
  routeResult: RouteResponse;
  handlingSource?: HandlingSource | null;
  guardReason?: string | null;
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
  turns: readonly ChatTurn[];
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
  onSelectTurn: (turnId: string) => void;
  onModeChange: (nextMode: RunMode) => void;
  onRetryTurn: (turnId: string) => void;
  onRetryCompare: (turnId: string) => void;
  onConfirm: () => void;
  onOverride: (correctedIntent: string, note: string) => void;
  onGoToChat: () => void;
  onRunPreset: (presetText: string) => void;
}
