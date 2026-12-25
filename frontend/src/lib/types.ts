export type RiskTier = "HIGH" | "MEDIUM" | "LOW";

export type RoutingAction = "AUTO_ROUTE" | "AGENT_ASSIST" | "HUMAN_ESCALATE";

export type ModelKey = "tuned" | "baseline";

export type ReasonCode =
  | "AUTO_ROUTE_GATES_PASSED"
  | "AGENT_ASSIST_CROSS_QUEUE_CONFLICT"
  | "AGENT_ASSIST_LOW_MARGIN"
  | "AGENT_ASSIST_HIGH_ENTROPY"
  | "AGENT_ASSIST_P1_BELOW_AUTO_FLOOR"
  | "HUMAN_ESCALATE_OOS_HIGH_ENERGY"
  | "HUMAN_ESCALATE_CROSS_QUEUE_HIGH_RISK"
  | "HUMAN_ESCALATE_CROSS_QUEUE_BELOW_ASSIST_FLOOR"
  | "HUMAN_ESCALATE_P1_BELOW_ASSIST_FLOOR";

export type ReportName =
  | "ablation_table"
  | "eval_summary"
  | "validation_logits"
  | "error_taxonomy"
  | "noisy_train_audit"
  | "k6_summary"
  | "training_log"
  | "augmentation_report"
  | "event_input_summary";

export type DeltaFlag =
  | "ACTION_CHANGED"
  | "RISK_TIER_CHANGED"
  | "QUEUE_CHANGED"
  | "INTENT_CHANGED"
  | "OOS_FLAG_CHANGED"
  | "CONFLICT_FLAG_CHANGED"
  | "CONFIDENCE_SHIFT";

export interface QueueInfo {
  id: string;
  name: string;
}

export interface TopKPrediction {
  intent: string;
  probability: number;
  queue_id: string;
  risk_tier: RiskTier;
}

export interface RouteSignals {
  p1: number;
  p2: number;
  margin: number;
  entropy_norm: number;
  energy_score: number;
  oos_flagged: boolean;
  cross_queue_conflict: boolean;
}

export interface RouteRequest {
  text: string;
  model?: ModelKey;
}

export type RuntimeUsed = "onnx_int8" | "onnx_fp32" | "pytorch" | "stub";

export type ApiErrorCode =
  | "VALIDATION_ERROR"
  | "LIMIT_EXCEEDED"
  | "NOT_FOUND"
  | "CONFLICT"
  | "PAYLOAD_TOO_LARGE"
  | "RATE_LIMITED"
  | "NOT_READY"
  | "OVERLOADED"
  | "STORAGE_UNAVAILABLE"
  | "INTERNAL_ERROR"
  | "UNAUTHORIZED";

export interface RouteResponse {
  request_id: string;
  model: ModelKey;
  predicted_intent: string;
  confidence: number;
  review_recommendation: RoutingAction;
  needs_review: boolean;
  action: RoutingAction;
  queue: QueueInfo;
  risk_tier: RiskTier;
  top3: TopKPrediction[];
  signals: RouteSignals;
  reason_codes: ReasonCode[];
  explanation: string;
  latency_ms: number;
  runtime_used: RuntimeUsed;
  model_version: string;
  policy_version: string;
  policy_overridden: boolean;
  contract_version: string;
}

export interface CompareResponse {
  baseline: RouteResponse;
  tuned: RouteResponse;
  delta_flags: DeltaFlag[];
}

export interface BatchRouteItem {
  id: string;
  text: string;
  label?: string;
}

export interface BatchRouteRequest {
  items: BatchRouteItem[];
  model?: ModelKey;
}

export interface BatchRouteResultRow {
  id: string;
  ok: boolean;
  label?: string | null;
  label_valid?: boolean;
  label_match?: string | null;
  prediction?: RouteResponse;
  error?: Omit<ApiErrorBody, "details"> & { details?: Record<string, unknown> };
}

export interface BatchRouteSummary {
  n: number;
  ok: number;
  errors: number;
  actions: Record<RoutingAction, number>;
  tiers: Record<RiskTier, number>;
  queues: Record<string, number>;
  scored?: {
    accuracy_top1: number;
    accuracy_top3: number;
    macro_f1: number;
    weighted_f1: number;
    ece15: number;
  } | null;
}

export interface BatchRouteResponse {
  results: BatchRouteResultRow[];
  summary: BatchRouteSummary;
  request_id?: string;
  model?: ModelKey;
  contract_version?: string;
}

export interface FeedbackRequest {
  request_id: string;
  feedback_type: "confirm" | "override";
  corrected_intent?: string;
  note?: string;
}

export interface FeedbackResponse {
  feedback_id?: string | null;
  request_id: string;
  persisted: boolean;
  feedback_type: "confirm" | "override";
}

export interface FeedbackStatsResponse {
  total_predictions: number;
  total_feedback: number;
  confirms: number;
  overrides: number;
  confirmation_rate: number;
  override_rate: number;
  by_predicted_intent: Record<string, number>;
  updated_at: string;
}

export interface TierThreshold {
  auto_min_p1: number;
  auto_min_margin: number;
  auto_max_entropy: number;
  assist_min_p1: number;
}

export interface CostMatrix {
  wrong_auto_route: Record<RiskTier, number>;
  missed_oos_auto_route: number;
  unnecessary_agent_assist: number;
  unnecessary_human_escalate: number;
}

export interface PolicyTierMetrics {
  precision: number | null;
  coverage: number | null;
  expected_cost: number | null;
}

export interface PolicyConfig {
  schema_version?: string;
  contract_version: string;
  model_version: string;
  provenance?: "illustrative" | "measured" | "projected";
  calibration: {
    method: string;
    temperature: number;
    fit_source: string;
    fit_split: string;
  };
  oos_guardrail: {
    enabled: boolean;
    method: string;
    energy_temperature: number;
    energy_threshold: number;
    threshold_quantile: number;
    fit_split: string;
  };
  cost_matrix: CostMatrix;
  tier_thresholds: Record<RiskTier, TierThreshold>;
  cross_queue_check: {
    enabled: boolean;
    max_margin_for_dual_intent_flag: number;
    escalate_if_either_queue_high_risk: boolean;
  };
  reported_oof_metrics_per_tier: Record<RiskTier, PolicyTierMetrics>;
  splits: Record<string, unknown>;
  cost_tier_source: "true_queue";
  threshold_tier_source: "predicted_top1_queue";
}

export interface PolicyResponse {
  model: ModelKey;
  base_version: string;
  overlay_version: string;
  policy_overridden: boolean;
  policy: PolicyConfig;
}

export type PolicyOverlay = {
  model?: ModelKey;
  tier_thresholds?: Partial<Record<RiskTier, Partial<TierThreshold>>>;
  cost_matrix?: Partial<Omit<CostMatrix, "wrong_auto_route">> & {
    wrong_auto_route?: Partial<Record<RiskTier, number>>;
  };
  calibration?: { temperature?: number };
  oos_guardrail?: Partial<
    Pick<
      PolicyConfig["oos_guardrail"],
      "enabled" | "energy_temperature" | "energy_threshold" | "threshold_quantile"
    >
  >;
  cross_queue_check?: Partial<PolicyConfig["cross_queue_check"]>;
};

export interface HealthzResponse {
  status: "ok" | "degraded";
  runtime_mode?: "auto" | RuntimeUsed;
  models_loaded?: string[];
  active_precision?: RuntimeUsed | null;
  base_model?: string;
  dataset?: string;
  training_rung?: number | string | null;
  commit_sha?: string;
  artifact_sha256?: string | null;
  contract_version?: string;
  micro_batching?: boolean;
  feedback_storage?: "sqlite" | "disabled";
  otel_enabled?: boolean;
}

export interface ApiErrorBody {
  code: string;
  message: string;
  details: Record<string, unknown>;
  request_id?: string;
}

export interface ApiErrorEnvelope {
  error: ApiErrorBody;
}

export interface QueueMapEntry {
  id: string;
  name: string;
  risk_tier: RiskTier;
}

export interface QueueMap {
  queues: QueueMapEntry[] | Record<string, QueueMapEntry>;
  intent_to_queue: Record<string, string>;
}
