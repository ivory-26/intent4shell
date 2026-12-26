"""Strict Pydantic v2 schemas matching ``contracts/openapi.yaml`` v1.2.0."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_serializer, model_validator

ContractVersion = Literal["1.2.0"]
# Accept 1.1.0 on loaded disk artifacts so v1.0-freeze Releases stay bootable.
ArtifactContractVersion = Literal["1.1.0", "1.2.0"]
RouteAction = Literal["AUTO_ROUTE", "AGENT_ASSIST", "HUMAN_ESCALATE"]
RiskTier = Literal["HIGH", "MEDIUM", "LOW"]
ModelName = Literal["tuned", "baseline"]
RuntimeUsed = Literal["onnx_int8", "onnx_fp32", "pytorch", "stub"]
HealthRuntimeMode = Literal["auto", "onnx_int8", "onnx_fp32", "pytorch", "stub"]
FeedbackStorage = Literal["sqlite", "disabled"]
FeedbackType = Literal["confirm", "override"]

ReasonCode = Literal[
    "AUTO_ROUTE_GATES_PASSED",
    "AGENT_ASSIST_CROSS_QUEUE_CONFLICT",
    "AGENT_ASSIST_LOW_MARGIN",
    "AGENT_ASSIST_HIGH_ENTROPY",
    "AGENT_ASSIST_P1_BELOW_AUTO_FLOOR",
    "HUMAN_ESCALATE_OOS_HIGH_ENERGY",
    "HUMAN_ESCALATE_CROSS_QUEUE_HIGH_RISK",
    "HUMAN_ESCALATE_CROSS_QUEUE_BELOW_ASSIST_FLOOR",
    "HUMAN_ESCALATE_P1_BELOW_ASSIST_FLOOR",
]

DeltaFlag = Literal[
    "ACTION_CHANGED",
    "RISK_TIER_CHANGED",
    "QUEUE_CHANGED",
    "INTENT_CHANGED",
    "OOS_FLAG_CHANGED",
    "CONFLICT_FLAG_CHANGED",
    "CONFIDENCE_SHIFT",
]

ErrorCode = Literal[
    "VALIDATION_ERROR",
    "LIMIT_EXCEEDED",
    "NOT_FOUND",
    "CONFLICT",
    "PAYLOAD_TOO_LARGE",
    "RATE_LIMITED",
    "NOT_READY",
    "OVERLOADED",
    "STORAGE_UNAVAILABLE",
    "INTERNAL_ERROR",
    "UNAUTHORIZED",
    "FORBIDDEN",
]

IntentLabel = Literal[
    "activate_my_card",
    "age_limit",
    "apple_pay_or_google_pay",
    "atm_support",
    "automatic_top_up",
    "balance_not_updated_after_bank_transfer",
    "balance_not_updated_after_cheque_or_cash_deposit",
    "beneficiary_not_allowed",
    "cancel_transfer",
    "card_about_to_expire",
    "card_acceptance",
    "card_arrival",
    "card_delivery_estimate",
    "card_linking",
    "card_not_working",
    "card_payment_fee_charged",
    "card_payment_not_recognised",
    "card_payment_wrong_exchange_rate",
    "card_swallowed",
    "cash_withdrawal_charge",
    "cash_withdrawal_not_recognised",
    "change_pin",
    "compromised_card",
    "contactless_not_working",
    "country_support",
    "declined_card_payment",
    "declined_cash_withdrawal",
    "declined_transfer",
    "direct_debit_payment_not_recognised",
    "disposable_card_limits",
    "edit_personal_details",
    "exchange_charge",
    "exchange_rate",
    "exchange_via_app",
    "extra_charge_on_statement",
    "failed_transfer",
    "fiat_currency_support",
    "get_disposable_virtual_card",
    "get_physical_card",
    "getting_spare_card",
    "getting_virtual_card",
    "lost_or_stolen_card",
    "lost_or_stolen_phone",
    "order_physical_card",
    "passcode_forgotten",
    "pending_card_payment",
    "pending_cash_withdrawal",
    "pending_top_up",
    "pending_transfer",
    "pin_blocked",
    "receiving_money",
    "Refund_not_showing_up",
    "request_refund",
    "reverted_card_payment?",
    "supported_cards_and_currencies",
    "terminate_account",
    "top_up_by_bank_transfer_charge",
    "top_up_by_card_charge",
    "top_up_by_cash_or_cheque",
    "top_up_failed",
    "top_up_limits",
    "top_up_reverted",
    "topping_up_by_card",
    "transaction_charged_twice",
    "transfer_fee_charged",
    "transfer_into_account",
    "transfer_not_received_by_recipient",
    "transfer_timing",
    "unable_to_verify_identity",
    "verify_my_identity",
    "verify_source_of_funds",
    "verify_top_up",
    "virtual_card_not_working",
    "visa_or_mastercard",
    "why_verify_identity",
    "wrong_amount_of_cash_received",
    "wrong_exchange_rate_for_cash_withdrawal",
]

REQUEST_ID_REGEX = r"^req_[0-9a-f]{16}$"
SHA256_REGEX = r"^[0-9a-f]{64}$"
GIT_SHA_REGEX = r"^[0-9a-f]{7,40}$"
RFC3339_REGEX = r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d+)?(Z|[+-]\d{2}:\d{2})$"

REPORT_ALLOWLIST: tuple[str, ...] = (
    "ablation_table",
    "eval_summary",
    "validation_logits",
    "error_taxonomy",
    "noisy_train_audit",
    "k6_summary",
    "training_log",
    "augmentation_report",
    "event_input_summary",
)


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ErrorDetail(_StrictModel):
    code: str
    message: str


class ErrorBody(_StrictModel):
    code: ErrorCode
    message: str
    details: dict[str, Any] = Field(default_factory=dict)
    request_id: str = Field(pattern=REQUEST_ID_REGEX)


class ErrorEnvelope(_StrictModel):
    error: ErrorBody


class QueueRef(_StrictModel):
    id: str = Field(min_length=1)
    name: str = Field(min_length=1)


class Top3Item(_StrictModel):
    intent: IntentLabel
    probability: float = Field(ge=0.0, le=1.0)
    queue_id: str = Field(min_length=1)
    risk_tier: RiskTier


class Signals(_StrictModel):
    p1: float = Field(ge=0.0, le=1.0)
    p2: float = Field(ge=0.0, le=1.0)
    margin: float = Field(ge=0.0, le=1.0)
    entropy_norm: float = Field(ge=0.0, le=1.0)
    energy_score: float
    oos_flagged: bool
    cross_queue_conflict: bool


class RouteRequest(_StrictModel):
    text: str = Field(min_length=1, max_length=2000)
    model: ModelName = "tuned"


class CompareRequest(_StrictModel):
    text: str = Field(min_length=1, max_length=2000)


class RouteResponse(_StrictModel):
    request_id: str = Field(pattern=REQUEST_ID_REGEX)
    model: ModelName
    predicted_intent: IntentLabel
    confidence: float = Field(ge=0.0, le=1.0)
    review_recommendation: RouteAction
    needs_review: bool
    action: RouteAction
    queue: QueueRef
    risk_tier: RiskTier
    top3: list[Top3Item] = Field(min_length=3, max_length=3)
    signals: Signals
    reason_codes: list[ReasonCode] = Field(min_length=1)
    explanation: str
    latency_ms: float = Field(ge=0.0)
    runtime_used: RuntimeUsed
    model_version: str
    policy_version: str
    policy_overridden: bool
    contract_version: ContractVersion = "1.2.0"

    @model_validator(mode="after")
    def _check_invariants(self) -> RouteResponse:
        if self.predicted_intent != self.top3[0].intent:
            raise ValueError("predicted_intent must equal top3[0].intent")
        if self.confidence != self.signals.p1:
            raise ValueError("confidence must equal signals.p1")
        if self.review_recommendation != self.action:
            raise ValueError("review_recommendation must equal action")
        if self.needs_review != (self.action != "AUTO_ROUTE"):
            raise ValueError("needs_review must equal (action != 'AUTO_ROUTE')")
        if len(set(self.reason_codes)) != len(self.reason_codes):
            raise ValueError("reason_codes must be unique")
        return self


class CompareResponse(_StrictModel):
    baseline: RouteResponse
    tuned: RouteResponse
    delta_flags: list[DeltaFlag]


class BatchItemInput(_StrictModel):
    id: str
    text: str = Field(min_length=1, max_length=2000)
    label: str | None = None


class BatchJsonRequest(_StrictModel):
    items: list[BatchItemInput] = Field(min_length=1, max_length=500)
    model: ModelName = "tuned"


class BatchItemResult(_StrictModel):
    id: str
    ok: bool
    prediction: RouteResponse | None = None
    error: ErrorDetail | None = None
    label: str | None = None
    label_valid: bool | None = None
    label_match: str | None = None

    @model_serializer(mode="wrap")
    def _omit_unset_optional_fields(self, handler: Any) -> dict[str, Any]:
        """Match frozen OpenAPI schema: omit ``label_valid`` (boolean) when inapplicable."""
        data: dict[str, Any] = handler(self)
        for key in ("prediction", "error", "label_valid"):
            if data.get(key) is None:
                data.pop(key, None)
        return data


class BatchActions(_StrictModel):
    AUTO_ROUTE: int = Field(ge=0)
    AGENT_ASSIST: int = Field(ge=0)
    HUMAN_ESCALATE: int = Field(ge=0)


class BatchTiers(_StrictModel):
    HIGH: int = Field(ge=0)
    MEDIUM: int = Field(ge=0)
    LOW: int = Field(ge=0)


class BatchScored(_StrictModel):
    accuracy_top1: float = Field(ge=0.0, le=1.0)
    accuracy_top3: float = Field(ge=0.0, le=1.0)
    macro_f1: float = Field(ge=0.0, le=1.0)
    weighted_f1: float = Field(ge=0.0, le=1.0)
    ece15: float = Field(ge=0.0, le=1.0)


class BatchSummary(_StrictModel):
    n: int = Field(ge=0)
    ok: int = Field(ge=0)
    errors: int = Field(ge=0)
    actions: BatchActions
    tiers: BatchTiers
    queues: dict[str, int]
    scored: BatchScored | None = None


class BatchResponse(_StrictModel):
    results: list[BatchItemResult] = Field(max_length=500)
    summary: BatchSummary
    request_id: str = Field(pattern=REQUEST_ID_REGEX)
    model: ModelName
    contract_version: ContractVersion = "1.2.0"


class FeedbackRequest(_StrictModel):
    request_id: str = Field(pattern=REQUEST_ID_REGEX)
    feedback_type: FeedbackType
    corrected_intent: IntentLabel | None = None
    note: str | None = Field(default=None, max_length=500)


class FeedbackResponse(_StrictModel):
    feedback_id: str
    request_id: str = Field(pattern=REQUEST_ID_REGEX)
    persisted: Literal[True] = True
    feedback_type: FeedbackType


class FeedbackDisabledResponse(_StrictModel):
    request_id: str = Field(pattern=REQUEST_ID_REGEX)
    persisted: Literal[False] = False
    feedback_type: FeedbackType
    feedback_id: str | None = None


class FeedbackStatsResponse(_StrictModel):
    total_predictions: int = Field(ge=0)
    total_feedback: int = Field(ge=0)
    confirms: int = Field(ge=0)
    overrides: int = Field(ge=0)
    confirmation_rate: float = Field(ge=0.0, le=1.0)
    override_rate: float = Field(ge=0.0, le=1.0)
    by_predicted_intent: dict[str, int]
    updated_at: str


class CalibrationPolicy(_StrictModel):
    method: Literal["temperature"]
    temperature: float = Field(ge=0.05, le=20.0)
    fit_source: str = Field(min_length=1)
    fit_split: Literal["train_fit"]


class OosGuardrailPolicy(_StrictModel):
    enabled: bool
    method: Literal["energy"]
    energy_temperature: float = Field(ge=0.05, le=20.0)
    energy_threshold: float
    threshold_quantile: float = Field(ge=0.0, le=1.0)
    fit_split: Literal["train_fit"]


class WrongAutoRouteCosts(_StrictModel):
    HIGH: float = Field(ge=0.0, le=100.0)
    MEDIUM: float = Field(ge=0.0, le=100.0)
    LOW: float = Field(ge=0.0, le=100.0)


class CostMatrixPolicy(_StrictModel):
    wrong_auto_route: WrongAutoRouteCosts
    missed_oos_auto_route: float = Field(ge=0.0, le=100.0)
    unnecessary_agent_assist: float = Field(ge=0.0, le=100.0)
    unnecessary_human_escalate: float = Field(ge=0.0, le=100.0)


class TierThreshold(_StrictModel):
    auto_min_p1: float = Field(ge=0.0, le=1.0)
    auto_min_margin: float = Field(ge=0.0, le=1.0)
    auto_max_entropy: float = Field(ge=0.0, le=1.0)
    assist_min_p1: float = Field(ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _check_assist_le_auto(self) -> TierThreshold:
        if self.assist_min_p1 > self.auto_min_p1:
            raise ValueError("assist_min_p1 must be <= auto_min_p1")
        return self


class TierThresholdsMap(_StrictModel):
    HIGH: TierThreshold
    MEDIUM: TierThreshold
    LOW: TierThreshold


class CrossQueueCheckPolicy(_StrictModel):
    enabled: bool
    max_margin_for_dual_intent_flag: float = Field(ge=0.0, le=1.0)
    escalate_if_either_queue_high_risk: bool


class TierMetrics(_StrictModel):
    precision: float | None = Field(default=None, ge=0.0, le=1.0)
    coverage: float | None = Field(default=None, ge=0.0, le=1.0)
    expected_cost: float | None = Field(default=None, ge=0.0)


class ReportedTierMetrics(_StrictModel):
    HIGH: TierMetrics
    MEDIUM: TierMetrics
    LOW: TierMetrics


class PolicySplits(_StrictModel):
    manifest: str = Field(min_length=1)
    seed: int = Field(ge=0)
    split_manifest_sha256: str | None = Field(default=None, pattern=SHA256_REGEX)
    calibration_split: Literal["train_fit"]
    threshold_fit_split: Literal["train_fit"]
    selection_split: Literal["val"]
    test_eval_count: int = Field(ge=0)


class RoutingPolicy(_StrictModel):
    schema_version: ArtifactContractVersion | None = None
    contract_version: ArtifactContractVersion
    model_version: str = Field(pattern=r"^(tuned|baseline|template)-[A-Za-z0-9._-]+$")
    provenance: Literal["illustrative", "measured", "projected"] | None = None
    calibration: CalibrationPolicy
    oos_guardrail: OosGuardrailPolicy
    cost_matrix: CostMatrixPolicy
    tier_thresholds: TierThresholdsMap
    cross_queue_check: CrossQueueCheckPolicy
    reported_oof_metrics_per_tier: ReportedTierMetrics
    splits: PolicySplits
    cost_tier_source: Literal["true_queue"]
    threshold_tier_source: Literal["predicted_top1_queue"]


class PolicyResponse(_StrictModel):
    model: ModelName
    base_version: str
    overlay_version: str
    policy_overridden: bool
    policy: RoutingPolicy


class TierThresholdPatch(_StrictModel):
    auto_min_p1: float | None = Field(default=None, ge=0.0, le=1.0)
    auto_min_margin: float | None = Field(default=None, ge=0.0, le=1.0)
    auto_max_entropy: float | None = Field(default=None, ge=0.0, le=1.0)
    assist_min_p1: float | None = Field(default=None, ge=0.0, le=1.0)


class TierThresholdsPatch(_StrictModel):
    HIGH: TierThresholdPatch | None = None
    MEDIUM: TierThresholdPatch | None = None
    LOW: TierThresholdPatch | None = None


class CrossQueueCheckPatch(_StrictModel):
    enabled: bool | None = None
    max_margin_for_dual_intent_flag: float | None = Field(default=None, ge=0.0, le=1.0)
    escalate_if_either_queue_high_risk: bool | None = None


class WrongAutoRouteCostsPatch(_StrictModel):
    HIGH: float | None = Field(default=None, ge=0.0, le=100.0)
    MEDIUM: float | None = Field(default=None, ge=0.0, le=100.0)
    LOW: float | None = Field(default=None, ge=0.0, le=100.0)


class CostMatrixPatch(_StrictModel):
    wrong_auto_route: WrongAutoRouteCostsPatch | None = None
    missed_oos_auto_route: float | None = Field(default=None, ge=0.0, le=100.0)
    unnecessary_agent_assist: float | None = Field(default=None, ge=0.0, le=100.0)
    unnecessary_human_escalate: float | None = Field(default=None, ge=0.0, le=100.0)


class CalibrationPatch(_StrictModel):
    temperature: float | None = Field(default=None, ge=0.05, le=20.0)


class OosGuardrailPatch(_StrictModel):
    enabled: bool | None = None
    energy_temperature: float | None = Field(default=None, ge=0.05, le=20.0)
    energy_threshold: float | None = None
    threshold_quantile: float | None = Field(default=None, ge=0.0, le=1.0)


class PolicyOverlayRequest(_StrictModel):
    model: ModelName = "tuned"
    tier_thresholds: TierThresholdsPatch | None = None
    cross_queue_check: CrossQueueCheckPatch | None = None
    cost_matrix: CostMatrixPatch | None = None
    calibration: CalibrationPatch | None = None
    oos_guardrail: OosGuardrailPatch | None = None


class CandidateMetrics(_StrictModel):
    macro_f1: float | None = Field(ge=0.0, le=1.0)
    ece15: float | None = Field(ge=0.0, le=1.0)
    accuracy_top1: float | None = Field(ge=0.0, le=1.0)


class CandidateGateResult(_StrictModel):
    passed: bool
    macro_f1_drop: float | None
    ece_increase: float | None


class OnnxCandidate(_StrictModel):
    path: str = Field(min_length=1)
    exists: bool | None = None
    metrics: CandidateMetrics | None
    gate_result: CandidateGateResult | None


class OnnxCandidates(_StrictModel):
    fp32: OnnxCandidate
    int8: OnnxCandidate


class ParityGate(_StrictModel):
    macro_f1_drop_max: float
    ece_increase_max: float
    passed: bool
    macro_f1_drop: float | None
    ece_increase: float | None
    gate_split: Literal["val"]

    @model_validator(mode="after")
    def _check_gate_limits(self) -> ParityGate:
        if self.macro_f1_drop_max != 0.005:
            raise ValueError("macro_f1_drop_max must be 0.005")
        if self.ece_increase_max != 0.015:
            raise ValueError("ece_increase_max must be 0.015")
        return self


class TokenizerFilesSha256(_StrictModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    tokenizer_json: str = Field(alias="tokenizer.json", pattern=SHA256_REGEX)
    tokenizer_config_json: str = Field(alias="tokenizer_config.json", pattern=SHA256_REGEX)
    special_tokens_map_json: str = Field(alias="special_tokens_map.json", pattern=SHA256_REGEX)


class TokenizationConfig(_StrictModel):
    max_length: int = Field(ge=16, le=512)
    truncation: str = Field(min_length=1)
    padding: str = Field(min_length=1)
    tokenizer_files_sha256: TokenizerFilesSha256


class ActiveModelManifest(_StrictModel):
    schema_version: ArtifactContractVersion
    contract_version: ArtifactContractVersion
    provenance: Literal["illustrative", "measured", "projected"] | None = None
    model_name: ModelName
    model_version: str = Field(min_length=1, max_length=128)
    training_rung: int = Field(ge=0, le=5)
    selected_runtime: Literal["onnx_int8", "onnx_fp32"]
    candidates: OnnxCandidates
    parity_gate: ParityGate
    tokenization: TokenizationConfig
    base_model: str = Field(min_length=1)
    base_model_revision: str = Field(min_length=1)
    dataset: str = Field(min_length=1)
    dataset_revision: str = Field(min_length=1)
    split_manifest_sha256: str = Field(pattern=SHA256_REGEX)
    config_sha256: str = Field(pattern=SHA256_REGEX)
    git_sha: str = Field(pattern=GIT_SHA_REGEX)
    calibration_source: str = Field(min_length=1)
    created_at: str = Field(pattern=RFC3339_REGEX)
    notes: str | None = Field(default=None, max_length=2000)


class HealthResponse(_StrictModel):
    status: Literal["ok", "degraded"]
    runtime_mode: HealthRuntimeMode
    models_loaded: list[str]
    active_precision: Literal["onnx_int8", "onnx_fp32", "pytorch", "stub"] | None
    base_model: str
    dataset: str
    training_rung: int | str | None
    commit_sha: str
    artifact_sha256: str | None
    contract_version: ContractVersion = "1.2.0"
    micro_batching: bool
    feedback_storage: FeedbackStorage
    otel_enabled: bool


class ReadyResponse(_StrictModel):
    status: Literal["ready"] = "ready"
    checks: dict[str, Any]
