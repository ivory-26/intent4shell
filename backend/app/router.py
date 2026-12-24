"""Uncertainty-aware 3-gate routing engine and in-memory policy overlay manager.

Implements the frozen contract v1.1.0 semantics from ``docs/CONTRACTS.md`` §4–5.
Uses only stdlib + numpy + Pydantic (never imports ``modal``, ``torch``, or ``transformers``).
"""

from __future__ import annotations

import hmac
import math
import threading
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from backend.app.inference import NUM_LABELS, ContractBundle, QueueInfo
from backend.app.schemas import (
    DeltaFlag,
    IntentLabel,
    ModelName,
    PolicyOverlayRequest,
    PolicyResponse,
    QueueRef,
    ReasonCode,
    RiskTier,
    RouteAction,
    RouteResponse,
    RoutingPolicy,
    RuntimeUsed,
    Signals,
    Top3Item,
)

_LN_NUM_LABELS = math.log(NUM_LABELS)


class PolicyValidationError(ValueError):
    """Raised when a policy overlay is empty or violates merged policy invariants."""


def compute_probabilities(raw_logits: np.ndarray, temperature: float) -> np.ndarray:
    """Compute numerically stable temperature-scaled softmax ``p = softmax(z / T)``."""
    z = np.asarray(raw_logits, dtype=np.float64)
    if z.shape != (NUM_LABELS,):
        raise ValueError(f"Expected logits shape ({NUM_LABELS},), got {z.shape}")
    if not np.isfinite(z).all():
        raise ValueError("Logits contain non-finite values")
    if temperature <= 0.0:
        raise ValueError(f"Temperature must be > 0, got {temperature}")
    scaled = z / float(temperature)
    shifted = scaled - np.max(scaled)
    exp_vals = np.exp(shifted)
    probs = exp_vals / np.sum(exp_vals)
    return probs


def compute_entropy_norm(probs: np.ndarray) -> float:
    """Compute normalized Shannon entropy ``H_norm = -sum(p_i * ln(p_i)) / ln(77)``."""
    p = np.asarray(probs, dtype=np.float64)
    positive = p[p > 0.0]
    entropy = -float(np.sum(positive * np.log(positive)))
    norm = entropy / _LN_NUM_LABELS
    return min(1.0, max(0.0, norm))


def compute_energy_score(raw_logits: np.ndarray, energy_temperature: float = 1.0) -> float:
    """Compute raw-logit energy ``E = -T_e * ln(sum(exp(z_i / T_e)))`` (higher = more OOS)."""
    z = np.asarray(raw_logits, dtype=np.float64)
    if z.shape != (NUM_LABELS,):
        raise ValueError(f"Expected logits shape ({NUM_LABELS},), got {z.shape}")
    if not np.isfinite(z).all():
        raise ValueError("Logits contain non-finite values")
    if energy_temperature <= 0.0:
        raise ValueError(f"Energy temperature must be > 0, got {energy_temperature}")
    t_e = float(energy_temperature)
    scaled = z / t_e
    max_val = float(np.max(scaled))
    lse = max_val + math.log(float(np.sum(np.exp(scaled - max_val))))
    return -t_e * lse


def _policy_to_mapping(policy: RoutingPolicy | Mapping[str, Any]) -> Mapping[str, Any]:
    if isinstance(policy, RoutingPolicy):
        return policy.model_dump()
    return policy


@dataclass(frozen=True)
class DecisionResult:
    action: RouteAction
    reason_codes: tuple[ReasonCode, ...]
    oos_flagged: bool
    cross_queue_conflict: bool
    margin: float
    risk_tier: RiskTier
    top1_queue: QueueInfo
    top2_queue: QueueInfo


def evaluate_decision(
    *,
    top1: str,
    p1: float,
    top2: str,
    p2: float,
    entropy_norm: float,
    energy_score: float,
    contracts: ContractBundle,
    policy: RoutingPolicy | Mapping[str, Any],
) -> DecisionResult:
    """Apply the exact frozen v1.1.0 decision precedence rules (CONTRACTS.md §4).

    1. OOS guardrail (strict ``>`` on energy threshold).
    2. Cross-queue conflict (``queue(top1) != queue(top2)`` and ``margin <= cap``):
       - ``p1 < assist_min_p1`` -> ``HUMAN_ESCALATE_CROSS_QUEUE_BELOW_ASSIST_FLOOR``
       - either queue ``HIGH`` risk -> ``HUMAN_ESCALATE_CROSS_QUEUE_HIGH_RISK``
       - else -> ``AGENT_ASSIST_CROSS_QUEUE_CONFLICT``
    3. Tier gates using the predicted top-1 queue's risk tier:
       - ``>=`` for p1/margin floors, ``<=`` for entropy cap -> ``AUTO_ROUTE_GATES_PASSED``
       - ``p1 >= assist_min_p1`` -> ``AGENT_ASSIST`` with failed codes in fixed order:
         ``LOW_MARGIN``, ``HIGH_ENTROPY``, ``P1_BELOW_AUTO_FLOOR``
       - else -> ``HUMAN_ESCALATE_P1_BELOW_ASSIST_FLOOR``
    """
    cfg = _policy_to_mapping(policy)
    top1_qid = contracts.intent_to_queue[top1]
    top2_qid = contracts.intent_to_queue[top2]
    top1_queue = contracts.queues[top1_qid]
    top2_queue = contracts.queues[top2_qid]
    tier: RiskTier = top1_queue.risk_tier

    margin = p1 - p2
    oos_cfg = cfg["oos_guardrail"]
    xq_cfg = cfg["cross_queue_check"]
    thresholds = cfg["tier_thresholds"][tier]

    oos_flagged = bool(oos_cfg["enabled"]) and (energy_score > float(oos_cfg["energy_threshold"]))
    cross_queue_conflict = (
        bool(xq_cfg["enabled"])
        and (top1_qid != top2_qid)
        and (margin <= float(xq_cfg["max_margin_for_dual_intent_flag"]))
    )

    assist_min_p1 = float(thresholds["assist_min_p1"])
    auto_min_p1 = float(thresholds["auto_min_p1"])
    auto_min_margin = float(thresholds["auto_min_margin"])
    auto_max_entropy = float(thresholds["auto_max_entropy"])

    if oos_flagged:
        action: RouteAction = "HUMAN_ESCALATE"
        codes: list[ReasonCode] = ["HUMAN_ESCALATE_OOS_HIGH_ENERGY"]
    elif cross_queue_conflict:
        if p1 < assist_min_p1:
            action = "HUMAN_ESCALATE"
            codes = ["HUMAN_ESCALATE_CROSS_QUEUE_BELOW_ASSIST_FLOOR"]
        elif top1_queue.risk_tier == "HIGH" or top2_queue.risk_tier == "HIGH":
            # Per docs/CONTRACTS.md §4, HIGH-risk cross-queue escalation is unconditional
            # once p1 clears the assist floor.
            action = "HUMAN_ESCALATE"
            codes = ["HUMAN_ESCALATE_CROSS_QUEUE_HIGH_RISK"]
        else:
            action = "AGENT_ASSIST"
            codes = ["AGENT_ASSIST_CROSS_QUEUE_CONFLICT"]
    else:
        failed: list[ReasonCode] = []
        if margin < auto_min_margin:
            failed.append("AGENT_ASSIST_LOW_MARGIN")
        if entropy_norm > auto_max_entropy:
            failed.append("AGENT_ASSIST_HIGH_ENTROPY")
        if p1 < auto_min_p1:
            failed.append("AGENT_ASSIST_P1_BELOW_AUTO_FLOOR")

        if not failed:
            action = "AUTO_ROUTE"
            codes = ["AUTO_ROUTE_GATES_PASSED"]
        elif p1 >= assist_min_p1:
            action = "AGENT_ASSIST"
            codes = failed
        else:
            action = "HUMAN_ESCALATE"
            codes = ["HUMAN_ESCALATE_P1_BELOW_ASSIST_FLOOR"]

    return DecisionResult(
        action=action,
        reason_codes=tuple(codes),
        oos_flagged=oos_flagged,
        cross_queue_conflict=cross_queue_conflict,
        margin=margin,
        risk_tier=tier,
        top1_queue=top1_queue,
        top2_queue=top2_queue,
    )


def build_explanation(
    *,
    action: RouteAction,
    top1_queue: QueueInfo,
    top2_queue: QueueInfo,
    signals: Signals,
    reason_codes: tuple[ReasonCode, ...],
) -> str:
    """Build a plain-English rationale from trusted queue names, codes, and numbers only."""
    pct = f"{signals.p1 * 100:.1f}%"
    margin_pct = f"{signals.margin * 100:.1f} pts"
    tier = top1_queue.risk_tier

    if action == "AUTO_ROUTE":
        return (
            f"Routed automatically to {top1_queue.name}: calibrated confidence {pct} "
            f"passes the {tier} tier floor with margin {margin_pct} and "
            f"normalized entropy {signals.entropy_norm:.2f}."
        )
    if "HUMAN_ESCALATE_OOS_HIGH_ENERGY" in reason_codes:
        return (
            f"Escalated to human review: high energy score ({signals.energy_score:.2f}) "
            f"flagged the message as potentially out of scope. "
            f"Top-1 queue remains {top1_queue.name} ({tier} risk)."
        )
    if "HUMAN_ESCALATE_CROSS_QUEUE_BELOW_ASSIST_FLOOR" in reason_codes:
        return (
            f"Escalated to human review: close match between {top1_queue.name} and "
            f"{top2_queue.name} (margin {margin_pct}) with confidence {pct} below "
            f"the {tier} assist floor."
        )
    if "HUMAN_ESCALATE_CROSS_QUEUE_HIGH_RISK" in reason_codes:
        return (
            f"Escalated to human review: dual-intent conflict between {top1_queue.name} "
            f"and {top2_queue.name} (margin {margin_pct}) involves a HIGH-risk queue."
        )
    if "HUMAN_ESCALATE_P1_BELOW_ASSIST_FLOOR" in reason_codes:
        return (
            f"Escalated to human review: calibrated confidence {pct} is below the "
            f"{tier} tier assist floor for {top1_queue.name}."
        )
    if "AGENT_ASSIST_CROSS_QUEUE_CONFLICT" in reason_codes:
        return (
            f"Sent to agent assist: close cross-queue match between {top1_queue.name} "
            f"and {top2_queue.name} (margin {margin_pct}, confidence {pct})."
        )

    labels = {
        "AGENT_ASSIST_LOW_MARGIN": "low top-2 margin",
        "AGENT_ASSIST_HIGH_ENTROPY": "high entropy",
        "AGENT_ASSIST_P1_BELOW_AUTO_FLOOR": f"confidence below the {tier} auto floor",
    }
    reasons = ", ".join(labels[code] for code in reason_codes if code in labels)
    return (
        f"Sent to agent assist for {top1_queue.name} ({tier} risk, confidence {pct}): "
        f"{reasons}."
    )


def build_route_response(
    *,
    request_id: str,
    model: ModelName,
    top3: list[Top3Item],
    signals: Signals,
    decision: DecisionResult,
    latency_ms: float,
    runtime_used: RuntimeUsed,
    model_version: str,
    policy_version: str,
    policy_overridden: bool,
) -> RouteResponse:
    """Construct a ``RouteResponse`` enforcing all judged-field and contract invariants."""
    explanation = build_explanation(
        action=decision.action,
        top1_queue=decision.top1_queue,
        top2_queue=decision.top2_queue,
        signals=signals,
        reason_codes=decision.reason_codes,
    )
    return RouteResponse(
        request_id=request_id,
        model=model,
        predicted_intent=top3[0].intent,
        confidence=signals.p1,
        review_recommendation=decision.action,
        needs_review=decision.action != "AUTO_ROUTE",
        action=decision.action,
        queue=QueueRef(id=decision.top1_queue.id, name=decision.top1_queue.name),
        risk_tier=decision.risk_tier,
        top3=top3,
        signals=signals,
        reason_codes=list(decision.reason_codes),
        explanation=explanation,
        latency_ms=max(0.0, float(latency_ms)),
        runtime_used=runtime_used,
        model_version=model_version,
        policy_version=policy_version,
        policy_overridden=policy_overridden,
        contract_version="1.1.0",
    )


def route_logits(
    raw_logits: np.ndarray,
    *,
    model: ModelName,
    request_id: str,
    latency_ms: float,
    runtime_used: RuntimeUsed,
    model_version: str,
    contracts: ContractBundle,
    snapshot: PolicySnapshot,
) -> RouteResponse:
    """Run calibration, signal extraction, 3-gate routing, and response assembly."""
    policy = snapshot.policy
    probs = compute_probabilities(raw_logits, policy.calibration.temperature)
    entropy_norm = compute_entropy_norm(probs)
    energy_score = compute_energy_score(raw_logits, policy.oos_guardrail.energy_temperature)

    top3_indices = np.argsort(-probs, kind="stable")[:3]
    top3: list[Top3Item] = []
    for idx in top3_indices:
        intent: IntentLabel = contracts.id2label[int(idx)]  # type: ignore[assignment]
        qid = contracts.intent_to_queue[intent]
        queue = contracts.queues[qid]
        top3.append(
            Top3Item(
                intent=intent,
                probability=min(1.0, max(0.0, float(probs[int(idx)]))),
                queue_id=qid,
                risk_tier=queue.risk_tier,
            )
        )

    p1 = top3[0].probability
    p2 = top3[1].probability
    decision = evaluate_decision(
        top1=top3[0].intent,
        p1=p1,
        top2=top3[1].intent,
        p2=p2,
        entropy_norm=entropy_norm,
        energy_score=energy_score,
        contracts=contracts,
        policy=policy,
    )
    signals = Signals(
        p1=p1,
        p2=p2,
        margin=min(1.0, max(0.0, p1 - p2)),
        entropy_norm=entropy_norm,
        energy_score=energy_score,
        oos_flagged=decision.oos_flagged,
        cross_queue_conflict=decision.cross_queue_conflict,
    )
    return build_route_response(
        request_id=request_id,
        model=model,
        top3=top3,
        signals=signals,
        decision=decision,
        latency_ms=latency_ms,
        runtime_used=runtime_used,
        model_version=model_version,
        policy_version=snapshot.policy_version,
        policy_overridden=snapshot.policy_overridden,
    )


def compute_delta_flags(
    baseline: RouteResponse,
    tuned: RouteResponse,
    *,
    confidence_shift_threshold: float = 0.05,
) -> list[DeltaFlag]:
    """Compute canonical comparison delta flags between baseline and tuned responses."""
    flags: list[DeltaFlag] = []
    if baseline.action != tuned.action:
        flags.append("ACTION_CHANGED")
    if baseline.risk_tier != tuned.risk_tier:
        flags.append("RISK_TIER_CHANGED")
    if baseline.queue.id != tuned.queue.id:
        flags.append("QUEUE_CHANGED")
    if baseline.predicted_intent != tuned.predicted_intent:
        flags.append("INTENT_CHANGED")
    if baseline.signals.oos_flagged != tuned.signals.oos_flagged:
        flags.append("OOS_FLAG_CHANGED")
    if baseline.signals.cross_queue_conflict != tuned.signals.cross_queue_conflict:
        flags.append("CONFLICT_FLAG_CHANGED")
    if abs(tuned.confidence - baseline.confidence) >= confidence_shift_threshold:
        flags.append("CONFIDENCE_SHIFT")
    return flags


@dataclass(frozen=True)
class PolicySnapshot:
    model: ModelName
    base_version: str
    overlay_version: str
    policy_version: str
    policy_overridden: bool
    policy: RoutingPolicy


def _prune_empty_mappings(patch: Mapping[str, Any]) -> dict[str, Any]:
    """Recursively drop ``None`` values and mappings with no leaf overrides."""
    cleaned: dict[str, Any] = {}
    for key, value in patch.items():
        if value is None:
            continue
        if isinstance(value, Mapping):
            nested = _prune_empty_mappings(value)
            if nested:
                cleaned[key] = nested
        else:
            cleaned[key] = value
    return cleaned


def _deep_merge(base: dict[str, Any], patch: Mapping[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in patch.items():
        if value is None:
            continue
        if isinstance(value, Mapping) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


class PolicyManager:
    """Thread-safe per-model policy store supporting validated in-memory overlays."""

    def __init__(self, base_policies: Mapping[ModelName, RoutingPolicy]) -> None:
        self._lock = threading.Lock()
        self._base: dict[ModelName, RoutingPolicy] = dict(base_policies)
        self._effective: dict[ModelName, RoutingPolicy] = dict(base_policies)
        self._overlay_seq: dict[ModelName, int] = {m: 0 for m in base_policies}
        self._overridden: dict[ModelName, bool] = {m: False for m in base_policies}

    def snapshot(self, model: ModelName) -> PolicySnapshot:
        with self._lock:
            base = self._base[model]
            effective = self._effective[model]
            overridden = self._overridden[model]
            overlay_version = f"overlay-{self._overlay_seq[model]}" if overridden else "none"
            policy_version = overlay_version if overridden else base.model_version
            return PolicySnapshot(
                model=model,
                base_version=base.model_version,
                overlay_version=overlay_version,
                policy_version=policy_version,
                policy_overridden=overridden,
                policy=effective,
            )

    def to_response(self, model: ModelName) -> PolicyResponse:
        snap = self.snapshot(model)
        return PolicyResponse(
            model=snap.model,
            base_version=snap.base_version,
            overlay_version=snap.overlay_version,
            policy_overridden=snap.policy_overridden,
            policy=snap.policy,
        )

    def apply_overlay(self, request: PolicyOverlayRequest) -> PolicySnapshot:
        raw_patch = request.model_dump(exclude={"model"}, exclude_none=True)
        patch = _prune_empty_mappings(raw_patch)
        if not patch:
            raise PolicyValidationError("Policy overlay must specify at least one field to update.")
        model = request.model
        with self._lock:
            merged_dict = _deep_merge(self._effective[model].model_dump(), patch)
            try:
                validated = RoutingPolicy.model_validate(merged_dict)
            except Exception as exc:
                raise PolicyValidationError(f"Invalid merged policy for {model}: {exc}") from exc
            self._effective[model] = validated
            self._overlay_seq[model] += 1
            self._overridden[model] = True
            overlay_version = f"overlay-{self._overlay_seq[model]}"
            return PolicySnapshot(
                model=model,
                base_version=self._base[model].model_version,
                overlay_version=overlay_version,
                policy_version=overlay_version,
                policy_overridden=True,
                policy=validated,
            )

    def reset(self, model: Literal["tuned", "baseline", "both"] = "tuned") -> None:
        """Reset effective policy to base; ``_overlay_seq`` stays monotonic to avoid version reuse."""
        with self._lock:
            targets: tuple[ModelName, ...] = ("tuned", "baseline") if model == "both" else (model,)
            for name in targets:
                self._effective[name] = self._base[name]
                self._overridden[name] = False


def verify_admin_token(provided: str | None, expected: str | None) -> bool:
    """Optional constant-time ADMIN_TOKEN guard for mutating endpoints."""
    if not expected:
        return True
    if not provided:
        return False
    return hmac.compare_digest(
        provided.strip().encode("utf-8"),
        expected.strip().encode("utf-8"),
    )
