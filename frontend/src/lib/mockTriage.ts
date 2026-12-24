import { evaluateRoutingDecision, resolveQueueEntry, type QueueMapData } from "./policyMath";
import { matchMockScenario, type PresetCategory } from "./triagePresets";
import type {
  CompareResponse,
  DeltaFlag,
  ModelKey,
  PolicyConfig,
  RouteResponse,
  TopKPrediction,
} from "./types";

interface MockScenarioSpec {
  requestId: string;
  top3: [TopKPrediction, TopKPrediction, TopKPrediction];
  entropyNorm: number;
  energyScore: number;
  latencyMs: number;
  explanationPrefix: string;
  baseline?: {
    top3: [TopKPrediction, TopKPrediction, TopKPrediction];
    entropyNorm: number;
    energyScore: number;
    latencyMs: number;
  };
}

function buildDeltaFlags(
  baseline: RouteResponse,
  tuned: RouteResponse,
): DeltaFlag[] {
  const flags: DeltaFlag[] = [];
  if (Math.abs(tuned.confidence - baseline.confidence) >= 0.01) {
    flags.push("CONFIDENCE_SHIFT");
  }
  if (tuned.action !== baseline.action) flags.push("ACTION_CHANGED");
  if (tuned.risk_tier !== baseline.risk_tier) flags.push("RISK_TIER_CHANGED");
  if (tuned.queue.id !== baseline.queue.id) flags.push("QUEUE_CHANGED");
  if (tuned.predicted_intent !== baseline.predicted_intent) {
    flags.push("INTENT_CHANGED");
  }
  if (tuned.signals.oos_flagged !== baseline.signals.oos_flagged) {
    flags.push("OOS_FLAG_CHANGED");
  }
  if (
    tuned.signals.cross_queue_conflict !==
    baseline.signals.cross_queue_conflict
  ) {
    flags.push("CONFLICT_FLAG_CHANGED");
  }
  return flags;
}

const SCENARIO_SPECS: Record<Exclude<PresetCategory, "auto_route">, MockScenarioSpec> = {
  cross_queue: {
    requestId: "req_1111222233334444",
    top3: [
      { intent: "pending_transfer", probability: 0.48, queue_id: "transfers_delays", risk_tier: "MEDIUM" },
      { intent: "card_payment_fee_charged", probability: 0.41, queue_id: "fees_fx", risk_tier: "LOW" },
      { intent: "transfer_timing", probability: 0.04, queue_id: "transfers_delays", risk_tier: "MEDIUM" },
    ],
    entropyNorm: 0.38,
    energyScore: -7.1,
    latencyMs: 22.1,
    explanationPrefix: "Illustrative mock: cross-queue ambiguity between Transfers & Delays and Fees & Currency.",
    baseline: {
      top3: [
        { intent: "pending_transfer", probability: 0.56, queue_id: "transfers_delays", risk_tier: "MEDIUM" },
        { intent: "card_payment_fee_charged", probability: 0.31, queue_id: "fees_fx", risk_tier: "LOW" },
        { intent: "transfer_timing", probability: 0.05, queue_id: "transfers_delays", risk_tier: "MEDIUM" },
      ],
      entropyNorm: 0.49,
      energyScore: -6.8,
      latencyMs: 24.3,
    },
  },
  high_risk_fraud: {
    requestId: "req_5555666677778888",
    top3: [
      { intent: "card_payment_not_recognised", probability: 0.78, queue_id: "fraud_card_security", risk_tier: "HIGH" },
      { intent: "compromised_card", probability: 0.14, queue_id: "fraud_card_security", risk_tier: "HIGH" },
      { intent: "transaction_charged_twice", probability: 0.03, queue_id: "card_payments", risk_tier: "MEDIUM" },
    ],
    entropyNorm: 0.24,
    energyScore: -8.4,
    latencyMs: 19.6,
    explanationPrefix: "Illustrative mock: HIGH-risk fraud queue evaluated against stricter confidence floor.",
    baseline: {
      top3: [
        { intent: "compromised_card", probability: 0.52, queue_id: "fraud_card_security", risk_tier: "HIGH" },
        { intent: "card_payment_not_recognised", probability: 0.39, queue_id: "fraud_card_security", risk_tier: "HIGH" },
        { intent: "cash_withdrawal_not_recognised", probability: 0.04, queue_id: "fraud_card_security", risk_tier: "HIGH" },
      ],
      entropyNorm: 0.46,
      energyScore: -7.5,
      latencyMs: 21.9,
    },
  },
  oos_energy: {
    requestId: "req_9999aaaabbbbcccc",
    top3: [
      { intent: "age_limit", probability: 0.19, queue_id: "account_access_security", risk_tier: "HIGH" },
      { intent: "country_support", probability: 0.14, queue_id: "account_access_security", risk_tier: "HIGH" },
      { intent: "fiat_currency_support", probability: 0.11, queue_id: "fees_fx", risk_tier: "LOW" },
    ],
    entropyNorm: 0.89,
    energyScore: -2.4,
    latencyMs: 17.8,
    explanationPrefix: "Illustrative mock: raw energy exceeds policy OOS threshold, triggering Gate 1 early exit.",
    baseline: {
      top3: [
        { intent: "country_support", probability: 0.24, queue_id: "account_access_security", risk_tier: "HIGH" },
        { intent: "age_limit", probability: 0.17, queue_id: "account_access_security", risk_tier: "HIGH" },
        { intent: "fiat_currency_support", probability: 0.12, queue_id: "fees_fx", risk_tier: "LOW" },
      ],
      entropyNorm: 0.91,
      energyScore: -2.1,
      latencyMs: 19.2,
    },
  },
  calibration_compare: {
    requestId: "req_ddddeeeeffff0001",
    top3: [
      { intent: "exchange_rate", probability: 0.79, queue_id: "fees_fx", risk_tier: "LOW" },
      { intent: "exchange_via_app", probability: 0.12, queue_id: "fees_fx", risk_tier: "LOW" },
      { intent: "exchange_charge", probability: 0.04, queue_id: "fees_fx", risk_tier: "LOW" },
    ],
    entropyNorm: 0.29,
    energyScore: -8.9,
    latencyMs: 18.9,
    explanationPrefix: "Illustrative mock: calibrated LOW-tier prediction passes all 3 routing gates.",
    baseline: {
      top3: [
        { intent: "exchange_rate", probability: 0.68, queue_id: "fees_fx", risk_tier: "LOW" },
        { intent: "exchange_via_app", probability: 0.21, queue_id: "fees_fx", risk_tier: "LOW" },
        { intent: "exchange_charge", probability: 0.05, queue_id: "fees_fx", risk_tier: "LOW" },
      ],
      entropyNorm: 0.61,
      energyScore: -7.9,
      latencyMs: 21.4,
    },
  },
};

function evaluateSpec(
  spec: {
    requestId: string;
    top3: [TopKPrediction, TopKPrediction, TopKPrediction];
    entropyNorm: number;
    energyScore: number;
    latencyMs: number;
    explanationPrefix: string;
  },
  model: ModelKey,
  policy: PolicyConfig,
  queueMap: QueueMapData,
): RouteResponse {
  const [top1, top2] = spec.top3;
  const top1Queue = resolveQueueEntry(queueMap, top1.queue_id);
  const top2Queue = resolveQueueEntry(queueMap, top2.queue_id);

  const decision = evaluateRoutingDecision({
    p1: top1.probability,
    p2: top2.probability,
    entropyNorm: spec.entropyNorm,
    energyScore: spec.energyScore,
    top1QueueId: top1.queue_id,
    top2QueueId: top2.queue_id,
    top1Tier: top1Queue.risk_tier,
    top2Tier: top2Queue.risk_tier,
    policy,
  });

  return {
    request_id: spec.requestId,
    model,
    predicted_intent: top1.intent,
    confidence: top1.probability,
    review_recommendation: decision.action,
    needs_review: decision.action !== "AUTO_ROUTE",
    action: decision.action,
    queue: { id: top1Queue.id, name: top1Queue.name },
    risk_tier: top1Queue.risk_tier,
    top3: [...spec.top3],
    signals: {
      p1: top1.probability,
      p2: top2.probability,
      margin: Number(decision.margin.toFixed(4)),
      entropy_norm: spec.entropyNorm,
      energy_score: spec.energyScore,
      oos_flagged: decision.oosFlagged,
      cross_queue_conflict: decision.crossQueueConflict,
    },
    reason_codes: decision.reasonCodes,
    explanation: `${spec.explanationPrefix} Decision: ${decision.action} (${decision.reasonCodes.join(", ")}).`,
    latency_ms: spec.latencyMs,
    runtime_used: "onnx_int8",
    model_version: model === "tuned" ? "tuned-rung4" : "baseline-rung0",
    policy_version: `${model}-v${policy.contract_version}`,
    policy_overridden: false,
    contract_version: policy.contract_version,
  };
}

export function buildMockRouteResponse(params: {
  text: string;
  model: ModelKey;
  sampleRoute: RouteResponse;
  sampleCompare: CompareResponse;
  policy: PolicyConfig;
  queueMap: QueueMapData;
}): RouteResponse {
  const scenario = matchMockScenario(params.text);
  if (scenario === "auto_route") {
    const base =
      params.model === "baseline"
        ? params.sampleCompare.baseline
        : params.sampleRoute;
    const top1 = base.top3[0];
    const top2 = base.top3[1];
    const energyScore =
      base.signals.energy_score > params.policy.oos_guardrail.energy_threshold
        ? params.policy.oos_guardrail.energy_threshold - 2.6
        : base.signals.energy_score;
    const top1Queue = resolveQueueEntry(params.queueMap, top1.queue_id);
    const top2Queue = resolveQueueEntry(params.queueMap, top2.queue_id);
    const decision = evaluateRoutingDecision({
      p1: top1.probability,
      p2: top2.probability,
      entropyNorm: base.signals.entropy_norm,
      energyScore,
      top1QueueId: top1.queue_id,
      top2QueueId: top2.queue_id,
      top1Tier: top1Queue.risk_tier,
      top2Tier: top2Queue.risk_tier,
      policy: params.policy,
    });
    return {
      ...base,
      model: params.model,
      action: decision.action,
      review_recommendation: decision.action,
      needs_review: decision.action !== "AUTO_ROUTE",
      signals: {
        ...base.signals,
        energy_score: energyScore,
        oos_flagged: decision.oosFlagged,
        cross_queue_conflict: decision.crossQueueConflict,
      },
      reason_codes: decision.reasonCodes,
    };
  }

  const spec = SCENARIO_SPECS[scenario];
  if (params.model === "baseline" && spec.baseline) {
    return evaluateSpec(
      {
        ...spec.baseline,
        requestId: spec.requestId,
        explanationPrefix: `${spec.explanationPrefix} (baseline raw softmax)`,
      },
      "baseline",
      params.policy,
      params.queueMap,
    );
  }
  return evaluateSpec(spec, params.model, params.policy, params.queueMap);
}

export function buildMockCompareResponse(params: {
  text: string;
  sampleRoute: RouteResponse;
  sampleCompare: CompareResponse;
  policy: PolicyConfig;
  queueMap: QueueMapData;
}): CompareResponse {
  const scenario = matchMockScenario(params.text);
  if (scenario === "auto_route") {
    const baseline = buildMockRouteResponse({ ...params, model: "baseline" });
    const tuned = buildMockRouteResponse({ ...params, model: "tuned" });
    return {
      baseline,
      tuned,
      delta_flags: buildDeltaFlags(baseline, tuned),
    };
  }
  const baseline = buildMockRouteResponse({ ...params, model: "baseline" });
  const tuned = buildMockRouteResponse({ ...params, model: "tuned" });
  return {
    baseline,
    tuned,
    delta_flags: buildDeltaFlags(baseline, tuned),
  };
}
