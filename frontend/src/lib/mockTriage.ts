import {
  evaluateRoutingDecision,
  resolveQueueEntry,
  type QueueMapData,
} from "./policyMath";
import { matchMockScenario, type PresetCategory } from "./triagePresets";
import type {
  CompareResponse,
  DeltaFlag,
  ModelKey,
  PolicyConfig,
  RouteResponse,
  TopKPrediction,
} from "./types";

interface Top3ProbSpec {
  intent: string;
  probability: number;
}

interface MockScenarioSpec {
  requestId: string;
  top3: [Top3ProbSpec, Top3ProbSpec, Top3ProbSpec];
  entropyNorm: number;
  energyScore: number;
  latencyMs: number;
  explanationPrefix: string;
  baseline?: {
    top3: [Top3ProbSpec, Top3ProbSpec, Top3ProbSpec];
    entropyNorm: number;
    energyScore: number;
    latencyMs: number;
  };
}

function resolveTop3(
  specs: [Top3ProbSpec, Top3ProbSpec, Top3ProbSpec],
  queueMap: QueueMapData,
): [TopKPrediction, TopKPrediction, TopKPrediction] {
  const mapped = specs.map((item) => {
    const qId = queueMap.intent_to_queue[item.intent];
    if (!qId) {
      throw new Error(`Intent "${item.intent}" missing from queue_map.json`);
    }
    const q = resolveQueueEntry(queueMap, qId);
    return {
      intent: item.intent,
      probability: item.probability,
      queue_id: q.id,
      risk_tier: q.risk_tier,
    };
  });
  return [mapped[0], mapped[1], mapped[2]];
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

const SCENARIO_SPECS: Record<PresetCategory, MockScenarioSpec> = {
  auto_route: {
    requestId: "req_0123456789abcdef",
    top3: [
      { intent: "transfer_not_received_by_recipient", probability: 0.92 },
      { intent: "pending_transfer", probability: 0.04 },
      { intent: "transfer_timing", probability: 0.02 },
    ],
    entropyNorm: 0.11,
    energyScore: -8.8,
    latencyMs: 18.4,
    explanationPrefix: "Illustrative mock: clear transfer delay passes all MEDIUM-tier gates.",
    baseline: {
      top3: [
        { intent: "transfer_not_received_by_recipient", probability: 0.87 },
        { intent: "pending_transfer", probability: 0.07 },
        { intent: "transfer_timing", probability: 0.03 },
      ],
      entropyNorm: 0.24,
      energyScore: -7.9,
      latencyMs: 21.7,
    },
  },
  typo_slang: {
    requestId: "req_2222333344445555",
    top3: [
      { intent: "card_swallowed", probability: 0.93 },
      { intent: "card_not_working", probability: 0.03 },
      { intent: "atm_support", probability: 0.01 },
    ],
    entropyNorm: 0.09,
    energyScore: -8.5,
    latencyMs: 18.9,
    explanationPrefix: "Illustrative mock: typo/slang phrasing still routes cleanly to ATM & Cash.",
    baseline: {
      top3: [
        { intent: "card_swallowed", probability: 0.86 },
        { intent: "card_not_working", probability: 0.05 },
        { intent: "declined_card_payment", probability: 0.03 },
      ],
      entropyNorm: 0.62,
      energyScore: -7.4,
      latencyMs: 21.2,
    },
  },
  cross_queue: {
    requestId: "req_1111222233334444",
    top3: [
      { intent: "lost_or_stolen_card", probability: 0.46 },
      { intent: "transfer_not_received_by_recipient", probability: 0.41 },
      { intent: "compromised_card", probability: 0.06 },
    ],
    entropyNorm: 0.41,
    energyScore: -7.6,
    latencyMs: 22.1,
    explanationPrefix: "Illustrative mock: dual-intent cross-queue conflict involving HIGH-risk Fraud & Card Security.",
    baseline: {
      top3: [
        { intent: "lost_or_stolen_card", probability: 0.91 },
        { intent: "compromised_card", probability: 0.04 },
        { intent: "transfer_not_received_by_recipient", probability: 0.02 },
      ],
      entropyNorm: 0.19,
      energyScore: -8.1,
      latencyMs: 24.3,
    },
  },
  high_risk_unsure: {
    requestId: "req_5555666677778888",
    top3: [
      { intent: "card_payment_not_recognised", probability: 0.78 },
      { intent: "compromised_card", probability: 0.14 },
      { intent: "transaction_charged_twice", probability: 0.03 },
    ],
    entropyNorm: 0.24,
    energyScore: -8.4,
    latencyMs: 19.6,
    explanationPrefix: "Illustrative mock: HIGH-risk fraud queue evaluated against the stricter confidence floor.",
    baseline: {
      top3: [
        { intent: "card_payment_not_recognised", probability: 0.93 },
        { intent: "compromised_card", probability: 0.04 },
        { intent: "cash_withdrawal_not_recognised", probability: 0.01 },
      ],
      entropyNorm: 0.14,
      energyScore: -8.0,
      latencyMs: 21.9,
    },
  },
  oos_energy: {
    requestId: "req_9999aaaabbbbcccc",
    top3: [
      { intent: "age_limit", probability: 0.19 },
      { intent: "country_support", probability: 0.14 },
      { intent: "fiat_currency_support", probability: 0.11 },
    ],
    entropyNorm: 0.89,
    energyScore: -2.4,
    latencyMs: 17.8,
    explanationPrefix: "Illustrative mock: raw energy exceeds policy OOS threshold, triggering Gate 1 early exit.",
    baseline: {
      top3: [
        { intent: "country_support", probability: 0.24 },
        { intent: "age_limit", probability: 0.17 },
        { intent: "fiat_currency_support", probability: 0.12 },
      ],
      entropyNorm: 0.91,
      energyScore: -2.1,
      latencyMs: 19.2,
    },
  },
};

function evaluateSpec(
  spec: {
    requestId: string;
    top3: [Top3ProbSpec, Top3ProbSpec, Top3ProbSpec];
    entropyNorm: number;
    energyScore: number;
    latencyMs: number;
    explanationPrefix: string;
  },
  model: ModelKey,
  policy: PolicyConfig,
  queueMap: QueueMapData,
): RouteResponse {
  const top3 = resolveTop3(spec.top3, queueMap);
  const [top1, top2] = top3;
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
    top3: [...top3],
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
  const baseline = buildMockRouteResponse({ ...params, model: "baseline" });
  const tuned = buildMockRouteResponse({ ...params, model: "tuned" });
  return {
    baseline,
    tuned,
    delta_flags: buildDeltaFlags(baseline, tuned),
  };
}
