import type {
  PolicyConfig,
  ReasonCode,
  RiskTier,
  RoutingAction,
  TopKPrediction,
} from "./types";

export interface LabelMapData {
  num_labels: number;
  id2label: Record<string, string>;
  label2id?: Record<string, number>;
}

export interface QueueMapEntry {
  id: string;
  name: string;
  risk_tier: RiskTier;
}

export interface QueueMapData {
  queues: Record<string, QueueMapEntry> | QueueMapEntry[];
  intent_to_queue: Record<string, string>;
}

export interface PolicySubset {
  tier_thresholds: PolicyConfig["tier_thresholds"];
  cross_queue_check: PolicyConfig["cross_queue_check"];
  oos_guardrail: Pick<PolicyConfig["oos_guardrail"], "enabled" | "energy_threshold"> & {
    energy_temperature?: number;
  };
  calibration?: { temperature: number };
  cost_matrix?: PolicyConfig["cost_matrix"];
}

export interface DecisionResult {
  action: RoutingAction;
  reasonCodes: ReasonCode[];
  oosFlagged: boolean;
  crossQueueConflict: boolean;
  margin: number;
}

export interface EvaluatedRoute {
  predictedIntent: string;
  confidence: number;
  action: RoutingAction;
  reviewRecommendation: RoutingAction;
  needsReview: boolean;
  queueId: string;
  riskTier: RiskTier;
  top3: TopKPrediction[];
  p1: number;
  p2: number;
  margin: number;
  entropyNorm: number;
  energyScore: number;
  oosFlagged: boolean;
  crossQueueConflict: boolean;
  reasonCodes: ReasonCode[];
}

export interface SweepRecord {
  logits: number[];
  trueIntent?: string;
}

/**
 * Shape of a row in contracts/schemas/validation_logits.schema.json.
 */
export interface ValidationLogitsRecord {
  /** Split label from validation_logits.schema.json ("val" | "test"). */
  split?: string;
  intent: string;
  logits_baseline: number[];
  logits_tuned: number[];
}

/**
 * Adapts a validation_logits report row into a SweepRecord for Policy Workbench sweeps.
 */
export function adaptValidationLogitsRecord(
  record: ValidationLogitsRecord,
  model: "tuned" | "baseline" = "tuned",
): SweepRecord {
  return {
    logits: model === "tuned" ? record.logits_tuned : record.logits_baseline,
    trueIntent: record.intent,
  };
}

export interface DatasetSweepSummary {
  total: number;
  counts: Record<RoutingAction, number>;
  autoRouteCoverage: number;
  agentAssistRate: number;
  humanEscalateRate: number;
  autoRouteQueuePrecision: number | null;
  highRiskAutoErrors: number;
  expectedCostTotal: number;
  expectedCostMean: number;
  costComponents: {
    wrongAutoHigh: number;
    wrongAutoMedium: number;
    wrongAutoLow: number;
    unnecessaryAssist: number;
    unnecessaryEscalate: number;
  };
}

export function resolveQueueEntry(
  queueMap: QueueMapData,
  queueId: string,
): QueueMapEntry {
  if (Array.isArray(queueMap.queues)) {
    const found = queueMap.queues.find((q) => q.id === queueId);
    if (!found) {
      throw new Error(`Unknown queue id: ${queueId}`);
    }
    return found;
  }
  const entry = queueMap.queues[queueId];
  if (!entry) {
    throw new Error(`Unknown queue id: ${queueId}`);
  }
  return entry;
}

export function getIntentQueueAndTier(
  intent: string,
  queueMap: QueueMapData,
): { queueId: string; riskTier: RiskTier } {
  const queueId = queueMap.intent_to_queue[intent];
  if (!queueId) {
    throw new Error(`Intent missing from queue_map: ${intent}`);
  }
  const entry = resolveQueueEntry(queueMap, queueId);
  return { queueId, riskTier: entry.risk_tier };
}

/**
 * Numerically stable temperature-scaled softmax.
 */
export function softmaxWithTemperature(
  logits: readonly number[],
  temperature = 1.0,
): number[] {
  if (logits.length === 0) return [];
  const t = temperature > 0 && Number.isFinite(temperature) ? temperature : 1.0;
  let maxScaled = -Infinity;
  for (let i = 0; i < logits.length; i++) {
    const v = logits[i] / t;
    if (v > maxScaled) maxScaled = v;
  }
  const exps = new Array<number>(logits.length);
  let sumExp = 0;
  for (let i = 0; i < logits.length; i++) {
    const e = Math.exp(logits[i] / t - maxScaled);
    exps[i] = e;
    sumExp += e;
  }
  return exps.map((e) => e / sumExp);
}

/**
 * Raw-logit Energy OOD score: E = -T_e * ln(sum(exp(z_i / T_e))).
 * Higher energy means more OOS-like. Default T_e = 1.0 per CONTRACTS.md.
 */
export function computeEnergy(
  rawLogits: readonly number[],
  energyTemperature = 1.0,
): number {
  if (rawLogits.length === 0) return 0;
  const te =
    energyTemperature > 0 && Number.isFinite(energyTemperature)
      ? energyTemperature
      : 1.0;
  let maxScaled = -Infinity;
  for (let i = 0; i < rawLogits.length; i++) {
    const v = rawLogits[i] / te;
    if (v > maxScaled) maxScaled = v;
  }
  let sumExp = 0;
  for (let i = 0; i < rawLogits.length; i++) {
    sumExp += Math.exp(rawLogits[i] / te - maxScaled);
  }
  return -te * (maxScaled + Math.log(sumExp));
}

/**
 * Normalized Shannon entropy H_norm = -sum(p_i * ln(p_i)) / ln(K).
 */
export function computeEntropyNorm(
  probs: readonly number[],
  numClasses = probs.length,
): number {
  if (probs.length <= 1 || numClasses <= 1) return 0;
  let h = 0;
  for (let i = 0; i < probs.length; i++) {
    const p = probs[i];
    if (p > 0) {
      h -= p * Math.log(p);
    }
  }
  const norm = h / Math.log(numClasses);
  if (norm < 0) return 0;
  if (norm > 1) return 1;
  return norm;
}

/**
 * Evaluates the frozen v1.2.0 3-gate routing precedence rules:
 * 1. Energy OOS guardrail (strict >)
 * 2. Cross-queue conflict (margin <= cap; HIGH on either queue escalates unconditionally)
 * 3. Top-1 queue risk-tier gates (p1 >=, margin >=, entropy <=)
 */
export function evaluateRoutingDecision(params: {
  p1: number;
  p2: number;
  entropyNorm: number;
  energyScore: number;
  top1QueueId: string;
  top2QueueId: string;
  top1Tier: RiskTier;
  top2Tier: RiskTier;
  policy: PolicySubset;
}): DecisionResult {
  const {
    p1,
    p2,
    entropyNorm,
    energyScore,
    top1QueueId,
    top2QueueId,
    top1Tier,
    top2Tier,
    policy,
  } = params;

  const margin = p1 - p2;
  const oosFlagged =
    policy.oos_guardrail.enabled &&
    energyScore > policy.oos_guardrail.energy_threshold;

  const crossQueueConflict =
    policy.cross_queue_check.enabled &&
    top1QueueId !== top2QueueId &&
    margin <= policy.cross_queue_check.max_margin_for_dual_intent_flag;

  // Gate 1: OOS guardrail
  if (oosFlagged) {
    return {
      action: "HUMAN_ESCALATE",
      reasonCodes: ["HUMAN_ESCALATE_OOS_HIGH_ENERGY"],
      oosFlagged,
      crossQueueConflict,
      margin,
    };
  }

  const tier = policy.tier_thresholds[top1Tier];

  // Gate 2: Cross-queue conflict
  if (crossQueueConflict) {
    if (p1 < tier.assist_min_p1) {
      return {
        action: "HUMAN_ESCALATE",
        reasonCodes: ["HUMAN_ESCALATE_CROSS_QUEUE_BELOW_ASSIST_FLOOR"],
        oosFlagged,
        crossQueueConflict,
        margin,
      };
    }
    if (top1Tier === "HIGH" || top2Tier === "HIGH") {
      return {
        action: "HUMAN_ESCALATE",
        reasonCodes: ["HUMAN_ESCALATE_CROSS_QUEUE_HIGH_RISK"],
        oosFlagged,
        crossQueueConflict,
        margin,
      };
    }
    return {
      action: "AGENT_ASSIST",
      reasonCodes: ["AGENT_ASSIST_CROSS_QUEUE_CONFLICT"],
      oosFlagged,
      crossQueueConflict,
      margin,
    };
  }

  // Gate 3: Tier thresholds (fixed reason-code order)
  const marginOk = margin >= tier.auto_min_margin;
  const entropyOk = entropyNorm <= tier.auto_max_entropy;
  const p1Ok = p1 >= tier.auto_min_p1;

  if (p1Ok && marginOk && entropyOk) {
    return {
      action: "AUTO_ROUTE",
      reasonCodes: ["AUTO_ROUTE_GATES_PASSED"],
      oosFlagged,
      crossQueueConflict,
      margin,
    };
  }

  if (p1 >= tier.assist_min_p1) {
    const codes: ReasonCode[] = [];
    if (!marginOk) codes.push("AGENT_ASSIST_LOW_MARGIN");
    if (!entropyOk) codes.push("AGENT_ASSIST_HIGH_ENTROPY");
    if (!p1Ok) codes.push("AGENT_ASSIST_P1_BELOW_AUTO_FLOOR");
    return {
      action: "AGENT_ASSIST",
      reasonCodes: codes,
      oosFlagged,
      crossQueueConflict,
      margin,
    };
  }

  return {
    action: "HUMAN_ESCALATE",
    reasonCodes: ["HUMAN_ESCALATE_P1_BELOW_ASSIST_FLOOR"],
    oosFlagged,
    crossQueueConflict,
    margin,
  };
}

/**
 * Full logit-to-decision evaluation matching contracts/CONTRACTS.md §4.
 */
export function evaluatePolicy(
  rawLogits: readonly number[],
  policy: PolicySubset,
  labelMap: LabelMapData,
  queueMap: QueueMapData,
): EvaluatedRoute {
  const temperature = policy.calibration?.temperature ?? 1.0;
  const energyTemperature = policy.oos_guardrail.energy_temperature ?? 1.0;

  const probs = softmaxWithTemperature(rawLogits, temperature);
  const energyScore = computeEnergy(rawLogits, energyTemperature);
  const entropyNorm = computeEntropyNorm(probs, labelMap.num_labels);

  const ranked = probs
    .map((probability, index) => ({ index, probability }))
    .sort((a, b) => b.probability - a.probability || a.index - b.index);

  const top3: TopKPrediction[] = ranked.slice(0, 3).map((item) => {
    const intent = labelMap.id2label[String(item.index)];
    if (!intent) {
      throw new Error(`Label index missing in label_map: ${item.index}`);
    }
    const { queueId, riskTier } = getIntentQueueAndTier(intent, queueMap);
    return {
      intent,
      probability: item.probability,
      queue_id: queueId,
      risk_tier: riskTier,
    };
  });

  const top1 = top3[0];
  const top2 = top3[1] ?? top1;
  const decision = evaluateRoutingDecision({
    p1: top1.probability,
    p2: top2.probability,
    entropyNorm,
    energyScore,
    top1QueueId: top1.queue_id,
    top2QueueId: top2.queue_id,
    top1Tier: top1.risk_tier,
    top2Tier: top2.risk_tier,
    policy,
  });

  return {
    predictedIntent: top1.intent,
    confidence: top1.probability,
    action: decision.action,
    reviewRecommendation: decision.action,
    needsReview: decision.action !== "AUTO_ROUTE",
    queueId: top1.queue_id,
    riskTier: top1.risk_tier,
    top3,
    p1: top1.probability,
    p2: top2.probability,
    margin: decision.margin,
    entropyNorm,
    energyScore,
    oosFlagged: decision.oosFlagged,
    crossQueueConflict: decision.crossQueueConflict,
    reasonCodes: decision.reasonCodes,
  };
}

/**
 * Evaluates a dataset sweep for the Policy Workbench using primary queue-level
 * cost accounting (harm uses true queue risk tier per EVALUATION.md §5).
 */
export function evaluateDatasetSweep(
  records: readonly SweepRecord[],
  policy: PolicyConfig,
  labelMap: LabelMapData,
  queueMap: QueueMapData,
): DatasetSweepSummary {
  const counts: Record<RoutingAction, number> = {
    AUTO_ROUTE: 0,
    AGENT_ASSIST: 0,
    HUMAN_ESCALATE: 0,
  };
  let autoLabeled = 0;
  let autoQueueCorrect = 0;
  let highRiskAutoErrors = 0;

  let wrongAutoHigh = 0;
  let wrongAutoMedium = 0;
  let wrongAutoLow = 0;
  let unnecessaryAssist = 0;
  let unnecessaryEscalate = 0;

  const cm = policy.cost_matrix;

  for (let i = 0; i < records.length; i++) {
    const rec = records[i];
    const result = evaluatePolicy(rec.logits, policy, labelMap, queueMap);
    counts[result.action] += 1;

    if (rec.trueIntent) {
      const truth = getIntentQueueAndTier(rec.trueIntent, queueMap);
      const queueMatch = result.queueId === truth.queueId;

      if (result.action === "AUTO_ROUTE") {
        autoLabeled += 1;
        if (queueMatch) {
          autoQueueCorrect += 1;
        } else {
          const penalty = cm.wrong_auto_route[truth.riskTier];
          if (truth.riskTier === "HIGH") {
            wrongAutoHigh += penalty;
            highRiskAutoErrors += 1;
          } else if (truth.riskTier === "MEDIUM") {
            wrongAutoMedium += penalty;
          } else {
            wrongAutoLow += penalty;
          }
        }
      } else if (result.action === "AGENT_ASSIST") {
        if (queueMatch) unnecessaryAssist += cm.unnecessary_agent_assist;
      } else if (result.action === "HUMAN_ESCALATE") {
        if (queueMatch) unnecessaryEscalate += cm.unnecessary_human_escalate;
      }
    }
  }

  const total = records.length;
  const expectedCostTotal =
    wrongAutoHigh +
    wrongAutoMedium +
    wrongAutoLow +
    unnecessaryAssist +
    unnecessaryEscalate;

  return {
    total,
    counts,
    autoRouteCoverage: total > 0 ? counts.AUTO_ROUTE / total : 0,
    agentAssistRate: total > 0 ? counts.AGENT_ASSIST / total : 0,
    humanEscalateRate: total > 0 ? counts.HUMAN_ESCALATE / total : 0,
    autoRouteQueuePrecision:
      autoLabeled > 0 ? autoQueueCorrect / autoLabeled : null,
    highRiskAutoErrors,
    expectedCostTotal,
    expectedCostMean: total > 0 ? expectedCostTotal / total : 0,
    costComponents: {
      wrongAutoHigh,
      wrongAutoMedium,
      wrongAutoLow,
      unnecessaryAssist,
      unnecessaryEscalate,
    },
  };
}
