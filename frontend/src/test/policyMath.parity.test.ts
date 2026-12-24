import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import {
  adaptValidationLogitsRecord,
  computeEnergy,
  computeEntropyNorm,
  evaluateDatasetSweep,
  evaluatePolicy,
  evaluateRoutingDecision,
  getIntentQueueAndTier,
  softmaxWithTemperature,
  type LabelMapData,
  type PolicySubset,
  type QueueMapData,
} from "../lib/policyMath";
import type { PolicyConfig, ReasonCode, RoutingAction } from "../lib/types";

interface PrecedenceCase {
  id: string;
  description: string;
  top1: string;
  p1: number;
  top2: string;
  p2: number;
  entropy_norm: number;
  energy_score: number;
  policy_override?: Partial<PolicySubset>;
  expected: {
    action: RoutingAction;
    reason_codes: ReasonCode[];
  };
}

interface PrecedenceFixture {
  contract_version: string;
  policy: PolicySubset;
  cases: PrecedenceCase[];
}

const contractsDir = path.resolve(import.meta.dirname, "../../../contracts");
const fixture = JSON.parse(
  fs.readFileSync(path.join(contractsDir, "mocks/precedence_cases.json"), "utf8"),
) as PrecedenceFixture;
const labelMap = JSON.parse(
  fs.readFileSync(path.join(contractsDir, "label_map.json"), "utf8"),
) as LabelMapData;
const queueMap = JSON.parse(
  fs.readFileSync(path.join(contractsDir, "queue_map.json"), "utf8"),
) as QueueMapData;
const defaultPolicy = JSON.parse(
  fs.readFileSync(path.join(contractsDir, "routing_policy.json"), "utf8"),
) as PolicyConfig;

function mergeCasePolicy(
  base: PolicySubset,
  override?: Partial<PolicySubset>,
): PolicySubset {
  if (!override) return base;
  return {
    tier_thresholds: override.tier_thresholds ?? base.tier_thresholds,
    cross_queue_check: override.cross_queue_check ?? base.cross_queue_check,
    oos_guardrail: override.oos_guardrail ?? base.oos_guardrail,
  };
}

describe("policyMath golden parity against contracts/mocks/precedence_cases.json", () => {
  it(`loads all ${fixture.cases.length} golden precedence cases`, () => {
    expect(fixture.contract_version).toBe("1.1.0");
    expect(fixture.cases.length).toBeGreaterThanOrEqual(25);
  });

  for (const tc of fixture.cases) {
    it(`matches case: ${tc.id}`, () => {
      const top1 = getIntentQueueAndTier(tc.top1, queueMap);
      const top2 = getIntentQueueAndTier(tc.top2, queueMap);
      const policy = mergeCasePolicy(fixture.policy, tc.policy_override);

      const res = evaluateRoutingDecision({
        p1: tc.p1,
        p2: tc.p2,
        entropyNorm: tc.entropy_norm,
        energyScore: tc.energy_score,
        top1QueueId: top1.queueId,
        top2QueueId: top2.queueId,
        top1Tier: top1.riskTier,
        top2Tier: top2.riskTier,
        policy,
      });

      expect(res.action).toBe(tc.expected.action);
      expect(res.reasonCodes).toEqual(tc.expected.reason_codes);
      expect(res.margin).toBeCloseTo(tc.p1 - tc.p2, 6);
    });
  }
});

describe("policyMath signal formulas and dataset sweep", () => {
  it("computes numerically stable softmax, energy (T_e=1.0), and entropy", () => {
    const logits = new Array<number>(77).fill(0);
    logits[0] = 1000;
    const probs = softmaxWithTemperature(logits, 1.0);
    expect(probs[0]).toBeCloseTo(1.0, 6);
    expect(computeEntropyNorm(probs, 77)).toBeCloseTo(0.0, 6);

    const uniform = new Array<number>(77).fill(0);
    const uniformProbs = softmaxWithTemperature(uniform, 1.0);
    expect(computeEntropyNorm(uniformProbs, 77)).toBeCloseTo(1.0, 6);
    expect(computeEnergy(uniform, 1.0)).toBeCloseTo(-Math.log(77), 6);
  });

  it("evaluates full logits and computes queue-level sweep cost", () => {
    const logits = new Array<number>(77).fill(-2);
    logits[0] = 12; // activate_my_card
    const evaluated = evaluatePolicy(logits, defaultPolicy, labelMap, queueMap);
    expect(evaluated.predictedIntent).toBe(evaluated.top3[0].intent);
    expect(evaluated.confidence).toBeCloseTo(evaluated.p1, 6);
    expect(evaluated.needsReview).toBe(evaluated.action !== "AUTO_ROUTE");

    const sweep = evaluateDatasetSweep(
      [
        { logits, trueIntent: evaluated.predictedIntent },
        { logits, trueIntent: "compromised_card" },
      ],
      defaultPolicy,
      labelMap,
      queueMap,
    );
    expect(sweep.total).toBe(2);
    expect(sweep.expectedCostTotal).toBeGreaterThanOrEqual(0);
    expect(sweep.autoRouteCoverage + sweep.agentAssistRate + sweep.humanEscalateRate).toBeCloseTo(1.0, 6);
  });

  it("adapts validation_logits rows into SweepRecord for tuned and baseline", () => {
    const adaptedTuned = adaptValidationLogitsRecord(
      { intent: "card_swallowed", logits_baseline: [1, 2], logits_tuned: [3, 4] },
      "tuned",
    );
    const adaptedBase = adaptValidationLogitsRecord(
      { intent: "card_swallowed", logits_baseline: [1, 2], logits_tuned: [3, 4] },
      "baseline",
    );
    expect(adaptedTuned).toEqual({ logits: [3, 4], trueIntent: "card_swallowed" });
    expect(adaptedBase).toEqual({ logits: [1, 2], trueIntent: "card_swallowed" });
  });
});
