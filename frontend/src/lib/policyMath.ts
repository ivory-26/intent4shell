import type { PolicyConfig, ReasonCode, RiskTier, RoutingAction } from "./types";

export interface DecisionResult {
  action: RoutingAction;
  reasonCodes: ReasonCode[];
  oosFlagged: boolean;
  crossQueueConflict: boolean;
}

/**
 * Computes temperature-scaled softmax probabilities.
 * Full implementation and Vitest parity land in Issue #15.
 */
export function softmaxWithTemperature(
  _logits: readonly number[],
  _temperature: number,
): number[] {
  throw new Error("softmaxWithTemperature is scheduled for Issue #15");
}

/**
 * Evaluates the 3-gate routing precedence rules (OOS -> cross-queue -> tier gates).
 * Full implementation and Vitest parity against precedence_cases.json land in Issue #15.
 */
export function evaluateRoutingDecision(_params: {
  p1: number;
  p2: number;
  entropyNorm: number;
  energyScore: number;
  top1QueueId: string;
  top2QueueId: string;
  top1Tier: RiskTier;
  top2Tier: RiskTier;
  policy: PolicyConfig;
}): DecisionResult {
  throw new Error("evaluateRoutingDecision is scheduled for Issue #15");
}
