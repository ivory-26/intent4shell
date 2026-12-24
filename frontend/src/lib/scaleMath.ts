export interface ScaleProjectionInput {
  messagesPerDay: number;
  measuredRpsPerReplica: number;
  reviewRate: number;
  minutesPerReview: number;
  peakMultiplier?: number;
}

export interface ScaleProjectionOutput {
  avgRps: number;
  peakRps: number;
  replicasNeeded: number;
  reviewsPerDay: number;
  agentHoursPerDay: number;
  fteNeeded: number;
  provenance: "projected";
}

/**
 * Projects throughput, replica count, and review workload for 1k..500k msgs/day.
 * Full implementation and Vitest parity land in Issue #15.
 */
export function computeScaleProjection(
  _input: ScaleProjectionInput,
): ScaleProjectionOutput {
  throw new Error("computeScaleProjection is scheduled for Issue #15");
}
