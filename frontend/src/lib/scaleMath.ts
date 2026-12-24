import type { RiskTier } from "./types";

export interface ScaleProjectionInput {
  messagesPerDay: number;
  measuredRpsPerReplica: number;
  autoRouteRate: number;
  agentAssistRate: number;
  humanEscalateRate: number;
  expectedCostPerMessage: number;
  wrongAutoRouteRate?: number;
  wrongAutoRouteRateByTier?: Partial<Record<RiskTier, number>>;
  minutesPerReview: number;
  agentShiftHours?: number;
  peakMultiplier?: number;
  targetUtilization?: number;
}

export interface ScaleProjectionOutput {
  avgRps: number;
  peakRps: number;
  replicasNeeded: number;
  autoRoutedPerDay: number;
  agentAssistPerDay: number;
  humanEscalatedPerDay: number;
  reviewsPerDay: number;
  wrongAutoRoutesByTier: Record<RiskTier, number> | null;
  wrongAutoRouteBreakdown: "per_tier" | "aggregate_only";
  wrongAutoRoutesPerDay: number;
  agentHoursPerDay: number;
  fteNeeded: number;
  costUnitsPerDay: number;
  headroomUtilization: number;
  provenance: "projected";
}

function clampNonNegative(value: number): number {
  return Number.isFinite(value) && value > 0 ? value : 0;
}

function clampUnit(value: number): number {
  if (!Number.isFinite(value) || value < 0) return 0;
  if (value > 1) return 1;
  return value;
}

/**
 * Projects daily throughput, CPU replica count, review staffing, and expected
 * cost for 1k..500k msgs/day per docs/EVALUATION.md §10.
 * All measured inputs must be supplied externally (zero hardcoded benchmarks).
 */
export function computeScaleProjection(
  input: ScaleProjectionInput,
): ScaleProjectionOutput {
  const volume = clampNonNegative(input.messagesPerDay);
  const rpsPerReplica = clampNonNegative(input.measuredRpsPerReplica);
  const autoRate = clampUnit(input.autoRouteRate);
  const assistRate = clampUnit(input.agentAssistRate);
  const escalateRate = clampUnit(input.humanEscalateRate);
  const costPerMsg = clampNonNegative(input.expectedCostPerMessage);
  const minutesPerReview = clampNonNegative(input.minutesPerReview);
  const shiftHours =
    Number.isFinite(input.agentShiftHours) && (input.agentShiftHours ?? 0) > 0
      ? (input.agentShiftHours as number)
      : 8;
  const peakMultiplier =
    Number.isFinite(input.peakMultiplier) && (input.peakMultiplier ?? 0) >= 1
      ? (input.peakMultiplier as number)
      : 3;
  const targetUtilization =
    Number.isFinite(input.targetUtilization) &&
    (input.targetUtilization ?? 0) > 0 &&
    (input.targetUtilization ?? 0) <= 1
      ? (input.targetUtilization as number)
      : 0.7;

  const avgRps = volume / 86_400;
  const peakRps = avgRps * peakMultiplier;

  // EVALUATION.md §10: replicas = ceil(peak_rps / (R_measured * 0.70))
  const effectiveRpsPerReplica = rpsPerReplica * targetUtilization;
  const replicasNeeded =
    peakRps <= 0 || effectiveRpsPerReplica <= 0
      ? 0
      : Math.max(1, Math.ceil(peakRps / effectiveRpsPerReplica));

  const autoRoutedPerDay = volume * autoRate;
  const agentAssistPerDay = volume * assistRate;
  const humanEscalatedPerDay = volume * escalateRate;
  const reviewsPerDay = agentAssistPerDay + humanEscalatedPerDay;

  const byTierRates = input.wrongAutoRouteRateByTier;
  let wrongAutoRoutesByTier: Record<RiskTier, number> | null;
  let wrongAutoRouteBreakdown: "per_tier" | "aggregate_only";
  let wrongAutoRoutesPerDay: number;

  if (byTierRates) {
    wrongAutoRouteBreakdown = "per_tier";
    wrongAutoRoutesByTier = {
      HIGH: autoRoutedPerDay * clampUnit(byTierRates.HIGH ?? 0),
      MEDIUM: autoRoutedPerDay * clampUnit(byTierRates.MEDIUM ?? 0),
      LOW: autoRoutedPerDay * clampUnit(byTierRates.LOW ?? 0),
    };
    wrongAutoRoutesPerDay =
      wrongAutoRoutesByTier.HIGH +
      wrongAutoRoutesByTier.MEDIUM +
      wrongAutoRoutesByTier.LOW;
  } else {
    wrongAutoRouteBreakdown = "aggregate_only";
    wrongAutoRoutesByTier = null;
    wrongAutoRoutesPerDay =
      autoRoutedPerDay * clampUnit(input.wrongAutoRouteRate ?? 0);
  }

  const agentHoursPerDay = (reviewsPerDay * minutesPerReview) / 60;
  const fteNeeded = agentHoursPerDay / shiftHours;
  const costUnitsPerDay = volume * costPerMsg;

  const totalCapacityRps = replicasNeeded * rpsPerReplica;
  const headroomUtilization =
    totalCapacityRps > 0 ? Math.min(1, peakRps / totalCapacityRps) : 0;

  return {
    avgRps,
    peakRps,
    replicasNeeded,
    autoRoutedPerDay,
    agentAssistPerDay,
    humanEscalatedPerDay,
    reviewsPerDay,
    wrongAutoRoutesByTier,
    wrongAutoRouteBreakdown,
    wrongAutoRoutesPerDay,
    agentHoursPerDay,
    fteNeeded,
    costUnitsPerDay,
    headroomUtilization,
    provenance: "projected",
  };
}
