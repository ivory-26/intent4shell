export interface ScaleProjectionInput {
  messagesPerDay: number;
  measuredRpsPerReplica: number;
  autoRouteRate: number;
  agentAssistRate: number;
  humanEscalateRate: number;
  expectedCostPerMessage: number;
  wrongAutoRouteRate?: number;
  minutesPerReview: number;
  agentShiftHours?: number;
  peakMultiplier?: number;
  headroomFactor?: number;
}

export interface ScaleProjectionOutput {
  avgRps: number;
  peakRps: number;
  replicasNeeded: number;
  autoRoutedPerDay: number;
  agentAssistPerDay: number;
  humanEscalatedPerDay: number;
  reviewsPerDay: number;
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
 * cost for 1k..500k msgs/day. All measured inputs must be supplied externally
 * from k6_summary.json / eval_summary.json (zero hardcoded benchmarks).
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
  const wrongAutoRate = clampUnit(input.wrongAutoRouteRate ?? 0);
  const minutesPerReview = clampNonNegative(input.minutesPerReview);
  const shiftHours =
    Number.isFinite(input.agentShiftHours) && (input.agentShiftHours ?? 0) > 0
      ? (input.agentShiftHours as number)
      : 8;
  const peakMultiplier =
    Number.isFinite(input.peakMultiplier) && (input.peakMultiplier ?? 0) >= 1
      ? (input.peakMultiplier as number)
      : 3;
  const headroomFactor =
    Number.isFinite(input.headroomFactor) && (input.headroomFactor ?? 0) >= 1
      ? (input.headroomFactor as number)
      : 1.5;

  const avgRps = volume / 86_400;
  const peakRps = avgRps * peakMultiplier;

  const replicasNeeded =
    peakRps <= 0 || rpsPerReplica <= 0
      ? 0
      : Math.max(1, Math.ceil((peakRps * headroomFactor) / rpsPerReplica));

  const autoRoutedPerDay = volume * autoRate;
  const agentAssistPerDay = volume * assistRate;
  const humanEscalatedPerDay = volume * escalateRate;
  const reviewsPerDay = agentAssistPerDay + humanEscalatedPerDay;
  const wrongAutoRoutesPerDay = autoRoutedPerDay * wrongAutoRate;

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
    wrongAutoRoutesPerDay,
    agentHoursPerDay,
    fteNeeded,
    costUnitsPerDay,
    headroomUtilization,
    provenance: "projected",
  };
}
