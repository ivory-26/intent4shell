import { describe, expect, it } from "vitest";
import { computeScaleProjection } from "../lib/scaleMath";

describe("scaleMath projections (EVALUATION.md §10)", () => {
  it("uses ceil(peakRps / (R_measured * 0.70)) for replica sizing", () => {
    const res = computeScaleProjection({
      messagesPerDay: 500_000,
      measuredRpsPerReplica: 10,
      autoRouteRate: 0.7,
      agentAssistRate: 0.2,
      humanEscalateRate: 0.1,
      expectedCostPerMessage: 0.25,
      minutesPerReview: 2,
      peakMultiplier: 3,
    });
    const avgRps = 500_000 / 86_400;
    const peakRps = avgRps * 3; // ~17.361
    // 17.361 / (10 * 0.70) = 2.48 -> ceil = 3
    expect(res.avgRps).toBeCloseTo(avgRps, 6);
    expect(res.peakRps).toBeCloseTo(peakRps, 6);
    expect(res.replicasNeeded).toBe(3);

    const exactBoundary = computeScaleProjection({
      messagesPerDay: 86_400 * 7,
      measuredRpsPerReplica: 10,
      autoRouteRate: 0.7,
      agentAssistRate: 0.2,
      humanEscalateRate: 0.1,
      expectedCostPerMessage: 0.1,
      minutesPerReview: 1,
      peakMultiplier: 1,
      targetUtilization: 0.7,
    });
    expect(exactBoundary.replicasNeeded).toBe(1);
  });

  it("computes per-tier wrong auto-route counts summing to wrongAutoRoutesPerDay", () => {
    const res = computeScaleProjection({
      messagesPerDay: 100_000,
      measuredRpsPerReplica: 50,
      autoRouteRate: 0.8,
      agentAssistRate: 0.15,
      humanEscalateRate: 0.05,
      expectedCostPerMessage: 0.2,
      wrongAutoRouteRateByTier: {
        HIGH: 0.005,
        MEDIUM: 0.015,
        LOW: 0.02,
      },
      minutesPerReview: 2.5,
    });
    expect(res.autoRoutedPerDay).toBeCloseTo(80_000, 3);
    expect(res.wrongAutoRoutesByTier).toEqual({
      HIGH: 400,
      MEDIUM: 1200,
      LOW: 1600,
    });
    expect(res.wrongAutoRouteBreakdown).toBe("per_tier");
    expect(res.wrongAutoRoutesPerDay).toBe(3200);
    expect(res.provenance).toBe("projected");
  });

  it("marks aggregate-only wrongAutoRouteRate without inventing tier counts", () => {
    const res = computeScaleProjection({
      messagesPerDay: 100_000,
      measuredRpsPerReplica: 50,
      autoRouteRate: 0.8,
      agentAssistRate: 0.15,
      humanEscalateRate: 0.05,
      expectedCostPerMessage: 0.2,
      wrongAutoRouteRate: 0.02,
      minutesPerReview: 2.5,
    });
    expect(res.wrongAutoRouteBreakdown).toBe("aggregate_only");
    expect(res.wrongAutoRoutesByTier).toBeNull();
    expect(res.wrongAutoRoutesPerDay).toBeCloseTo(1_600, 3);
  });

  it("projects 1k, 50k, and 500k msgs/day monotonically and guards invalid inputs", () => {
    const base = {
      measuredRpsPerReplica: 40,
      autoRouteRate: 0.72,
      agentAssistRate: 0.18,
      humanEscalateRate: 0.1,
      expectedCostPerMessage: 0.25,
      wrongAutoRouteRate: 0.02,
      minutesPerReview: 2.5,
      peakMultiplier: 3,
    };

    const p1k = computeScaleProjection({ ...base, messagesPerDay: 1_000 });
    const p50k = computeScaleProjection({ ...base, messagesPerDay: 50_000 });
    const p500k = computeScaleProjection({ ...base, messagesPerDay: 500_000 });

    expect(p500k.avgRps).toBeGreaterThan(p50k.avgRps);
    expect(p50k.avgRps).toBeGreaterThan(p1k.avgRps);
    expect(p50k.reviewsPerDay).toBeCloseTo(14_000, 3);
    expect(p50k.agentHoursPerDay).toBeCloseTo((14_000 * 2.5) / 60, 3);
    expect(p50k.fteNeeded).toBeCloseTo(p50k.agentHoursPerDay / 8, 3);
    expect(p50k.costUnitsPerDay).toBeCloseTo(12_500, 3);

    const invalid = computeScaleProjection({
      messagesPerDay: Number.NaN,
      measuredRpsPerReplica: 0,
      autoRouteRate: -1,
      agentAssistRate: 2,
      humanEscalateRate: 0,
      expectedCostPerMessage: -5,
      minutesPerReview: 0,
    });
    expect(invalid.replicasNeeded).toBe(0);
    expect(invalid.wrongAutoRoutesPerDay).toBe(0);
    expect(invalid.provenance).toBe("projected");
  });
});
