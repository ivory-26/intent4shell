import { describe, expect, it } from "vitest";
import { computeScaleProjection } from "../lib/scaleMath";

describe("scaleMath projections", () => {
  it("projects 1k, 50k, and 500k msgs/day monotonically with projected provenance", () => {
    const base = {
      measuredRpsPerReplica: 40,
      autoRouteRate: 0.72,
      agentAssistRate: 0.18,
      humanEscalateRate: 0.1,
      expectedCostPerMessage: 0.25,
      wrongAutoRouteRate: 0.02,
      minutesPerReview: 2.5,
      peakMultiplier: 3,
      headroomFactor: 1.5,
    };

    const p1k = computeScaleProjection({ ...base, messagesPerDay: 1_000 });
    const p50k = computeScaleProjection({ ...base, messagesPerDay: 50_000 });
    const p500k = computeScaleProjection({ ...base, messagesPerDay: 500_000 });

    expect(p1k.provenance).toBe("projected");
    expect(p50k.provenance).toBe("projected");
    expect(p500k.provenance).toBe("projected");

    expect(p500k.avgRps).toBeGreaterThan(p50k.avgRps);
    expect(p50k.avgRps).toBeGreaterThan(p1k.avgRps);
    expect(p500k.replicasNeeded).toBeGreaterThanOrEqual(p50k.replicasNeeded);
    expect(p50k.reviewsPerDay).toBeCloseTo(14_000, 3);
    expect(p50k.agentHoursPerDay).toBeCloseTo((14_000 * 2.5) / 60, 3);
    expect(p50k.fteNeeded).toBeCloseTo(p50k.agentHoursPerDay / 8, 3);
    expect(p50k.costUnitsPerDay).toBeCloseTo(12_500, 3);
  });

  it("guards zero, negative, and NaN inputs safely", () => {
    const res = computeScaleProjection({
      messagesPerDay: Number.NaN,
      measuredRpsPerReplica: 0,
      autoRouteRate: -1,
      agentAssistRate: 2,
      humanEscalateRate: 0,
      expectedCostPerMessage: -5,
      minutesPerReview: 0,
    });
    expect(res.avgRps).toBe(0);
    expect(res.peakRps).toBe(0);
    expect(res.replicasNeeded).toBe(0);
    expect(res.agentAssistPerDay).toBe(0);
    expect(res.costUnitsPerDay).toBe(0);
    expect(res.provenance).toBe("projected");
  });
});
