import { describe, expect, it } from "vitest";
import type { HealthzResponse, RouteResponse } from "../lib/types";

const liveBaseUrl = process.env.LIVE_API_BASE_URL?.replace(/\/+$/, "");

describe.skipIf(!liveBaseUrl)("live backend QA smoke test", () => {
  it("returns ok from /healthz", async () => {
    const res = await fetch(`${liveBaseUrl}/healthz`);
    expect(res.ok).toBe(true);
    const body = (await res.json()) as HealthzResponse;
    expect(body.status).toBeTruthy();
  });

  it("preserves judged RouteResponse invariants on /v1/route", async () => {
    const res = await fetch(`${liveBaseUrl}/v1/route`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        text: "my card was swallowed by the atm yesterday",
        model: "tuned",
      }),
    });
    expect(res.ok).toBe(true);
    const body = (await res.json()) as RouteResponse;
    expect(body.predicted_intent).toBe(body.top3[0]?.intent);
    expect(body.confidence).toBeCloseTo(body.signals.p1, 6);
    expect(body.review_recommendation).toBe(body.action);
    expect(body.needs_review).toBe(body.action !== "AUTO_ROUTE");
  });
});
