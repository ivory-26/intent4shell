import { act, renderHook, waitFor } from "@testing-library/react";
import type { ReactNode } from "react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { TriageSessionProvider, useTriageSession } from "../lib/triageSessionContext";
import type { CompareResponse, RouteResponse } from "../lib/types";

const BASE_ROUTE: RouteResponse = {
  request_id: "req_aaaa1111bbbb2222",
  model: "tuned",
  predicted_intent: "card_swallowed",
  confidence: 0.91,
  review_recommendation: "AUTO_ROUTE",
  needs_review: false,
  action: "AUTO_ROUTE",
  queue: { id: "atm_cash", name: "ATM & Cash" },
  risk_tier: "MEDIUM",
  top3: [
    { intent: "card_swallowed", probability: 0.91, queue_id: "atm_cash", risk_tier: "MEDIUM" },
    { intent: "card_not_working", probability: 0.05, queue_id: "atm_cash", risk_tier: "MEDIUM" },
    { intent: "pin_blocked", probability: 0.02, queue_id: "atm_cash", risk_tier: "MEDIUM" },
  ],
  signals: {
    p1: 0.91, p2: 0.05, margin: 0.86, entropy_norm: 0.12, energy_score: -8.9,
    oos_flagged: false, cross_queue_conflict: false,
  },
  reason_codes: ["AUTO_ROUTE_GATES_PASSED"],
  explanation: "Passed gates.",
  latency_ms: 10.1,
  runtime_used: "onnx_int8",
  model_version: "tuned-rung4",
  policy_version: "tuned-v1.1.0",
  policy_overridden: false,
  contract_version: "1.1.0",
};

const COMPARE_RESP: CompareResponse = {
  baseline: { ...BASE_ROUTE, model: "baseline", confidence: 0.74 },
  tuned: BASE_ROUTE,
  delta_flags: ["CONFIDENCE_SHIFT"],
};

function wrapper({ children }: { children: ReactNode }) {
  return <TriageSessionProvider activeTab="triage">{children}</TriageSessionProvider>;
}

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } });
}

describe("triageSessionContext lifecycle guards", () => {
  afterEach(() => {
    vi.restoreAllMocks();
    vi.unstubAllEnvs();
  });

  it("resets turn numbering back to Turn #1 after resetChat", async () => {
    vi.stubEnv("VITE_API_MODE", "live");
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      if (String(input).includes("/v1/route")) return jsonResponse(BASE_ROUTE);
      return jsonResponse({});
    });

    const { result } = renderHook(() => useTriageSession(), { wrapper });
    act(() => result.current.sendCustomerMessage("First message"));
    await waitFor(() => expect(result.current.turns[0]?.status).toBe("ready"));
    expect(result.current.turns[0]?.turnNumber).toBe(1);

    act(() => result.current.sendCustomerMessage("Second message"));
    await waitFor(() => expect(result.current.turns[1]?.turnNumber).toBe(2));

    act(() => result.current.resetChat());
    expect(result.current.turns).toHaveLength(0);

    act(() => result.current.sendCustomerMessage("Fresh conversation"));
    await waitFor(() => expect(result.current.turns[0]?.turnNumber).toBe(1));
  });

  it("cancels superseded sending turns inside retryTurn so isSending cannot stick", async () => {
    vi.stubEnv("VITE_API_MODE", "live");
    let calls = 0;
    let resolvePending!: (res: Response) => void;

    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      if (!String(input).includes("/v1/route")) return jsonResponse({});
      calls += 1;
      if (calls === 1) return jsonResponse({ error: { code: "OVERLOADED", message: "Busy" } }, 503);
      if (calls === 2) return new Promise<Response>((resolve) => { resolvePending = resolve; });
      return jsonResponse(BASE_ROUTE);
    });

    const { result } = renderHook(() => useTriageSession(), { wrapper });
    act(() => result.current.sendCustomerMessage("Turn one fails"));
    await waitFor(() => expect(result.current.turns[0]?.status).toBe("error"));
    const turn1Id = result.current.turns[0].id;

    // Start Turn 2 (hangs in sending), then retry Turn 1 -> Turn 2 must exit "sending".
    act(() => result.current.sendCustomerMessage("Turn two hangs"));
    await waitFor(() => expect(result.current.turns[1]?.status).toBe("sending"));

    act(() => result.current.retryTurn(turn1Id));
    await waitFor(() => {
      expect(result.current.turns[0]?.status).toBe("ready");
      expect(result.current.turns[1]?.status).toBe("error");
      expect(result.current.isSending).toBe(false);
    });
    resolvePending?.(jsonResponse(BASE_ROUTE));
  });

  it("fetches baseline comparison automatically once a sending turn settles in compare mode", async () => {
    vi.stubEnv("VITE_API_MODE", "live");
    let resolveRoute!: (res: Response) => void;
    let compareCalls = 0;

    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = String(input);
      if (url.includes("/v1/route")) {
        return new Promise<Response>((resolve) => { resolveRoute = resolve; });
      }
      if (url.includes("/v1/compare")) {
        compareCalls += 1;
        return jsonResponse(COMPARE_RESP);
      }
      return jsonResponse({});
    });

    const { result } = renderHook(() => useTriageSession(), { wrapper });
    act(() => result.current.sendCustomerMessage("Card swallowed"));
    await waitFor(() => expect(result.current.turns[0]?.status).toBe("sending"));

    // Toggle to compare while the initial /v1/route request is still in flight.
    act(() => result.current.changeMode("compare"));
    expect(compareCalls).toBe(0);

    // Once /v1/route completes, the effect must automatically trigger one /v1/compare fetch.
    await act(async () => {
      resolveRoute(jsonResponse(BASE_ROUTE));
    });
    await waitFor(() => {
      expect(result.current.turns[0]?.compareResult).toBeTruthy();
      expect(compareCalls).toBe(1);
    });
  });
});
