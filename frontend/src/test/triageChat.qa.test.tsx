import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { LazyMotion, domMax } from "motion/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { buildCustomerSupportReply } from "../components/triage/triageChatReplies";
import { TriageWorkspace } from "../components/triage/TriageWorkspace";
import type { CompareResponse, PolicyResponse, QueueMap, RouteResponse } from "../lib/types";

const POLICY_FIXTURE: PolicyResponse = {
  model: "tuned",
  base_version: "template-v1.0.0",
  overlay_version: "base",
  policy_overridden: false,
  policy: {
    schema_version: "1.1.0",
    contract_version: "1.1.0",
    model_version: "template-v1.0.0",
    calibration: { method: "temperature", temperature: 1.0, fit_source: "oof", fit_split: "train_fit" },
    oos_guardrail: {
      enabled: true,
      method: "energy",
      energy_temperature: 1.0,
      energy_threshold: -6.0,
      threshold_quantile: 0.95,
      fit_split: "train_fit",
    },
    cost_matrix: {
      wrong_auto_route: { HIGH: 10, MEDIUM: 3, LOW: 1 },
      missed_oos_auto_route: 8,
      unnecessary_agent_assist: 0.5,
      unnecessary_human_escalate: 1,
    },
    tier_thresholds: {
      HIGH: { auto_min_p1: 0.9, auto_min_margin: 0.2, auto_max_entropy: 0.35, assist_min_p1: 0.55 },
      MEDIUM: { auto_min_p1: 0.8, auto_min_margin: 0.15, auto_max_entropy: 0.45, assist_min_p1: 0.45 },
      LOW: { auto_min_p1: 0.7, auto_min_margin: 0.1, auto_max_entropy: 0.55, assist_min_p1: 0.35 },
    },
    cross_queue_check: {
      enabled: true,
      max_margin_for_dual_intent_flag: 0.1,
      escalate_if_either_queue_high_risk: true,
    },
    reported_oof_metrics_per_tier: {
      HIGH: { precision: null, coverage: null, expected_cost: null },
      MEDIUM: { precision: null, coverage: null, expected_cost: null },
      LOW: { precision: null, coverage: null, expected_cost: null },
    },
    splits: {},
    cost_tier_source: "true_queue",
    threshold_tier_source: "predicted_top1_queue",
  },
};

const QUEUE_MAP: QueueMap = {
  queues: [
    { id: "transfers_delays", name: "Transfers & Delays", risk_tier: "MEDIUM" },
    { id: "fraud_card_security", name: "Fraud & Card Security", risk_tier: "HIGH" },
    { id: "atm_cash", name: "ATM & Cash", risk_tier: "MEDIUM" },
  ],
  intent_to_queue: {
    transfer_not_received_by_recipient: "transfers_delays",
    card_swallowed: "atm_cash",
    lost_or_stolen_card: "fraud_card_security",
  },
};

const AUTO_RESPONSE: RouteResponse = {
  request_id: "req_1111111111111111",
  model: "tuned",
  predicted_intent: "transfer_not_received_by_recipient",
  confidence: 0.94,
  review_recommendation: "AUTO_ROUTE",
  needs_review: false,
  action: "AUTO_ROUTE",
  queue: { id: "transfers_delays", name: "Transfers & Delays" },
  risk_tier: "MEDIUM",
  top3: [
    { intent: "transfer_not_received_by_recipient", probability: 0.94, queue_id: "transfers_delays", risk_tier: "MEDIUM" },
    { intent: "pending_transfer", probability: 0.04, queue_id: "transfers_delays", risk_tier: "MEDIUM" },
    { intent: "card_swallowed", probability: 0.01, queue_id: "atm_cash", risk_tier: "MEDIUM" },
  ],
  signals: {
    p1: 0.94,
    p2: 0.04,
    margin: 0.9,
    entropy_norm: 0.09,
    energy_score: -9.1,
    oos_flagged: false,
    cross_queue_conflict: false,
  },
  reason_codes: ["AUTO_ROUTE_GATES_PASSED"],
  explanation: "Passed all gates.",
  latency_ms: 12.2,
  runtime_used: "onnx_int8",
  model_version: "tuned-rung4",
  policy_version: "tuned-v1.1.0",
  policy_overridden: false,
  contract_version: "1.1.0",
};

const ASSIST_RESPONSE: RouteResponse = {
  ...AUTO_RESPONSE,
  request_id: "req_2222222222222222",
  predicted_intent: "card_swallowed",
  confidence: 0.58,
  review_recommendation: "AGENT_ASSIST",
  needs_review: true,
  action: "AGENT_ASSIST",
  queue: { id: "atm_cash", name: "ATM & Cash" },
  signals: {
    ...AUTO_RESPONSE.signals,
    p1: 0.58,
    p2: 0.34,
    margin: 0.24,
    entropy_norm: 0.42,
    cross_queue_conflict: false,
  },
  reason_codes: ["AGENT_ASSIST_P1_BELOW_AUTO_FLOOR"],
};

const ESCALATE_OOS_RESPONSE: RouteResponse = {
  ...AUTO_RESPONSE,
  request_id: "req_3333333333333333",
  predicted_intent: "lost_or_stolen_card",
  confidence: 0.21,
  review_recommendation: "HUMAN_ESCALATE",
  needs_review: true,
  action: "HUMAN_ESCALATE",
  queue: { id: "fraud_card_security", name: "Fraud & Card Security" },
  risk_tier: "HIGH",
  signals: {
    ...AUTO_RESPONSE.signals,
    p1: 0.21,
    p2: 0.16,
    margin: 0.05,
    entropy_norm: 0.88,
    energy_score: -2.1,
    oos_flagged: true,
  },
  reason_codes: ["HUMAN_ESCALATE_OOS_HIGH_ENERGY"],
};

const COMPARE_FIXTURE: CompareResponse = {
  baseline: {
    ...AUTO_RESPONSE,
    model: "baseline",
    confidence: 0.72,
    action: "AGENT_ASSIST",
    review_recommendation: "AGENT_ASSIST",
    needs_review: true,
    reason_codes: ["AGENT_ASSIST_P1_BELOW_AUTO_FLOOR"],
  },
  tuned: AUTO_RESPONSE,
  delta_flags: ["ACTION_CHANGED", "CONFIDENCE_SHIFT"],
};

const LABEL_MAP = {
  num_labels: 2,
  id2label: { "0": "transfer_not_received_by_recipient", "1": "card_swallowed" },
};

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

function renderWorkspace() {
  return render(
    <LazyMotion features={domMax} strict>
      <TriageWorkspace />
    </LazyMotion>,
  );
}

describe("Customer Support Chat + Triage Inspector split", () => {
  afterEach(() => {
    vi.restoreAllMocks();
    vi.unstubAllEnvs();
  });

  it("generates distinct, customer-safe replies without leaking ML jargon", () => {
    const auto = buildCustomerSupportReply(AUTO_RESPONSE, QUEUE_MAP);
    const assist = buildCustomerSupportReply(ASSIST_RESPONSE, QUEUE_MAP);
    const oos = buildCustomerSupportReply(ESCALATE_OOS_RESPONSE, QUEUE_MAP);
    const highRisk = buildCustomerSupportReply(
      {
        ...ESCALATE_OOS_RESPONSE,
        signals: { ...ESCALATE_OOS_RESPONSE.signals, oos_flagged: false },
      },
      QUEUE_MAP,
    );
    const fallback = buildCustomerSupportReply(null, QUEUE_MAP);

    expect(auto).toMatch(/Transfers & Delays/i);
    expect(assist).toMatch(/support specialist is reviewing/i);
    expect(oos).toMatch(/banking support requests/i);
    expect(highRisk).toMatch(/senior human specialist/i);
    expect(fallback).toMatch(/support specialist will review/i);

    for (const reply of [auto, assist, oos, highRisk, fallback]) {
      expect(reply).not.toMatch(/logit|energy|entropy|softmax|calibrated|temperature/i);
    }
    expect(new Set([auto, assist, oos, highRisk]).size).toBe(4);
  });

  it("sends a typed message, appends bot reply, and updates the right Inspector", async () => {
    vi.stubEnv("VITE_API_MODE", "live");
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = String(input);
      if (url.includes("/v1/policy")) return jsonResponse(POLICY_FIXTURE);
      if (url.includes("queue_map.json")) return jsonResponse(QUEUE_MAP);
      if (url.includes("label_map.json")) return jsonResponse(LABEL_MAP);
      if (url.includes("/v1/route")) return jsonResponse(AUTO_RESPONSE);
      return jsonResponse({});
    });

    renderWorkspace();
    const input = screen.getByLabelText("Customer message");
    fireEvent.change(input, { target: { value: "My transfer has not arrived yet" } });
    fireEvent.click(screen.getByRole("button", { name: "Send" }));

    await waitFor(() => {
      expect(screen.getByText("My transfer has not arrived yet")).toBeTruthy();
      expect(screen.getByText(/routed your request directly to our Transfers & Delays team/i)).toBeTruthy();
      expect(screen.getByRole("heading", { level: 2, name: "Transfer Not Received by Recipient" })).toBeTruthy();
    });
  });

  it("supports multi-turn inspection, on-demand Compare Baseline, and error Retry", async () => {
    vi.stubEnv("VITE_API_MODE", "live");
    let routeCalls = 0;
    let shouldFail = false;

    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = String(input);
      if (url.includes("/v1/policy")) return jsonResponse(POLICY_FIXTURE);
      if (url.includes("queue_map.json")) return jsonResponse(QUEUE_MAP);
      if (url.includes("label_map.json")) return jsonResponse(LABEL_MAP);
      if (url.includes("/v1/compare")) {
        if (shouldFail) {
          shouldFail = false;
          return jsonResponse({ error: { code: "OVERLOADED", message: "Server busy" } }, 503);
        }
        return jsonResponse(COMPARE_FIXTURE);
      }
      if (url.includes("/v1/route")) {
        routeCalls += 1;
        if (shouldFail) {
          shouldFail = false;
          return jsonResponse({ error: { code: "OVERLOADED", message: "Server busy" } }, 503);
        }
        return jsonResponse(routeCalls === 1 ? AUTO_RESPONSE : ASSIST_RESPONSE);
      }
      return jsonResponse({});
    });

    renderWorkspace();

    // Turn 1 via Guided Scenario click.
    fireEvent.click(screen.getByRole("radio", { name: /clear transfer delay/i }));
    await waitFor(() => {
      expect(screen.getByRole("heading", { level: 2, name: "Transfer Not Received by Recipient" })).toBeTruthy();
    });

    // Turn 2 via Scenarios drawer -> auto-inspects Turn 2.
    fireEvent.click(screen.getByRole("button", { name: "Scenarios" }));
    fireEvent.click(screen.getByRole("radio", { name: /typo \+ slang/i }));
    await waitFor(() => {
      expect(screen.getByRole("heading", { level: 2, name: "Card Swallowed" })).toBeTruthy();
    });

    // Click Turn 1 bubble -> right Inspector switches back to Turn 1 verdict.
    fireEvent.click(screen.getByRole("button", { name: /Turn #1/i }));
    await waitFor(() => {
      expect(screen.getByRole("heading", { level: 2, name: "Transfer Not Received by Recipient" })).toBeTruthy();
    });

    // Toggle Compare Baseline -> on-demand compare fetch shows both verdicts without losing thread.
    fireEvent.click(screen.getByRole("radio", { name: /baseline \(rung 0, temp-calibrated\)/i }));
    await waitFor(() => {
      expect(screen.getByText("Baseline (Rung 0, temp-calibrated)")).toBeTruthy();
      expect(screen.getByText("temperature-calibrated (Rung 0)")).toBeTruthy();
    });
    expect(screen.getByRole("button", { name: /Turn #2/i })).toBeTruthy();

    // Turn 3 fails -> inline role="alert" with working Retry recovers cleanly.
    shouldFail = true;
    const composer = screen.getByLabelText("Customer message");
    fireEvent.change(composer, { target: { value: "ATM ate my debit card" } });
    fireEvent.keyDown(composer, { key: "Enter", metaKey: true });

    await waitFor(() => {
      expect(screen.getAllByRole("alert").some((el) => /Server busy/i.test(el.textContent ?? ""))).toBe(true);
    });
    fireEvent.click(screen.getAllByRole("button", { name: "Retry" })[0]);
    await waitFor(() => {
      expect(screen.getByRole("heading", { level: 2, name: "Transfer Not Received by Recipient" })).toBeTruthy();
    });
  });
});
