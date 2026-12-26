import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { LazyMotion, domMax } from "motion/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { App } from "../App";
import { buildCustomerSupportReply } from "../components/triage/triageChatReplies";
import type { CompareResponse, PolicyResponse, QueueMap, RouteResponse } from "../lib/types";

const POLICY_FIXTURE: PolicyResponse = {
  model: "tuned",
  base_version: "template-v1.0.0",
  overlay_version: "base",
  policy_overridden: false,
  policy: {
    schema_version: "1.2.0",
    contract_version: "1.2.0",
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
    pending_transfer: "transfers_delays",
    transfer_timing: "transfers_delays",
    card_swallowed: "atm_cash",
    card_not_working: "atm_cash",
    declined_card_payment: "atm_cash",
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
    p1: 0.94, p2: 0.04, margin: 0.9, entropy_norm: 0.09, energy_score: -9.1,
    oos_flagged: false, cross_queue_conflict: false,
  },
  reason_codes: ["AUTO_ROUTE_GATES_PASSED"],
  explanation: "Passed all gates.",
  latency_ms: 12.2,
  runtime_used: "onnx_int8",
  model_version: "tuned-rung4",
  policy_version: "tuned-v1.2.0",
  policy_overridden: false,
  contract_version: "1.2.0",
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
  signals: { ...AUTO_RESPONSE.signals, p1: 0.58, p2: 0.34, margin: 0.24, entropy_norm: 0.42 },
  reason_codes: ["AGENT_ASSIST_P1_BELOW_AUTO_FLOOR"],
};

const OOS_RESPONSE: RouteResponse = {
  ...AUTO_RESPONSE,
  request_id: "req_3333333333333333",
  predicted_intent: "lost_or_stolen_card",
  confidence: 0.21,
  review_recommendation: "HUMAN_ESCALATE",
  needs_review: true,
  action: "HUMAN_ESCALATE",
  queue: { id: "fraud_card_security", name: "Fraud & Card Security" },
  risk_tier: "HIGH",
  signals: { ...AUTO_RESPONSE.signals, p1: 0.21, p2: 0.16, margin: 0.05, entropy_norm: 0.88, energy_score: -2.1, oos_flagged: true },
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

const LABEL_MAP = { num_labels: 2, id2label: { "0": "transfer_not_received_by_recipient", "1": "card_swallowed" } };

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } });
}

function renderApp(hash = "#chat") {
  window.location.hash = hash;
  return render(
    <LazyMotion features={domMax} strict>
      <App />
    </LazyMotion>,
  );
}

function sendChatMessage(text: string) {
  const composer = screen.getByLabelText("Your message");
  fireEvent.change(composer, { target: { value: text } });
  fireEvent.click(screen.getByRole("button", { name: "Send" }));
}

describe("Separate Chat (#chat) and Triage (#triage) tabs", () => {
  afterEach(() => {
    vi.restoreAllMocks();
    vi.unstubAllEnvs();
    window.location.hash = "";
  });

  it("keeps customer replies strictly free of ML, routing, and preview jargon", () => {
    const replies = [
      buildCustomerSupportReply(AUTO_RESPONSE, QUEUE_MAP),
      buildCustomerSupportReply(ASSIST_RESPONSE, QUEUE_MAP),
      buildCustomerSupportReply(OOS_RESPONSE, QUEUE_MAP),
      buildCustomerSupportReply(null, QUEUE_MAP),
    ];
    for (const reply of replies) {
      expect(reply).not.toMatch(/logit|energy|entropy|softmax|calibrated|temperature|triage|gate|preview|demo/i);
    }
    expect(new Set(replies).size).toBe(4);
  });

  it("shows privacy notice and mock ribbon on Chat, keeps sample prompts solely on Triage", async () => {
    vi.stubEnv("VITE_API_MODE", "mock");
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = String(input);
      if (url.includes("/healthz")) return jsonResponse({ status: "ok", commit_sha: "abc123", contract_version: "1.2.0" });
      if (url.includes("routing_policy.json")) return jsonResponse(POLICY_FIXTURE.policy);
      if (url.includes("queue_map.json")) return jsonResponse(QUEUE_MAP);
      if (url.includes("label_map.json")) return jsonResponse(LABEL_MAP);
      if (url.includes("route_response.sample.json")) return jsonResponse(AUTO_RESPONSE);
      return jsonResponse({});
    });

    renderApp("#chat");
    await waitFor(() => expect(screen.getByRole("heading", { level: 1, name: "Banking Support" })).toBeTruthy());

    // Privacy notice and dev mock ribbon remain visible in mock builds per CONTRACTS.md & SECURITY_PRIVACY.md.
    expect(screen.getByText("Demo only — do not paste real personal data.")).toBeTruthy();
    expect(screen.getByText("Mock mode (illustrative data) — live API calls are disabled.")).toBeTruthy();

    // Sample prompt cards and ML/inspector UI remain absent from #chat.
    for (const forbidden of [
      "IntentFit Triage Inspector",
      "3-Gate Precedence Trace",
      "Decision Signals",
      "Compare Baseline",
      "CUSTOMER VIEW",
      "Common questions",
      "Quick help",
      "Guided Scenarios",
      "Auto-Route",
      "Tier Floor",
      "OOD Guardrail",
    ]) {
      expect(screen.queryByText(forbidden)).toBeNull();
    }

    sendChatMessage("My transfer is delayed");

    await waitFor(() => {
      expect(screen.getByText(/routed your request directly to our Transfers & Delays team/i)).toBeTruthy();
      expect(screen.getByTestId("triage-unread-badge").textContent).toBe("(1)");
    });

    // Switching to Triage clears badge and exposes all 5 Guided Scenarios cleanly.
    fireEvent.click(screen.getByRole("tab", { name: /triage/i }));
    expect(window.location.hash).toBe("#triage");
    expect(screen.queryByTestId("triage-unread-badge")).toBeNull();
    expect(screen.getByRole("heading", { level: 1, name: "IntentFit Triage Inspector" })).toBeTruthy();
    expect(screen.getByText("Guided Scenarios")).toBeTruthy();
    for (const label of [
      /clear transfer delay/i,
      /typo \+ slang/i,
      /cross-queue dual intent/i,
      /high-risk, unsure/i,
      /out of scope/i,
    ]) {
      expect(screen.getByRole("radio", { name: label })).toBeTruthy();
    }
    expect(screen.queryByLabelText("Your message")).toBeNull();
    expect(screen.getByRole("heading", { level: 2, name: "Transfer Not Received by Recipient" })).toBeTruthy();
    expect(screen.getByText("Decision Signals")).toBeTruthy();
  });

  it("handles multi-turn sync, on-demand Compare Baseline, empty Triage CTA, and Chat error retry", async () => {
    vi.stubEnv("VITE_API_MODE", "live");
    let routeCalls = 0;
    let shouldFail = false;

    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = String(input);
      if (url.includes("/healthz")) return jsonResponse({ status: "ok", commit_sha: "abc123", contract_version: "1.2.0" });
      if (url.includes("/v1/policy")) return jsonResponse(POLICY_FIXTURE);
      if (url.includes("queue_map.json")) return jsonResponse(QUEUE_MAP);
      if (url.includes("label_map.json")) return jsonResponse(LABEL_MAP);
      if (url.includes("/v1/compare")) return jsonResponse(COMPARE_FIXTURE);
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

    // Empty Triage shows Live Pipeline Preview and Go to Chat CTA.
    renderApp("#triage");
    await waitFor(() => expect(screen.getByText("Live Pipeline Preview")).toBeTruthy());
    fireEvent.click(screen.getByRole("button", { name: "Go to Chat" }));
    expect(window.location.hash).toBe("#chat");

    // Send 2 typed messages on Chat directly via composer.
    sendChatMessage("My transfer to my sister still has not arrived");
    await waitFor(() => expect(screen.getByTestId("triage-unread-badge").textContent).toBe("(1)"));

    sendChatMessage("The ATM swallowed my debit card");
    await waitFor(() => expect(screen.getByTestId("triage-unread-badge").textContent).toBe("(2)"));

    // Simulate a failed Turn 3 and retry cleanly.
    shouldFail = true;
    const composer = screen.getByLabelText("Your message");
    fireEvent.change(composer, { target: { value: "Third test message" } });
    fireEvent.keyDown(composer, { key: "Enter", metaKey: true });
    await waitFor(() => expect(screen.getByText("Server busy")).toBeTruthy());
    fireEvent.click(screen.getByRole("button", { name: "Retry" }));
    await waitFor(() => expect(screen.getByTestId("triage-unread-badge").textContent).toBe("(3)"));

    // Switch to Triage -> Turn #3 auto-selected; click Turn #1 -> switches inspector; toggle Compare.
    fireEvent.click(screen.getByRole("tab", { name: /triage/i }));
    await waitFor(() => expect(screen.getByRole("heading", { level: 2, name: "Card Swallowed" })).toBeTruthy());
    fireEvent.click(screen.getByRole("button", { name: /Turn #1/i }));
    await waitFor(() =>
      expect(screen.getByRole("heading", { level: 2, name: "Transfer Not Received by Recipient" })).toBeTruthy(),
    );
    fireEvent.click(screen.getByRole("radio", { name: /vanilla fine-tune/i }));
    await waitFor(() => {
      expect(screen.getByText("Vanilla fine-tune (Rung 0, raw softmax)")).toBeTruthy();
      expect(screen.getByText("raw softmax (uncalibrated)")).toBeTruthy();
    });
  });
});
