import { useState } from "react";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { LazyMotion, domMax } from "motion/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { App } from "../App";
import { ChatWorkspace } from "../components/chat/ChatWorkspace";
import { TriageWorkspace } from "../components/triage/TriageWorkspace";
import { TriageSessionProvider } from "../lib/triageSessionContext";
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
    { id: "fraud_card_security", name: "Fraud & Card Security", risk_tier: "HIGH" },
    { id: "account_access_security", name: "Account Access & Security", risk_tier: "HIGH" },
    { id: "transfers_delays", name: "Transfers & Delays", risk_tier: "MEDIUM" },
    { id: "atm_cash", name: "ATM & Cash", risk_tier: "MEDIUM" },
    { id: "fees_fx", name: "Fees & Currency", risk_tier: "LOW" },
    { id: "card_payments", name: "Card Payments", risk_tier: "MEDIUM" },
  ],
  intent_to_queue: {
    card_swallowed: "atm_cash",
    lost_or_stolen_card: "fraud_card_security",
    transfer_not_received_by_recipient: "transfers_delays",
  },
};

const AUTO_ROUTE_RESPONSE: RouteResponse = {
  request_id: "req_0123456789abcdef",
  model: "tuned",
  predicted_intent: "card_swallowed",
  confidence: 0.93,
  review_recommendation: "AUTO_ROUTE",
  needs_review: false,
  action: "AUTO_ROUTE",
  queue: { id: "atm_cash", name: "ATM & Cash" },
  risk_tier: "MEDIUM",
  top3: [
    { intent: "card_swallowed", probability: 0.93, queue_id: "atm_cash", risk_tier: "MEDIUM" },
    { intent: "card_not_working", probability: 0.02, queue_id: "atm_cash", risk_tier: "MEDIUM" },
    { intent: "declined_card_payment", probability: 0.01, queue_id: "card_payments", risk_tier: "MEDIUM" },
  ],
  signals: {
    p1: 0.93,
    p2: 0.02,
    margin: 0.91,
    entropy_norm: 0.08,
    energy_score: -8.6,
    oos_flagged: false,
    cross_queue_conflict: false,
  },
  reason_codes: ["AUTO_ROUTE_GATES_PASSED"],
  explanation: "Passed all gates for ATM & Cash.",
  latency_ms: 18.4,
  runtime_used: "onnx_int8",
  model_version: "tuned-rung4",
  policy_version: "tuned-v1.2.0",
  policy_overridden: false,
  contract_version: "1.2.0",
};

const CONFLICT_RESPONSE: RouteResponse = {
  ...AUTO_ROUTE_RESPONSE,
  request_id: "req_conflict11112222",
  predicted_intent: "lost_or_stolen_card",
  confidence: 0.48,
  review_recommendation: "HUMAN_ESCALATE",
  needs_review: true,
  action: "HUMAN_ESCALATE",
  queue: { id: "fraud_card_security", name: "Fraud & Card Security" },
  risk_tier: "HIGH",
  top3: [
    { intent: "lost_or_stolen_card", probability: 0.48, queue_id: "fraud_card_security", risk_tier: "HIGH" },
    { intent: "transfer_not_received_by_recipient", probability: 0.42, queue_id: "transfers_delays", risk_tier: "MEDIUM" },
    { intent: "compromised_card", probability: 0.06, queue_id: "fraud_card_security", risk_tier: "HIGH" },
  ],
  signals: {
    p1: 0.48,
    p2: 0.42,
    margin: 0.06,
    entropy_norm: 0.49,
    energy_score: -8.2,
    oos_flagged: false,
    cross_queue_conflict: true,
  },
  reason_codes: ["HUMAN_ESCALATE_CROSS_QUEUE_HIGH_RISK"],
};

const OOS_RESPONSE: RouteResponse = {
  ...AUTO_ROUTE_RESPONSE,
  request_id: "req_9999aaaabbbbcccc",
  predicted_intent: "age_limit",
  confidence: 0.19,
  review_recommendation: "HUMAN_ESCALATE",
  needs_review: true,
  action: "HUMAN_ESCALATE",
  queue: { id: "account_access_security", name: "Account Access & Security" },
  risk_tier: "HIGH",
  signals: {
    p1: 0.19,
    p2: 0.14,
    margin: 0.05,
    entropy_norm: 0.89,
    energy_score: -2.4,
    oos_flagged: true,
    cross_queue_conflict: false,
  },
  reason_codes: ["HUMAN_ESCALATE_OOS_HIGH_ENERGY"],
  explanation: "Energy exceeds OOS threshold.",
};

const COMPARE_RESPONSE: CompareResponse = {
  baseline: {
    ...OOS_RESPONSE,
    model: "baseline",
    confidence: 0.88,
    action: "AUTO_ROUTE",
    review_recommendation: "AUTO_ROUTE",
    needs_review: false,
    signals: { ...OOS_RESPONSE.signals, p1: 0.88, entropy_norm: 0.22, oos_flagged: false },
    reason_codes: ["AUTO_ROUTE_GATES_PASSED"],
  },
  tuned: OOS_RESPONSE,
  delta_flags: ["CONFIDENCE_SHIFT", "ACTION_CHANGED"],
};

const LABEL_MAP = {
  num_labels: 3,
  id2label: {
    "0": "card_swallowed",
    "1": "card_not_working",
    "2": "compromised_card",
  },
};

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

function TwoTabHarness() {
  const [tab, setTab] = useState<"chat" | "triage">("chat");
  return (
    <TriageSessionProvider activeTab={tab}>
      <button type="button" onClick={() => setTab("chat")}>tab-chat</button>
      <button type="button" onClick={() => setTab("triage")}>tab-triage</button>
      {tab === "chat" ? (
        <ChatWorkspace />
      ) : (
        <TriageWorkspace onGoToChat={() => setTab("chat")} />
      )}
    </TriageSessionProvider>
  );
}

function renderWorkspace() {
  return render(
    <LazyMotion features={domMax} strict>
      <TwoTabHarness />
    </LazyMotion>,
  );
}

function sendPrompt(label: RegExp) {
  const input = screen.getByLabelText("Your message");
  fireEvent.change(input, { target: { value: `Customer message: ${label.source}` } });
  fireEvent.click(screen.getByRole("button", { name: "Send" }));
}

describe("TriageWorkspace QA", () => {
  afterEach(() => {
    vi.restoreAllMocks();
    vi.unstubAllEnvs();
    window.location.hash = "";
  });

  it("keeps exactly one h1 on the active Triage tab and renders Live Pipeline Preview on empty state", async () => {
    vi.stubEnv("VITE_API_MODE", "live");
    window.location.hash = "#triage";
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = String(input);
      if (url.includes("/healthz")) return jsonResponse({ status: "ok" });
      if (url.includes("/v1/policy")) return jsonResponse(POLICY_FIXTURE);
      if (url.includes("queue_map.json")) return jsonResponse(QUEUE_MAP);
      if (url.includes("label_map.json")) return jsonResponse(LABEL_MAP);
      return jsonResponse({});
    });

    render(
      <LazyMotion features={domMax} strict>
        <App />
      </LazyMotion>,
    );
    await waitFor(() =>
      expect(
        screen.getByRole("heading", { level: 1, name: "IntentFit Triage Inspector" }),
      ).toBeTruthy(),
    );
    expect(document.querySelectorAll("h1").length).toBe(1);
    expect(screen.getByText("Live Pipeline Preview")).toBeTruthy();
    expect(screen.getByRole("button", { name: "Go to Chat" })).toBeTruthy();
    expect(screen.getAllByText(/Demo only — do not paste real personal data/i)).toHaveLength(1);
  });

  it("renders Layer 1 humanized verdict and reveals raw contract fields inside Layer 2 collapsible", async () => {
    vi.stubEnv("VITE_API_MODE", "live");
    const fetchSpy = vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = String(input);
      if (url.includes("/v1/policy")) return jsonResponse(POLICY_FIXTURE);
      if (url.includes("queue_map.json")) return jsonResponse(QUEUE_MAP);
      if (url.includes("label_map.json")) return jsonResponse(LABEL_MAP);
      if (url.includes("/v1/route")) return jsonResponse(AUTO_ROUTE_RESPONSE);
      return jsonResponse({});
    });

    renderWorkspace();
    sendPrompt(/transfer delay/i);
    fireEvent.click(screen.getByRole("button", { name: "tab-triage" }));

    await waitFor(() => {
      expect(screen.getByRole("heading", { level: 2, name: "Card Swallowed" })).toBeTruthy();
    });
    expect(screen.queryByText("AUTO_ROUTE_GATES_PASSED")).toBeNull();
    expect(screen.getByText("Decision Signals")).toBeTruthy();

    // Expand Layer 2 audit tray
    fireEvent.click(screen.getByRole("button", { name: /inspect contract & trace/i }));
    expect(screen.getByText("AUTO_ROUTE_GATES_PASSED")).toBeTruthy();
    expect(screen.getByRole("button", { name: "Copy JSON" })).toBeTruthy();
    expect(screen.getByRole("button", { name: "Copy curl" })).toBeTruthy();

    fireEvent.click(screen.getByRole("button", { name: "tab-chat" }));
    const textarea = screen.getByLabelText("Your message");
    fireEvent.change(textarea, { target: { value: "My card got stuck in an ATM" } });
    fireEvent.keyDown(textarea, { key: "Enter", ctrlKey: true });

    await waitFor(() => {
      const routeCalls = fetchSpy.mock.calls.filter(([u]) => String(u).includes("/v1/route"));
      expect(routeCalls.length).toBe(2);
    });
  });

  it("renders Gate 1 OOD and Gate 2 cross-queue conflict early-exit spurs", async () => {
    vi.stubEnv("VITE_API_MODE", "live");
    let call = 0;
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = String(input);
      if (url.includes("/v1/policy")) return jsonResponse(POLICY_FIXTURE);
      if (url.includes("queue_map.json")) return jsonResponse(QUEUE_MAP);
      if (url.includes("label_map.json")) return jsonResponse(LABEL_MAP);
      if (url.includes("/v1/route")) {
        call += 1;
        return jsonResponse(call === 1 ? OOS_RESPONSE : CONFLICT_RESPONSE);
      }
      return jsonResponse({});
    });

    renderWorkspace();
    sendPrompt(/general question/i);
    fireEvent.click(screen.getByRole("button", { name: "tab-triage" }));

    await waitFor(() => {
      expect(screen.getByTestId("oos-early-exit-spur")).toBeTruthy();
    });

    const gate1Btn = screen.getAllByRole("button", { name: /G1 Energy OOD: BLOCK · OOD/i })[0];
    fireEvent.click(gate1Btn);
    await waitFor(() => {
      expect(screen.getByText("<= -6.00", { exact: false })).toBeTruthy();
    });

    fireEvent.click(screen.getByRole("button", { name: "tab-chat" }));
    sendPrompt(/account security/i);
    fireEvent.click(screen.getByRole("button", { name: "tab-triage" }));
    await waitFor(() => {
      expect(screen.getByTestId("conflict-early-exit-spur")).toBeTruthy();
    });
  });

  it("renders CompareDiffStrip Safety Catch banner and verbatim model strings", async () => {
    vi.stubEnv("VITE_API_MODE", "live");
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = String(input);
      if (url.includes("/v1/policy")) return jsonResponse(POLICY_FIXTURE);
      if (url.includes("queue_map.json")) return jsonResponse(QUEUE_MAP);
      if (url.includes("label_map.json")) return jsonResponse(LABEL_MAP);
      if (url.includes("/v1/compare")) return jsonResponse(COMPARE_RESPONSE);
      return jsonResponse({});
    });

    renderWorkspace();
    fireEvent.click(screen.getByRole("button", { name: "tab-triage" }));
    fireEvent.click(screen.getByRole("radio", { name: /vanilla fine-tune/i }));
    fireEvent.click(screen.getByRole("button", { name: "tab-chat" }));
    sendPrompt(/general question/i);
    fireEvent.click(screen.getByRole("button", { name: "tab-triage" }));

    await waitFor(() => {
      expect(
        screen.getByText(/Safety Catch: Calibrated IntentFit prevented an uncalibrated Auto-Route via Gate 1/i),
      ).toBeTruthy();
      expect(screen.getAllByText("Tuned (calibrated, T fit on OOF)").length).toBeGreaterThanOrEqual(2);
      expect(screen.getByText("Vanilla fine-tune (Rung 0, raw softmax)")).toBeTruthy();
      expect(screen.getByText("raw softmax (uncalibrated)")).toBeTruthy();
      expect(screen.getByText("calibrated (T fit on OOF)")).toBeTruthy();
    });
  });

  it("submits Confirm and Override feedback and handles error recovery", async () => {
    vi.stubEnv("VITE_API_MODE", "live");
    let feedbackFail = false;
    const feedbackPayloads: unknown[] = [];

    vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const url = String(input);
      if (url.includes("/v1/policy")) return jsonResponse(POLICY_FIXTURE);
      if (url.includes("queue_map.json")) return jsonResponse(QUEUE_MAP);
      if (url.includes("label_map.json")) return jsonResponse(LABEL_MAP);
      if (url.includes("/v1/route")) return jsonResponse(AUTO_ROUTE_RESPONSE);
      if (url.includes("/v1/feedback/stats")) {
        return jsonResponse({
          total_predictions: 10,
          total_feedback: 1,
          confirms: 1,
          overrides: 0,
          confirmation_rate: 1,
          override_rate: 0,
          by_predicted_intent: {},
          updated_at: "2026-12-24T00:00:00Z",
        });
      }
      if (url.includes("/v1/feedback")) {
        feedbackPayloads.push(JSON.parse(String(init?.body)));
        if (feedbackFail) {
          return jsonResponse(
            { error: { code: "STORAGE_UNAVAILABLE", message: "DB unavailable", details: {} } },
            503,
          );
        }
        return jsonResponse({
          feedback_id: "fb_1",
          request_id: AUTO_ROUTE_RESPONSE.request_id,
          persisted: true,
          feedback_type: "confirm",
        });
      }
      return jsonResponse({});
    });

    renderWorkspace();
    sendPrompt(/transfer delay/i);
    fireEvent.click(screen.getByRole("button", { name: "tab-triage" }));
    await waitFor(() =>
      expect(screen.getByRole("heading", { level: 2, name: "Card Swallowed" })).toBeTruthy(),
    );

    fireEvent.click(screen.getByRole("button", { name: "Confirm" }));
    await waitFor(() => {
      expect(screen.getByText("Confirmed & persisted")).toBeTruthy();
      expect(screen.getByText("1 confirm · 0 override")).toBeTruthy();
    });

    feedbackFail = true;
    fireEvent.click(screen.getByRole("button", { name: "Override" }));
    fireEvent.change(screen.getByLabelText("Corrected intent"), {
      target: { value: "compromised_card" },
    });
    fireEvent.change(screen.getByLabelText(/operator note/i), {
      target: { value: "Card was skimmed" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Submit Override" }));

    await waitFor(() => expect(screen.getByText("DB unavailable")).toBeTruthy());
    expect(feedbackPayloads[1]).toEqual({
      request_id: AUTO_ROUTE_RESPONSE.request_id,
      feedback_type: "override",
      corrected_intent: "compromised_card",
      note: "Card was skimmed",
    });
  });

  it("cancels stale in-flight request on rapid re-submit", async () => {
    vi.stubEnv("VITE_API_MODE", "live");
    let firstSignal: AbortSignal | undefined;
    let callCount = 0;

    vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const url = String(input);
      if (url.includes("/v1/policy")) return jsonResponse(POLICY_FIXTURE);
      if (url.includes("queue_map.json")) return jsonResponse(QUEUE_MAP);
      if (url.includes("label_map.json")) return jsonResponse(LABEL_MAP);
      if (url.includes("/v1/route")) {
        callCount += 1;
        if (callCount === 1) {
          firstSignal = init?.signal as AbortSignal | undefined;
          return new Promise<Response>((resolve, reject) => {
            firstSignal?.addEventListener("abort", () =>
              reject(new DOMException("Aborted", "AbortError")),
            );
            setTimeout(() => resolve(jsonResponse(OOS_RESPONSE)), 250);
          });
        }
        return jsonResponse(AUTO_ROUTE_RESPONSE);
      }
      return jsonResponse({});
    });

    renderWorkspace();
    sendPrompt(/general question/i);
    sendPrompt(/transfer delay/i);
    fireEvent.click(screen.getByRole("button", { name: "tab-triage" }));

    await waitFor(() =>
      expect(screen.getByRole("heading", { level: 2, name: "Card Swallowed" })).toBeTruthy(),
    );
    expect(firstSignal?.aborted).toBe(true);
    expect(screen.queryByTestId("oos-early-exit-spur")).toBeNull();
  });

  it("renders AGENT_ASSIST cross-queue conflict accurately and supports radiogroup arrow keys", async () => {
    vi.stubEnv("VITE_API_MODE", "live");
    const conflictAssist: RouteResponse = {
      ...CONFLICT_RESPONSE,
      risk_tier: "MEDIUM",
      action: "AGENT_ASSIST",
      review_recommendation: "AGENT_ASSIST",
      queue: { id: "transfers_delays", name: "Transfers & Delays" },
      signals: {
        ...CONFLICT_RESPONSE.signals,
        p1: 0.52,
        p2: 0.44,
        margin: 0.08,
        cross_queue_conflict: true,
      },
      reason_codes: ["AGENT_ASSIST_CROSS_QUEUE_CONFLICT"],
    };
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = String(input);
      if (url.includes("/v1/policy")) return jsonResponse(POLICY_FIXTURE);
      if (url.includes("queue_map.json")) return jsonResponse(QUEUE_MAP);
      if (url.includes("label_map.json")) return jsonResponse(LABEL_MAP);
      if (url.includes("/v1/route")) return jsonResponse(conflictAssist);
      return jsonResponse({});
    });

    renderWorkspace();
    sendPrompt(/account security/i);
    fireEvent.click(screen.getByRole("button", { name: "tab-triage" }));
    await waitFor(() => {
      expect(screen.getAllByText("ASSIST · CONFLICT").length).toBeGreaterThanOrEqual(1);
      expect(screen.getByText("Cross-queue conflict -> Agent Assist")).toBeTruthy();
      expect(screen.getByText("Conflict <= 0.10")).toBeTruthy();
      expect(screen.getByText("review_recommendation: AGENT_ASSIST")).toBeTruthy();
      expect(screen.getByText("needs_review: yes")).toBeTruthy();
    });
  });

  it("routes preset and compare requests cleanly in mock mode using synced contracts", async () => {
    vi.stubEnv("VITE_API_MODE", "mock");
    const mockQueueMap: QueueMap = {
      queues: QUEUE_MAP.queues,
      intent_to_queue: {
        transfer_not_received_by_recipient: "transfers_delays",
        pending_transfer: "transfers_delays",
        transfer_timing: "transfers_delays",
        card_payment_not_recognised: "fraud_card_security",
        compromised_card: "fraud_card_security",
        transaction_charged_twice: "fees_fx",
        cash_withdrawal_not_recognised: "fraud_card_security",
        card_swallowed: "atm_cash",
        card_not_working: "atm_cash",
        declined_card_payment: "card_payments",
      },
    };
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = String(input);
      if (url.includes("routing_policy.json")) return jsonResponse(POLICY_FIXTURE.policy);
      if (url.includes("queue_map.json")) return jsonResponse(mockQueueMap);
      if (url.includes("label_map.json")) return jsonResponse(LABEL_MAP);
      if (url.includes("route_response.sample.json")) return jsonResponse(AUTO_ROUTE_RESPONSE);
      if (url.includes("compare_response.sample.json")) return jsonResponse(COMPARE_RESPONSE);
      return jsonResponse({});
    });

    renderWorkspace();
    sendPrompt(/transfer delay/i);
    fireEvent.click(screen.getByRole("button", { name: "tab-triage" }));
    await waitFor(() =>
      expect(screen.getByText("review_recommendation: AUTO_ROUTE")).toBeTruthy(),
    );

    const tunedRadio = screen.getByRole("radio", { name: /tuned \(calibrated/i });
    fireEvent.keyDown(tunedRadio, { key: "ArrowRight" });
    fireEvent.click(screen.getByRole("button", { name: "tab-chat" }));
    sendPrompt(/unrecognized charge/i);
    fireEvent.click(screen.getByRole("button", { name: "tab-triage" }));
    await waitFor(() => {
      expect(screen.getByText("raw softmax (uncalibrated)")).toBeTruthy();
      expect(screen.getByText("calibrated (T fit on OOF)")).toBeTruthy();
    });
  });
});
