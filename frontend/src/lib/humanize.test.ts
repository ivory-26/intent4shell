import { describe, expect, it } from "vitest";
import { humanizeIntent, humanizeQueue, synthesizeRationale } from "./humanize";
import type { PolicyConfig, QueueMap, RouteResponse } from "./types";

const QUEUE_MAP: QueueMap = {
  queues: [
    { id: "atm_cash", name: "ATM & Cash", risk_tier: "MEDIUM" },
    { id: "fraud_card_security", name: "Fraud & Card Security", risk_tier: "HIGH" },
    { id: "transfers_delays", name: "Transfers & Delays", risk_tier: "MEDIUM" },
  ],
  intent_to_queue: {},
};

const POLICY: PolicyConfig = {
  schema_version: "1.1.0",
  contract_version: "1.1.0",
  model_version: "tuned-v1",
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
};

const BASE_ROUTE: RouteResponse = {
  request_id: "req_test",
  model: "tuned",
  predicted_intent: "transfer_not_received_by_recipient",
  confidence: 0.92,
  review_recommendation: "AUTO_ROUTE",
  needs_review: false,
  action: "AUTO_ROUTE",
  queue: { id: "transfers_delays", name: "Transfers & Delays" },
  risk_tier: "MEDIUM",
  top3: [
    { intent: "transfer_not_received_by_recipient", probability: 0.92, queue_id: "transfers_delays", risk_tier: "MEDIUM" },
    { intent: "pending_transfer", probability: 0.04, queue_id: "transfers_delays", risk_tier: "MEDIUM" },
    { intent: "lost_or_stolen_card", probability: 0.02, queue_id: "fraud_card_security", risk_tier: "HIGH" },
  ],
  signals: {
    p1: 0.92,
    p2: 0.04,
    margin: 0.88,
    entropy_norm: 0.12,
    energy_score: -8.8,
    oos_flagged: false,
    cross_queue_conflict: false,
  },
  reason_codes: ["AUTO_ROUTE_GATES_PASSED"],
  explanation: "ok",
  latency_ms: 14.2,
  runtime_used: "onnx_int8",
  model_version: "tuned",
  policy_version: "tuned-v1.1.0",
  policy_overridden: false,
  contract_version: "1.1.0",
};

describe("humanize helpers", () => {
  it("humanizes banking intent slugs, strips stray punctuation, and preserves acronyms", () => {
    expect(humanizeIntent("Refund_not_showing_up")).toBe("Refund Not Showing Up");
    expect(humanizeIntent("reverted_card_payment?")).toBe("Reverted Card Payment");
    expect(humanizeIntent("atm_support")).toBe("ATM Support");
    expect(humanizeIntent("pin_blocked")).toBe("PIN Blocked");
    expect(humanizeIntent("apple_pay_or_google_pay")).toBe("Apple Pay or Google Pay");
    expect(humanizeIntent("visa_or_mastercard")).toBe("Visa or Mastercard");
    expect(humanizeIntent("transfer_not_received_by_recipient")).toBe(
      "Transfer Not Received by Recipient",
    );
    expect(humanizeIntent("lost_or_stolen_card")).toBe("Lost or Stolen Card");
  });

  it("humanizes queues from queue_map.json with deterministic fallback", () => {
    expect(humanizeQueue("atm_cash", QUEUE_MAP)).toBe("ATM & Cash");
    expect(humanizeQueue("unknown_fx_desk", QUEUE_MAP)).toBe("Unknown FX Desk");
    expect(humanizeQueue("", QUEUE_MAP)).toBe("—");
  });

  it("synthesizes plain-English rationales for AUTO_ROUTE, OOD, conflict, and AGENT_ASSIST", () => {
    expect(synthesizeRationale(BASE_ROUTE, POLICY, QUEUE_MAP)).toContain(
      "Passed scope, queue-conflict, and Medium-risk checks",
    );
    const oos = {
      ...BASE_ROUTE,
      action: "HUMAN_ESCALATE" as const,
      signals: { ...BASE_ROUTE.signals, energy_score: -2.4, oos_flagged: true },
    };
    expect(synthesizeRationale(oos, POLICY, QUEUE_MAP)).toContain(
      "out-of-scope guardrail (limit -6.00)",
    );
    const conflict = {
      ...BASE_ROUTE,
      action: "HUMAN_ESCALATE" as const,
      risk_tier: "HIGH" as const,
      signals: { ...BASE_ROUTE.signals, margin: 0.04, cross_queue_conflict: true },
      reason_codes: ["HUMAN_ESCALATE_CROSS_QUEUE_HIGH_RISK" as const],
    };
    expect(synthesizeRationale(conflict, POLICY, QUEUE_MAP)).toContain(
      "Transfers & Delays and Fraud & Card Security",
    );
    expect(synthesizeRationale(conflict, POLICY, QUEUE_MAP)).toContain("High-risk");

    const conflictAssist = {
      ...BASE_ROUTE,
      action: "AGENT_ASSIST" as const,
      risk_tier: "MEDIUM" as const,
      signals: { ...BASE_ROUTE.signals, p1: 0.52, margin: 0.04, cross_queue_conflict: true },
      reason_codes: ["AGENT_ASSIST_CROSS_QUEUE_CONFLICT" as const],
    };
    expect(synthesizeRationale(conflictAssist, POLICY, QUEUE_MAP)).toContain(
      "goes to agent assist",
    );

    const conflictLowP1 = {
      ...BASE_ROUTE,
      action: "HUMAN_ESCALATE" as const,
      risk_tier: "MEDIUM" as const,
      signals: { ...BASE_ROUTE.signals, p1: 0.30, margin: 0.04, cross_queue_conflict: true },
      reason_codes: ["HUMAN_ESCALATE_P1_BELOW_ASSIST_FLOOR" as const],
    };
    expect(synthesizeRationale(conflictLowP1, POLICY, QUEUE_MAP)).toContain(
      "below the 45% assist floor",
    );
    const assist = {
      ...BASE_ROUTE,
      action: "AGENT_ASSIST" as const,
      risk_tier: "HIGH" as const,
      signals: { ...BASE_ROUTE.signals, p1: 0.72, margin: 0.3 },
    };
    expect(synthesizeRationale(assist, POLICY, QUEUE_MAP)).toContain(
      "below the 90% High-risk auto-route floor",
    );

    // Stale policy (90% floor) must never claim AUTO_ROUTE at 42.8% cleared 90%.
    const staleAuto = {
      ...BASE_ROUTE,
      confidence: 0.428,
      action: "AUTO_ROUTE" as const,
      risk_tier: "HIGH" as const,
      policy_version: "tuned-rung3-fold",
      signals: { ...BASE_ROUTE.signals, p1: 0.428, margin: 0.012 },
    };
    const staleRationale = synthesizeRationale(staleAuto, POLICY, QUEUE_MAP);
    expect(staleRationale).not.toContain("above 90% floor");
    expect(staleRationale).toContain("policy sync pending");

    // Matching 40% floor reports exact cleared floor cleanly.
    const livePolicy = {
      ...POLICY,
      model_version: "tuned-rung3-fold",
      tier_thresholds: {
        ...POLICY.tier_thresholds,
        HIGH: { ...POLICY.tier_thresholds.HIGH, auto_min_p1: 0.4 },
      },
    };
    expect(synthesizeRationale(staleAuto, livePolicy, QUEUE_MAP)).toContain(
      "(meets 40% floor)",
    );

    // Lower stale cached floor (40% old vs 95% new policy_version) also waits for sync.
    const newerHighAuto = {
      ...staleAuto,
      confidence: 0.95,
      policy_version: "tuned-rung4-strict",
      signals: { ...staleAuto.signals, p1: 0.95, margin: 0.7 },
    };
    const staleLowRationale = synthesizeRationale(newerHighAuto, livePolicy, QUEUE_MAP);
    expect(staleLowRationale).not.toContain("(meets 40% floor)");
    expect(staleLowRationale).toContain("policy sync pending; response policy tuned-rung4-strict");
  });
});
