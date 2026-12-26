import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { LazyMotion, domMax } from "motion/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { App } from "../App";

const LABEL_MAP = {
  num_labels: 77,
  id2label: { "0": "card_swallowed", "1": "transfer_not_received_by_recipient" },
};

const QUEUE_MAP = {
  queues: [
    { id: "fraud_card_security", name: "Fraud & Card Security", risk_tier: "HIGH" },
    { id: "account_access_security", name: "Account Access & Security", risk_tier: "HIGH" },
    { id: "atm_cash", name: "ATM & Cash", risk_tier: "MEDIUM" },
    { id: "card_payments", name: "Card Payments", risk_tier: "MEDIUM" },
    { id: "transfers_delays", name: "Transfers & Delays", risk_tier: "MEDIUM" },
    { id: "topups_refunds", name: "Top-ups & Refunds", risk_tier: "MEDIUM" },
    { id: "cards_ordering", name: "Cards & Ordering", risk_tier: "LOW" },
    { id: "fees_fx", name: "Fees & Currency", risk_tier: "LOW" },
  ],
  intent_to_queue: {
    card_swallowed: "atm_cash",
    transfer_not_received_by_recipient: "transfers_delays",
  },
};

const POLICY = {
  schema_version: "1.1.0",
  contract_version: "1.1.0",
  model_version: "template-v1.0.0",
  provenance: "illustrative",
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

function mockContractsFetch() {
  return vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
    const url = String(input);
    if (url.includes("/healthz") || url.includes("healthz.sample.json")) {
      return new Response(JSON.stringify({ status: "ok", contract_version: "1.1.0" }), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      });
    }
    if (url.includes("label_map.json")) {
      return new Response(JSON.stringify(LABEL_MAP), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      });
    }
    if (url.includes("queue_map.json")) {
      return new Response(JSON.stringify(QUEUE_MAP), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      });
    }
    if (url.includes("routing_policy.json")) {
      return new Response(JSON.stringify(POLICY), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      });
    }
    return new Response(JSON.stringify({}), { status: 404 });
  });
}

function renderApp() {
  return render(
    <LazyMotion features={domMax} strict>
      <App />
    </LazyMotion>,
  );
}

describe("LandingView & Overview routing QA", () => {
  afterEach(() => {
    vi.restoreAllMocks();
    vi.unstubAllEnvs();
    window.location.hash = "";
  });

  it("renders Overview at / with single h1 and dynamic contract specs (zero fabricated metrics)", async () => {
    vi.stubEnv("VITE_API_MODE", "live");
    mockContractsFetch();

    renderApp();

    await waitFor(() => {
      expect(screen.getByTestId("spec-intent-count").textContent).toBe("77");
      expect(screen.getByTestId("spec-queue-count").textContent).toBe("8");
      expect(screen.getByTestId("spec-gate-count").textContent).toBe("3");
      expect(screen.getByTestId("spec-tier-count").textContent).toBe("3 risk tiers · v1.1.0");
      expect(screen.getByTestId("spec-energy-threshold").textContent).toBe("> -6.0");
    });

    expect(document.querySelectorAll("h1").length).toBe(1);
    expect(
      screen.getByText(/Send every support message to the right place/i),
    ).toBeTruthy();

    const bodyText = document.body.textContent ?? "";
    expect(bodyText).not.toMatch(/\b\d{2}\.\d+%\s*(accuracy|f1|ece)/i);
  });

  it("updates ArchitectureSchematicSvg detail panel when clicking gate nodes", async () => {
    vi.stubEnv("VITE_API_MODE", "live");
    mockContractsFetch();

    renderApp();
    await waitFor(() => expect(screen.getByTestId("spec-intent-count").textContent).toBe("77"));

    const gate2Btn = screen.getByRole("button", { name: /G2.*Cross-Queue Conflict/i });
    fireEvent.click(gate2Btn);
    expect(screen.getByTestId("schematic-detail").textContent).toContain("margin (p1 - p2) <= 0.10");

    const gate3Btn = screen.getByRole("button", { name: /G3.*Risk-Tier Thresholds/i });
    fireEvent.click(gate3Btn);
    expect(screen.getByTestId("schematic-detail").textContent).toContain("HIGH: >= 90%");
  });

  it("navigates via Let's Start CTA, launchpad cards, brand link, and preserves active tab on #main-content", async () => {
    vi.stubEnv("VITE_API_MODE", "live");
    mockContractsFetch();

    renderApp();
    await waitFor(() => expect(screen.getByTestId("spec-intent-count").textContent).toBe("77"));

    // Landing shell hides console tabs, Commit/Artifact metadata, and Demo only notice
    expect(screen.queryByRole("navigation", { name: /primary views/i })).toBeNull();
    expect(screen.queryByText("Commit")).toBeNull();
    expect(screen.queryByText(/Demo only — do not paste real personal data/i)).toBeNull();

    // Skip link preserves Overview
    act(() => {
      window.location.hash = "#main-content";
      window.dispatchEvent(new HashChangeEvent("hashchange"));
    });
    expect(
      screen.getByText(/Send every support message to the right place/i),
    ).toBeTruthy();

    // Open Console -> #chat (privacy notice present under composer; operator footer hidden)
    fireEvent.click(screen.getByRole("link", { name: /open console/i }));
    expect(window.location.hash).toBe("#chat");
    expect(screen.getByRole("heading", { level: 1, name: "Banking Support" })).toBeTruthy();
    expect(screen.getByRole("navigation", { name: /primary views/i })).toBeTruthy();
    expect(screen.queryByRole("tab", { name: "Overview" })).toBeNull();
    expect(screen.getAllByText(/Demo only — do not paste real personal data/i)).toHaveLength(1);

    // Switching to Triage restores operator privacy notice, Commit/Artifact, and API badge
    fireEvent.click(screen.getByRole("tab", { name: "Triage" }));
    expect(screen.getAllByText(/Demo only — do not paste real personal data/i)).toHaveLength(1);
    expect(screen.getByText("Commit")).toBeTruthy();
    await waitFor(() => expect(screen.getByText("API ok")).toBeTruthy());

    // Brand link returns to #overview (standalone landing shell)
    fireEvent.click(screen.getByRole("button", { name: "IntentFit" }));
    expect(window.location.hash).toBe("#overview");
    expect(screen.queryByRole("navigation", { name: /primary views/i })).toBeNull();
    expect(
      screen.getByText(/Send every support message to the right place/i),
    ).toBeTruthy();

    // Launchpad Batch -> #batch
    fireEvent.click(screen.getByRole("button", { name: /02 \/ BATCH/i }));
    expect(window.location.hash).toBe("#batch");
    expect(
      screen.getByRole("heading", { level: 1, name: "Batch Routing Ledger" }),
    ).toBeTruthy();

    // Brand link returns -> #overview
    fireEvent.click(screen.getByRole("button", { name: "IntentFit" }));
    expect(window.location.hash).toBe("#overview");
    await waitFor(() =>
      expect(
        screen.getByText(/Send every support message to the right place/i),
      ).toBeTruthy(),
    );
  });

  it("updates ribbon counts and schematic detail dynamically for alternate contract inputs", async () => {
    vi.stubEnv("VITE_API_MODE", "live");
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = String(input);
      if (url.includes("/healthz")) {
        return new Response(JSON.stringify({ status: "ok", contract_version: "2.0.0" }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      if (url.includes("label_map.json")) {
        return new Response(
          JSON.stringify({ num_labels: 42, id2label: { "0": "card_arrival" } }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      if (url.includes("queue_map.json")) {
        return new Response(
          JSON.stringify({
            queues: [
              { id: "q_high", name: "High Q", risk_tier: "HIGH" },
              { id: "q_low_a", name: "Low A", risk_tier: "LOW" },
              { id: "q_low_b", name: "Low B", risk_tier: "LOW" },
              { id: "q_med", name: "Med Q", risk_tier: "MEDIUM" },
            ],
            intent_to_queue: { card_arrival: "q_low_a" },
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      if (url.includes("routing_policy.json")) {
        return new Response(
          JSON.stringify({
            ...POLICY,
            contract_version: "2.0.0",
            oos_guardrail: {
              ...POLICY.oos_guardrail,
              enabled: false,
              energy_temperature: 2.5,
              energy_threshold: -4.2,
            },
            cross_queue_check: {
              ...POLICY.cross_queue_check,
              max_margin_for_dual_intent_flag: 0.25,
            },
            tier_thresholds: {
              ...POLICY.tier_thresholds,
              HIGH: { ...POLICY.tier_thresholds.HIGH, auto_min_p1: 0.94 },
            },
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      return new Response(JSON.stringify({}), { status: 404 });
    });

    renderApp();

    await waitFor(() => {
      expect(screen.getByTestId("spec-intent-count").textContent).toBe("42");
      expect(screen.getByTestId("spec-queue-count").textContent).toBe("4");
      expect(screen.getByTestId("spec-gate-count").textContent).toBe("3");
      expect(screen.getByTestId("spec-tier-count").textContent).toBe("3 risk tiers · v2.0.0");
      expect(screen.getByTestId("spec-energy-threshold").textContent).toBe("> -4.2");
    });

    expect(screen.getByText("Tiers: 1H / 1M / 2L")).toBeTruthy();
    expect(screen.getByTestId("schematic-detail").textContent).toContain("E > -4.2");
    expect(screen.getByText("enabled=false · E > -4.2")).toBeTruthy();

    fireEvent.click(screen.getByRole("button", { name: /G2.*Cross-Queue Conflict/i }));
    expect(screen.getByTestId("schematic-detail").textContent).toContain("margin (p1 - p2) <= 0.25");

    fireEvent.click(screen.getByRole("button", { name: /G3.*Risk-Tier Thresholds/i }));
    expect(screen.getByTestId("schematic-detail").textContent).toContain("HIGH: >= 94%");
  });

  it("exposes accessible slide labels on progress rail and ignores modified/editable keydown events", async () => {
    vi.stubEnv("VITE_API_MODE", "live");
    mockContractsFetch();
    const scrollSpy = vi.fn();
    Element.prototype.scrollIntoView = scrollSpy;

    renderApp();
    await waitFor(() => expect(screen.getByTestId("spec-intent-count").textContent).toBe("77"));

    // Both desktop and mobile rail buttons expose descriptive aria-labels
    const slide1Buttons = screen.getAllByRole("button", { name: "Slide 01: Cover" });
    expect(slide1Buttons.length).toBeGreaterThanOrEqual(2);

    // Modified keys and defaultPrevented must NOT jump slides
    fireEvent.keyDown(document.body, { key: "ArrowDown", ctrlKey: true });
    fireEvent.keyDown(document.body, { key: "ArrowDown", metaKey: true });
    fireEvent.keyDown(document.body, { key: "ArrowDown", altKey: true });
    const prevented = new KeyboardEvent("keydown", { key: "ArrowDown", cancelable: true });
    prevented.preventDefault();
    window.dispatchEvent(prevented);
    expect(scrollSpy).not.toHaveBeenCalled();

    // ContentEditable targets must NOT jump slides
    const editable = document.createElement("div");
    editable.setAttribute("contenteditable", "true");
    document.body.appendChild(editable);
    fireEvent.keyDown(editable, { key: "ArrowDown" });
    editable.remove();
    expect(scrollSpy).not.toHaveBeenCalled();

    // Unmodified ArrowDown advances slide cleanly
    fireEvent.keyDown(document.body, { key: "ArrowDown" });
    expect(scrollSpy).toHaveBeenCalledTimes(1);
  });

  it("uses behavior: 'auto' for scrollIntoView when prefers-reduced-motion is enabled", async () => {
    vi.stubEnv("VITE_API_MODE", "live");
    mockContractsFetch();
    const origMatchMedia = window.matchMedia;
    window.matchMedia = vi.fn().mockImplementation((query: string) => ({
      matches: query.includes("prefers-reduced-motion"),
      media: query,
      onchange: null,
      addListener: vi.fn(),
      removeListener: vi.fn(),
      addEventListener: vi.fn(),
      removeEventListener: vi.fn(),
      dispatchEvent: vi.fn(),
    }));
    const scrollSpy = vi.fn();
    Element.prototype.scrollIntoView = scrollSpy;

    try {
      renderApp();
      await waitFor(() => expect(screen.getByTestId("spec-intent-count").textContent).toBe("77"));
      fireEvent.click(screen.getAllByRole("button", { name: "Slide 02: Why It Matters" })[0]);
      expect(scrollSpy).toHaveBeenCalledWith(
        expect.objectContaining({ behavior: "auto" }),
      );
    } finally {
      window.matchMedia = origMatchMedia;
    }
  });
});
