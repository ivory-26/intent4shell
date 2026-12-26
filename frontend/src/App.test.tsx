import { act, render, screen, waitFor } from "@testing-library/react";
import { fireEvent } from "@testing-library/dom";
import { LazyMotion, domMax } from "motion/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { App } from "./App";

function renderApp() {
  return render(
    <LazyMotion features={domMax} strict>
      <App />
    </LazyMotion>,
  );
}

describe("App shell", () => {
  afterEach(() => {
    vi.restoreAllMocks();
    vi.unstubAllEnvs();
    window.location.hash = "";
  });

  it("renders skip link, landmarks, and switches hash tabs", async () => {
    vi.stubEnv("VITE_API_MODE", "live");
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = String(input);
      if (url.includes("/healthz")) {
        return new Response(
          JSON.stringify({
            status: "ok",
            commit_sha: "abc1234567",
            contract_version: "1.1.0",
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      return new Response(JSON.stringify({}), { status: 404 });
    });

    renderApp();

    // Landing shell shows minimal bar (no console tab strip / Commit-Artifact / Demo only / mock badge in live mode)
    expect(screen.getByRole("link", { name: /skip to main content/i })).toBeTruthy();
    expect(screen.queryByRole("navigation", { name: /primary views/i })).toBeNull();
    expect(screen.queryByTestId("landing-mock-indicator")).toBeNull();
    expect(screen.queryByText(/Demo only — do not paste real personal data/i)).toBeNull();
    expect(screen.queryByText("Commit")).toBeNull();

    // Enter console via Open Console top-bar link -> defaults to #chat (zero mock/demo chrome)
    fireEvent.click(screen.getByRole("link", { name: /open console/i }));
    expect(window.location.hash).toBe("#chat");
    expect(screen.getByRole("navigation", { name: /primary views/i })).toBeTruthy();
    expect(screen.queryByRole("tab", { name: "Overview" })).toBeNull();
    expect(screen.getByRole("tab", { name: "Chat" })).toBeTruthy();
    expect(screen.getByRole("tab", { name: "Triage" })).toBeTruthy();
    expect(screen.queryByText(/Demo only — do not paste real personal data/i)).toBeNull();
    expect(screen.queryByText("Commit")).toBeNull();

    // Operator tab (#triage) restores provenance footer and API status
    fireEvent.click(screen.getByRole("tab", { name: "Triage" }));
    expect(window.location.hash).toBe("#triage");
    expect(screen.getByText("Commit")).toBeTruthy();
    expect(screen.getByText("Artifact")).toBeTruthy();
    expect(screen.getAllByText(/Demo only — do not paste real personal data/i)).toHaveLength(1);
    await waitFor(() => {
      expect(screen.getByText("API ok")).toBeTruthy();
    });

    fireEvent.click(screen.getByRole("tab", { name: "Batch" }));
    expect(window.location.hash).toBe("#batch");
    expect(
      screen.getByRole("heading", { level: 1, name: "Batch Routing Ledger" }),
    ).toBeTruthy();

    // Non-tab hash (#main-content) must preserve Batch.
    act(() => {
      window.location.hash = "#main-content";
      window.dispatchEvent(new HashChangeEvent("hashchange"));
    });
    expect(
      screen.getByRole("heading", { level: 1, name: "Batch Routing Ledger" }),
    ).toBeTruthy();
    expect(
      screen.getByRole("tab", { name: "Batch" }).getAttribute("aria-selected"),
    ).toBe("true");

    fireEvent.click(screen.getByRole("tab", { name: "Evidence & Scale" }));
    expect(window.location.hash).toBe("#evidence");
    await waitFor(
      () => {
        expect(
          screen.getByRole("heading", { level: 1, name: "Evidence & Scale" }),
        ).toBeTruthy();
      },
      { timeout: 10000 },
    );

    // Non-tab hashes (such as the skip link #main-content) must preserve active tab.
    act(() => {
      window.location.hash = "#main-content";
      window.dispatchEvent(new HashChangeEvent("hashchange"));
    });
    expect(
      screen.getByRole("heading", { level: 1, name: "Evidence & Scale" }),
    ).toBeTruthy();
    expect(
      screen.getByRole("tab", { name: "Evidence & Scale" }).getAttribute("aria-selected"),
    ).toBe("true");
  }, 15_000);

  it("supports arrow-key, Home, and End tab navigation with roving tabIndex", async () => {
    window.location.hash = "#triage";
    vi.stubEnv("VITE_API_MODE", "live");
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = String(input);
      if (url.includes("/healthz")) {
        return new Response(JSON.stringify({ status: "ok" }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      return new Response(JSON.stringify({}), { status: 404 });
    });

    renderApp();
    await waitFor(() => {
      expect(screen.getByRole("tab", { name: "Triage" })).toBeTruthy();
    });
    const chat = screen.getByRole("tab", { name: "Chat" });
    const triage = screen.getByRole("tab", { name: "Triage" });
    const batch = screen.getByRole("tab", { name: "Batch" });
    const evidence = screen.getByRole("tab", { name: "Evidence & Scale" });

    expect(triage.getAttribute("tabindex")).toBe("0");
    expect(chat.getAttribute("tabindex")).toBe("-1");
    expect(batch.getAttribute("tabindex")).toBe("-1");

    fireEvent.keyDown(triage, { key: "ArrowRight" });
    expect(batch.getAttribute("aria-selected")).toBe("true");
    expect(batch.getAttribute("tabindex")).toBe("0");

    fireEvent.keyDown(batch, { key: "End" });
    expect(evidence.getAttribute("aria-selected")).toBe("true");

    fireEvent.keyDown(evidence, { key: "Home" });
    expect(chat.getAttribute("aria-selected")).toBe("true");
  });

  it("shows subtle mock indicator on landing and full mock chrome in console mode", async () => {
    vi.stubEnv("VITE_API_MODE", "mock");
    vi.spyOn(globalThis, "fetch").mockResolvedValue(
      new Response(JSON.stringify({ status: "ok" }), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      }),
    );

    renderApp();

    // Landing shows understated inline mock indicator, not full amber console banner
    expect(screen.getByTestId("landing-mock-indicator")).toBeTruthy();
    expect(
      screen.queryByText(/Mock mode \(illustrative data\) — live API calls are disabled/i),
    ).toBeNull();

    // Entering console (#chat) stays clean without mock banner or provenance footer
    fireEvent.click(screen.getByRole("link", { name: /open console/i }));
    expect(window.location.hash).toBe("#chat");
    expect(
      screen.queryByText(/Mock mode \(illustrative data\) — live API calls are disabled/i),
    ).toBeNull();
    expect(screen.queryByText(/Demo only — do not paste real personal data/i)).toBeNull();

    // Switching to operator tab (#triage) shows full mock banner, badge, provenance, and Demo only notice
    fireEvent.click(screen.getByRole("tab", { name: "Triage" }));
    await waitFor(() => {
      expect(
        screen.getByText(/Mock mode \(illustrative data\) — live API calls are disabled/i),
      ).toBeTruthy();
    });
    expect(screen.getByText("Mock (Illustrative)")).toBeTruthy();
    expect(screen.getByText("Commit")).toBeTruthy();
    expect(screen.getAllByText(/Demo only — do not paste real personal data/i)).toHaveLength(1);
  });

  it("shows degraded badge when healthz reports degraded", async () => {
    window.location.hash = "#triage";
    vi.stubEnv("VITE_API_MODE", "live");
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = String(input);
      if (url.includes("/healthz")) {
        return new Response(JSON.stringify({ status: "degraded" }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      return new Response(JSON.stringify({}), { status: 404 });
    });

    renderApp();

    await waitFor(() => {
      expect(screen.getByText("API degraded")).toBeTruthy();
    });
  });

  it("keeps theme state synced between console and landing shells", async () => {
    window.location.hash = "#triage";
    vi.stubEnv("VITE_API_MODE", "live");
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = String(input);
      if (url.includes("/healthz")) {
        return new Response(JSON.stringify({ status: "ok" }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      return new Response(JSON.stringify({}), { status: 404 });
    });

    renderApp();
    await waitFor(() => expect(screen.getByText("API ok")).toBeTruthy());

    // Toggle to dark inside console
    const consoleToggle = screen.getByRole("button", { name: /switch to dark mode/i });
    fireEvent.click(consoleToggle);
    expect(document.documentElement.classList.contains("dark")).toBe(true);

    // Return to landing and verify toggle icon/label reflects dark mode
    fireEvent.click(screen.getByRole("button", { name: "IntentFit" }));
    expect(window.location.hash).toBe("#overview");
    const landingToggle = screen.getByRole("button", { name: /switch to light mode/i });
    expect(landingToggle.getAttribute("aria-pressed")).toBe("true");
  });

  it("shows unavailable state when healthz fails in console mode", async () => {
    window.location.hash = "#triage";
    vi.stubEnv("VITE_API_MODE", "live");
    vi.spyOn(globalThis, "fetch").mockRejectedValueOnce(new Error("offline"));

    renderApp();

    await waitFor(() => {
      expect(screen.getByText("API unavailable")).toBeTruthy();
    });
    expect(screen.getAllByRole("alert").length).toBeGreaterThanOrEqual(1);
  });
});
