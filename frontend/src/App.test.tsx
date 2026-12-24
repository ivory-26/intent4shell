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

    // Landing shell shows minimal bar (no console tab strip / mock sign / Commit-Artifact / Demo only)
    expect(screen.getByRole("link", { name: /skip to main content/i })).toBeTruthy();
    expect(screen.queryByRole("navigation", { name: /primary views/i })).toBeNull();
    expect(screen.queryByTestId("landing-mock-indicator")).toBeNull();
    expect(screen.queryByText(/Demo only — do not paste real personal data/i)).toBeNull();
    expect(screen.queryByText("Commit")).toBeNull();

    // Enter console via Let's Start
    fireEvent.click(screen.getAllByRole("button", { name: /let's start/i })[0]);
    expect(window.location.hash).toBe("#triage");
    expect(screen.getByRole("navigation", { name: /primary views/i })).toBeTruthy();
    expect(screen.queryByRole("tab", { name: "Overview" })).toBeNull();
    expect(screen.queryByText("Commit")).toBeNull();
    expect(screen.queryByText(/Demo only — do not paste real personal data/i)).toBeNull();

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
    expect(screen.getByText("Scheduled for Issue #18")).toBeTruthy();

    // Non-tab hashes (such as the skip link #main-content) must preserve active tab.
    act(() => {
      window.location.hash = "#main-content";
      window.dispatchEvent(new HashChangeEvent("hashchange"));
    });
    expect(screen.getByText("Scheduled for Issue #18")).toBeTruthy();
    expect(
      screen.getByRole("tab", { name: "Evidence & Scale" }).getAttribute("aria-selected"),
    ).toBe("true");
  });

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
    const triage = screen.getByRole("tab", { name: "Triage" });
    const batch = screen.getByRole("tab", { name: "Batch" });
    const evidence = screen.getByRole("tab", { name: "Evidence & Scale" });

    expect(triage.getAttribute("tabindex")).toBe("0");
    expect(batch.getAttribute("tabindex")).toBe("-1");

    fireEvent.keyDown(triage, { key: "ArrowRight" });
    expect(batch.getAttribute("aria-selected")).toBe("true");
    expect(batch.getAttribute("tabindex")).toBe("0");

    fireEvent.keyDown(batch, { key: "End" });
    expect(evidence.getAttribute("aria-selected")).toBe("true");

    fireEvent.keyDown(evidence, { key: "Home" });
    expect(triage.getAttribute("aria-selected")).toBe("true");
  });

  it("hides mock sign on landing and shows mock banner inside console mode", async () => {
    vi.stubEnv("VITE_API_MODE", "mock");
    vi.spyOn(globalThis, "fetch").mockResolvedValue(
      new Response(JSON.stringify({ status: "ok" }), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      }),
    );

    renderApp();

    // Landing hides mock sign completely
    expect(screen.queryByTestId("landing-mock-indicator")).toBeNull();
    expect(
      screen.queryByText(/Mock mode \(illustrative data\) — live API calls are disabled/i),
    ).toBeNull();

    // Entering console shows top mock banner without redundant badge/commit row
    fireEvent.click(screen.getAllByRole("button", { name: /let's start/i })[0]);
    await waitFor(() => {
      expect(
        screen.getByText(/Mock mode \(illustrative data\) — live API calls are disabled/i),
      ).toBeTruthy();
    });
    expect(screen.queryByText("Mock (Illustrative)")).toBeNull();
    expect(screen.queryByText("Commit")).toBeNull();
  });

  it("shows offline banner when healthz fails in console mode", async () => {
    window.location.hash = "#triage";
    vi.stubEnv("VITE_API_MODE", "live");
    vi.spyOn(globalThis, "fetch").mockRejectedValueOnce(new Error("offline"));

    renderApp();

    await waitFor(() => {
      expect(screen.getAllByRole("alert").length).toBeGreaterThanOrEqual(1);
    });
  });
});
