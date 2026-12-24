import { render, screen, waitFor } from "@testing-library/react";
import { fireEvent } from "@testing-library/dom";
import { afterEach, describe, expect, it, vi } from "vitest";
import { App } from "./App";

describe("App shell", () => {
  afterEach(() => {
    vi.restoreAllMocks();
    vi.unstubAllEnvs();
    window.location.hash = "";
  });

  it("renders skip link, landmarks, and switches hash tabs", async () => {
    vi.stubEnv("VITE_API_MODE", "live");
    vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(
      new Response(
        JSON.stringify({
          status: "ok",
          commit_sha: "abc1234567",
          contract_version: "1.0.0",
        }),
        { status: 200, headers: { "Content-Type": "application/json" } },
      ),
    );

    render(<App />);

    expect(screen.getByRole("link", { name: /skip to main content/i })).toBeTruthy();
    expect(screen.getByRole("navigation", { name: /primary views/i })).toBeTruthy();

    await waitFor(() => {
      expect(screen.getByText("API ok")).toBeTruthy();
    });

    fireEvent.click(screen.getByRole("tab", { name: "Batch" }));
    expect(window.location.hash).toBe("#batch");
    expect(screen.getByText("Scheduled for Issue #17")).toBeTruthy();

    fireEvent.click(screen.getByRole("tab", { name: "Evidence & Scale" }));
    expect(window.location.hash).toBe("#evidence");
    expect(screen.getByText("Scheduled for Issue #18")).toBeTruthy();
  });

  it("shows degraded badge when healthz reports degraded", async () => {
    vi.stubEnv("VITE_API_MODE", "live");
    vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(
      new Response(JSON.stringify({ status: "degraded" }), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      }),
    );

    render(<App />);

    await waitFor(() => {
      expect(screen.getByText("API degraded")).toBeTruthy();
    });
  });

  it("shows mock badge and ribbon in mock mode", async () => {
    vi.stubEnv("VITE_API_MODE", "mock");
    vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(
      new Response(JSON.stringify({ status: "ok" }), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      }),
    );

    render(<App />);

    await waitFor(() => {
      expect(screen.getByText("Mock (Illustrative)")).toBeTruthy();
    });
  });

  it("shows unavailable state when healthz fails", async () => {
    vi.stubEnv("VITE_API_MODE", "live");
    vi.spyOn(globalThis, "fetch").mockRejectedValueOnce(new Error("offline"));

    render(<App />);

    await waitFor(() => {
      expect(screen.getByText("API unavailable")).toBeTruthy();
    });
    expect(screen.getByRole("alert")).toBeTruthy();
  });
});
