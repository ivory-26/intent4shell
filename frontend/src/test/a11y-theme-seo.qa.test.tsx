import fs from "node:fs";
import path from "node:path";
import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { LazyMotion, domMax } from "motion/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { App } from "../App";
import { ChartDataTable } from "../components/ChartDataTable";
import { ErrorBoundary } from "../components/ErrorBoundary";
import { THEME_STORAGE_KEY } from "../lib/theme";

const frontendDir = path.resolve(import.meta.dirname, "../..");

function createMemoryStorage(): Storage {
  const store = new Map<string, string>();
  return {
    get length() {
      return store.size;
    },
    clear: () => store.clear(),
    getItem: (key: string) => store.get(key) ?? null,
    key: (index: number) => [...store.keys()][index] ?? null,
    removeItem: (key: string) => {
      store.delete(key);
    },
    setItem: (key: string, value: string) => {
      store.set(key, String(value));
    },
  };
}

function renderApp() {
  return render(
    <LazyMotion features={domMax} strict>
      <App />
    </LazyMotion>,
  );
}

describe("dark mode, ErrorBoundary, a11y, and 12/12 SEO", () => {
  beforeEach(() => {
    Object.defineProperty(window, "localStorage", {
      value: createMemoryStorage(),
      configurable: true,
    });
  });

  afterEach(() => {
    vi.restoreAllMocks();
    vi.unstubAllEnvs();
    window.localStorage.clear();
    document.documentElement.classList.remove("dark");
    window.location.hash = "";
  });

  it("toggles dark mode, persists localStorage, and has exactly one h1", async () => {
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

    expect(document.querySelectorAll("h1").length).toBe(1);

    const toggle = screen.getByRole("button", { name: /switch to dark mode/i });
    fireEvent.click(toggle);
    expect(document.documentElement.classList.contains("dark")).toBe(true);
    expect(window.localStorage.getItem(THEME_STORAGE_KEY)).toBe("dark");

    act(() => {
      fireEvent.click(screen.getByRole("button", { name: /switch to light mode/i }));
    });
    expect(document.documentElement.classList.contains("dark")).toBe(false);
    expect(window.localStorage.getItem(THEME_STORAGE_KEY)).toBe("light");
  });

  it("catches child render errors in ErrorBoundary and recovers on retry", () => {
    const spy = vi.spyOn(console, "error").mockImplementation(() => {});
    let shouldThrow = true;
    function Flaky() {
      if (shouldThrow) throw new Error("boom");
      return <span>recovered</span>;
    }

    render(
      <ErrorBoundary scope="Evidence">
        <Flaky />
      </ErrorBoundary>,
    );
    expect(screen.getByRole("alert")).toBeTruthy();
    expect(screen.getByText("Evidence failed to render")).toBeTruthy();

    shouldThrow = false;
    fireEvent.click(screen.getByRole("button", { name: "Retry" }));
    expect(screen.getByText("recovered")).toBeTruthy();
    spy.mockRestore();
  });

  it("toggles accessible ChartDataTable fallback", () => {
    render(
      <ChartDataTable
        caption="Sample"
        columns={[
          { key: "label", label: "Action" },
          { key: "count", label: "Count", numeric: true },
        ]}
        rows={[{ label: "AUTO_ROUTE", count: 12 }]}
      />,
    );
    fireEvent.click(screen.getByRole("button", { name: /view data table/i }));
    expect(screen.getByText("AUTO_ROUTE")).toBeTruthy();
    expect(screen.getByText("12")).toBeTruthy();
  });

  it("passes all 12/12 SEO checks and CSP-safe theme-init.js", () => {
    const html = fs.readFileSync(path.join(frontendDir, "index.html"), "utf8");
    const robots = fs.readFileSync(
      path.join(frontendDir, "public/robots.txt"),
      "utf8",
    );
    const sitemap = fs.readFileSync(
      path.join(frontendDir, "public/sitemap.xml"),
      "utf8",
    );
    expect(
      fs.existsSync(path.join(frontendDir, "public/theme-init.js")),
    ).toBe(true);

    expect(html).toMatch(/<html\s+lang="en"/i);
    const titleMatch = html.match(/<title>([^<]+)<\/title>/i);
    expect(titleMatch).toBeTruthy();
    expect(titleMatch![1].length).toBeGreaterThanOrEqual(15);
    expect(titleMatch![1].length).toBeLessThanOrEqual(70);
    expect(html).toMatch(/<meta\s+name="description"/i);
    expect(html).toMatch(/<meta\s+name="viewport"/i);
    expect(html).toMatch(/<link\s+rel="canonical"\s+href="https:\/\//i);
    expect(html).toMatch(/property="og:title"/i);
    expect(html).toMatch(/property="og:description"/i);
    expect(html).toMatch(/property="og:type"/i);
    expect(html).toMatch(/property="og:url"/i);
    expect(html).toMatch(/property="og:site_name"/i);
    expect(html).toMatch(/name="twitter:card"/i);
    expect(html).toMatch(/<script\s+src="\/theme-init\.js"><\/script>/i);

    const ldMatch = html.match(
      /<script\s+type="application\/ld\+json">([\s\S]*?)<\/script>/i,
    );
    expect(ldMatch).toBeTruthy();
    const ldJson = JSON.parse(ldMatch![1]) as Record<string, unknown>;
    expect(ldJson["@type"]).toBe("WebApplication");

    expect(robots).toMatch(/Sitemap:\s*https:\/\//i);
    expect(sitemap).toMatch(/<urlset\s+xmlns="http:\/\/www\.sitemaps\.org\/schemas\/sitemap\/0\.9">/i);
  });
});
