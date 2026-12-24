import { useCallback, useEffect, useState } from "react";
import * as m from "motion/react-m";
import { ArrowRight, Moon, Sun } from "lucide-react";
import { ErrorBoundary } from "@/components/ErrorBoundary";
import { Header } from "@/components/Header";
import { EmptyState, OfflineBanner } from "@/components/States";
import { LandingView } from "@/components/landing/LandingView";
import { BatchWorkspace } from "@/components/batch/BatchWorkspace";
import { TriageWorkspace } from "@/components/triage/TriageWorkspace";
import { getApiMode, getHealthz } from "@/lib/api";
import { applyTheme, readInitialTheme, type ThemeMode } from "@/lib/theme";
import type { HealthzResponse } from "@/lib/types";

export type TabId = "overview" | "triage" | "batch" | "evidence";

const TABS: { id: TabId; label: string; issueRef: string; description: string }[] = [
  {
    id: "overview",
    label: "Overview",
    issueRef: "Issue #33",
    description:
      "Architecture overview and live contract specifications for the 3-gate BANKING77 routing engine.",
  },
  {
    id: "triage",
    label: "Triage",
    issueRef: "Issue #16",
    description:
      "Single-message routing view with verdict strip, Top-3 probabilities, signal chips, reason codes, baseline toggle, and Confirm/Override feedback.",
  },
  {
    id: "batch",
    label: "Batch",
    issueRef: "Issue #17",
    description:
      "CSV/TSV and JSON batch intake with column alias mapping, chunked routing requests, summary distributions, and formula-safe export.",
  },
  {
    id: "evidence",
    label: "Evidence & Scale",
    issueRef: "Issue #18",
    description:
      "Lazy-loaded evaluation console reading JSON reports for fine-tuning evidence, calibration, Policy Workbench, failure gallery, k6 results, and volume projections.",
  },
];

function parseHashTab(hash: string): TabId | null {
  const normalized = hash.replace(/^#\/?/, "").toLowerCase();
  if (normalized === "" || normalized === "overview") return "overview";
  if (normalized === "triage") return "triage";
  if (normalized === "batch") return "batch";
  if (normalized === "evidence") return "evidence";
  return null;
}

export function App() {
  const apiMode = getApiMode();
  const [activeTab, setActiveTab] = useState<TabId>(
    () => parseHashTab(window.location.hash) ?? "overview",
  );
  const [health, setHealth] = useState<HealthzResponse | null>(null);
  const [healthStatus, setHealthStatus] = useState<"loading" | "ok" | "offline">(
    "loading",
  );
  const [theme, setTheme] = useState<ThemeMode>(() => readInitialTheme());

  const toggleTheme = () => {
    const next: ThemeMode = theme === "dark" ? "light" : "dark";
    setTheme(next);
    applyTheme(next);
  };

  const checkHealth = useCallback(async (signal?: AbortSignal) => {
    setHealthStatus("loading");
    try {
      const data = await getHealthz({ signal });
      setHealth(data);
      setHealthStatus("ok");
    } catch (err) {
      if (err instanceof DOMException && err.name === "AbortError") return;
      setHealth(null);
      setHealthStatus("offline");
    }
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    void checkHealth(controller.signal);
    return () => controller.abort();
  }, [checkHealth]);

  useEffect(() => {
    const onHashChange = () => {
      const next = parseHashTab(window.location.hash);
      if (next !== null) setActiveTab(next);
    };
    window.addEventListener("hashchange", onHashChange);
    return () => window.removeEventListener("hashchange", onHashChange);
  }, []);

  const selectTab = (tabId: TabId) => {
    setActiveTab(tabId);
    window.location.hash = `#${tabId}`;
  };

  const handleTabKeyDown = (
    event: React.KeyboardEvent<HTMLButtonElement>,
    index: number,
  ) => {
    let targetIndex: number | null = null;
    if (event.key === "ArrowRight") {
      targetIndex = (index + 1) % TABS.length;
    } else if (event.key === "ArrowLeft") {
      targetIndex = (index - 1 + TABS.length) % TABS.length;
    } else if (event.key === "Home") {
      targetIndex = 0;
    } else if (event.key === "End") {
      targetIndex = TABS.length - 1;
    }
    if (targetIndex === null) return;
    event.preventDefault();
    const targetTab = TABS[targetIndex];
    selectTab(targetTab.id);
    document.getElementById(`tab-${targetTab.id}`)?.focus();
  };

  const currentTab = TABS.find((t) => t.id === activeTab) ?? TABS[0];
  const isLanding = activeTab === "overview";

  if (isLanding) {
    return (
      <div className="flex min-h-svh w-full flex-col bg-[var(--bg-canvas)] text-[var(--ink-primary)]">
        <a href="#main-content" className="skip-link">
          Skip to main content
        </a>

        <header className="sticky top-0 z-50 h-[56px] w-full border-b border-[var(--border-hairline)] bg-[var(--bg-surface)]/92 backdrop-blur-sm">
          <div className="mx-auto flex h-full w-full max-w-[1360px] items-center justify-between gap-3 px-4 sm:px-6">
            <div className="flex items-center gap-2.5">
              <button
                type="button"
                onClick={() => window.scrollTo({ top: 0, behavior: "smooth" })}
                className="min-h-[44px] cursor-pointer text-base font-semibold tracking-tight text-[var(--ink-primary)] hover:opacity-80"
              >
                IntentFit
              </button>
              {apiMode === "mock" ? (
                <span
                  data-testid="landing-mock-indicator"
                  className="inline-flex items-center gap-1.5 rounded-[var(--radius-xs)] border border-[var(--verdict-assist-border)] bg-[var(--verdict-assist-bg)] px-2 py-0.5 font-mono-code text-[10px] font-medium text-[var(--verdict-assist-fg)]"
                  title="Running with illustrative mock contract data"
                >
                  <span
                    aria-hidden="true"
                    className="h-1.5 w-1.5 rounded-full bg-[var(--verdict-assist-border)]"
                  />
                  Mock
                </span>
              ) : null}
            </div>

            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={() => selectTab("triage")}
                className="inline-flex min-h-[44px] cursor-pointer items-center gap-1.5 rounded-[var(--radius-sm)] border border-[var(--bg-inverse)] bg-[var(--bg-inverse)] px-3.5 text-sm font-medium text-[var(--ink-inverse)] hover:opacity-90"
              >
                <span>Let&apos;s Start</span>
                <ArrowRight className="h-4 w-4 shrink-0" aria-hidden="true" />
              </button>

              <button
                type="button"
                onClick={toggleTheme}
                aria-label={
                  theme === "dark" ? "Switch to light mode" : "Switch to dark mode"
                }
                aria-pressed={theme === "dark"}
                className="inline-flex h-[44px] w-[44px] cursor-pointer items-center justify-center rounded-[var(--radius-sm)] border border-[var(--border-control)] bg-[var(--bg-surface)] text-[var(--ink-primary)] hover:bg-[var(--bg-subtle)]"
              >
                {theme === "dark" ? (
                  <Sun className="h-4 w-4" aria-hidden="true" />
                ) : (
                  <Moon className="h-4 w-4" aria-hidden="true" />
                )}
              </button>
            </div>
          </div>
        </header>

        <div aria-live="polite" className="sr-only">
          Active view: Overview
        </div>

        <main id="main-content" tabIndex={-1} className="w-full flex-1">
          <ErrorBoundary key="overview" scope="Overview">
            <LandingView onNavigate={(tab) => selectTab(tab)} />
          </ErrorBoundary>
        </main>

        <footer className="w-full border-t border-[var(--border-hairline)] bg-[var(--bg-surface)] pb-14 lg:pb-0">
          <div className="mx-auto flex w-full max-w-[1360px] flex-wrap items-center justify-between gap-2 px-4 py-3 text-xs text-[var(--ink-muted)] sm:px-6">
            <span>IntentFit · BANKING77 uncertainty-aware routing prototype</span>
            <span className="font-mono-code">
              {`mode=${apiMode} · contract=${health?.contract_version ?? "—"}`}
            </span>
          </div>
        </footer>
      </div>
    );
  }

  return (
    <div className="flex min-h-screen flex-col bg-[var(--bg-canvas)] text-[var(--ink-primary)]">
      <a href="#main-content" className="skip-link">
        Skip to main content
      </a>

      <Header
        apiMode={apiMode}
        health={health}
        healthStatus={healthStatus}
        onNavigateHome={() => selectTab("overview")}
      />

      {healthStatus === "offline" ? (
        <OfflineBanner
          message={
            apiMode === "mock"
              ? "Mock contract files are missing from public/contracts/ (run npm run sync:contracts)."
              : "Backend API is unreachable. Verify the server URL and CORS settings."
          }
          onRetry={() => void checkHealth()}
        />
      ) : null}

      <nav
        aria-label="Primary views"
        className="border-b border-[var(--border-hairline)] bg-[var(--bg-surface)]"
      >
        <div
          role="tablist"
          aria-label="Console tabs"
          className="mx-auto flex max-w-[1360px] items-stretch overflow-x-auto px-4 sm:px-6"
        >
          {TABS.map((tab, index) => {
            const isActive = tab.id === activeTab;
            return (
              <button
                key={tab.id}
                role="tab"
                type="button"
                id={`tab-${tab.id}`}
                tabIndex={isActive ? 0 : -1}
                aria-selected={isActive}
                aria-controls={`panel-${tab.id}`}
                onClick={() => selectTab(tab.id)}
                onKeyDown={(event) => handleTabKeyDown(event, index)}
                className={[
                  "relative min-h-[44px] px-4 text-sm font-medium cursor-pointer whitespace-nowrap",
                  isActive
                    ? "text-[var(--ink-primary)]"
                    : "text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]",
                ].join(" ")}
              >
                {tab.label}
                {isActive ? (
                  <m.span
                    layoutId="console-tab-rule"
                    aria-hidden="true"
                    transition={{
                      type: "spring",
                      stiffness: 480,
                      damping: 38,
                      mass: 0.8,
                    }}
                    className="absolute inset-x-0 bottom-0 h-[2px] bg-[var(--ink-primary)]"
                  />
                ) : null}
              </button>
            );
          })}
        </div>
      </nav>

      <div aria-live="polite" className="sr-only">
        {`Active view: ${currentTab.label}`}
      </div>

      <main
        id="main-content"
        tabIndex={-1}
        className="mx-auto w-full max-w-[1360px] flex-1 px-4 py-5 sm:px-6"
      >
        <ErrorBoundary key={currentTab.id} scope={currentTab.label}>
          <section
            role="tabpanel"
            id={`panel-${currentTab.id}`}
            aria-labelledby={`tab-${currentTab.id}`}
            className="flex flex-col gap-4"
          >
            {activeTab === "triage" ? (
              <TriageWorkspace />
            ) : activeTab === "batch" ? (
              <BatchWorkspace />
            ) : (
              <>
                <h1 className="text-xl font-semibold tracking-tight text-[var(--ink-primary)]">
                  {currentTab.label}
                </h1>
                <EmptyState
                  title={`Scheduled for ${currentTab.issueRef}`}
                  description={currentTab.description}
                />
              </>
            )}
          </section>
        </ErrorBoundary>
      </main>

      <footer className="border-t border-[var(--border-hairline)] bg-[var(--bg-surface)]">
        <div className="mx-auto flex max-w-[1360px] flex-wrap items-center justify-between gap-2 px-4 py-3 text-xs text-[var(--ink-muted)] sm:px-6">
          <span>IntentFit · BANKING77 77-intent routing prototype</span>
          <span className="font-mono-code">
            mode={apiMode} · contract={health?.contract_version ?? "—"}
          </span>
        </div>
      </footer>
    </div>
  );
}

export default App;
