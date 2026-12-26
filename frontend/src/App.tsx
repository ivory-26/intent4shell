import { useCallback, useEffect, useState } from "react";
import { useReducedMotion } from "motion/react";
import { ArrowRight, Moon, Sun } from "lucide-react";
import { ConsoleShell, type ConsoleTabDef } from "@/components/ConsoleShell";
import { ErrorBoundary } from "@/components/ErrorBoundary";
import { LandingView } from "@/components/landing/LandingView";
import { getApiMode, getHealthz } from "@/lib/api";
import { TriageSessionProvider } from "@/lib/triageSessionContext";
import { applyTheme, readInitialTheme, type ThemeMode } from "@/lib/theme";
import type { HealthzResponse } from "@/lib/types";

export type TabId = "overview" | "chat" | "triage" | "batch" | "evidence";

const TABS: ConsoleTabDef[] = [
  {
    id: "chat",
    label: "Chat",
    issueRef: "Chat",
    description: "Standalone customer-facing banking support chat.",
  },
  {
    id: "triage",
    label: "Triage",
    issueRef: "Issue #16",
    description:
      "Single-message routing inspector with verdict strip, signal rails, baseline toggle, and Confirm/Override feedback.",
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
  if (normalized === "chat") return "chat";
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
  const [healthStatus, setHealthStatus] = useState<"loading" | "ok" | "offline">("loading");
  const [theme, setTheme] = useState<ThemeMode>(() => readInitialTheme());
  const reducedMotion = Boolean(useReducedMotion());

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

  const handleTabKeyDown = (event: React.KeyboardEvent<HTMLButtonElement>, index: number) => {
    let targetIndex: number | null = null;
    if (event.key === "ArrowRight") targetIndex = (index + 1) % TABS.length;
    else if (event.key === "ArrowLeft") targetIndex = (index - 1 + TABS.length) % TABS.length;
    else if (event.key === "Home") targetIndex = 0;
    else if (event.key === "End") targetIndex = TABS.length - 1;
    if (targetIndex === null) return;
    event.preventDefault();
    const targetTab = TABS[targetIndex];
    selectTab(targetTab.id);
    document.getElementById(`tab-${targetTab.id}`)?.focus();
  };

  const currentTab = TABS.find((t) => t.id === activeTab) ?? TABS[0];

  if (activeTab === "overview") {
    return (
      <div className="flex min-h-svh w-full flex-col bg-[var(--bg-canvas)] text-[var(--ink-primary)]">
        <a href="#main-content" className="skip-link">
          Skip to main content
        </a>

        <header className="sticky top-0 z-50 h-[56px] w-full border-b border-[var(--border-hairline)] bg-[var(--bg-canvas)]/90 backdrop-blur-sm">
          <div className="flex h-full w-full items-center justify-between gap-2 px-4 sm:px-8">
            <div className="flex min-w-0 items-center gap-2">
              <button
                type="button"
                onClick={() => {
                  const prefersReduced =
                    reducedMotion ||
                    (typeof window !== "undefined" &&
                      window.matchMedia?.("(prefers-reduced-motion: reduce)").matches);
                  window.scrollTo({ top: 0, behavior: prefersReduced ? "auto" : "smooth" });
                }}
                className="min-h-[44px] cursor-pointer font-mono-code text-xs font-semibold tracking-tight text-[var(--ink-primary)] hover:opacity-80 sm:text-sm"
              >
                IntentFit
              </button>
              {import.meta.env.VITE_API_MODE !== "live" && apiMode === "mock" ? (
                <span
                  data-testid="landing-mock-indicator"
                  title="Mock mode — illustrative data"
                  aria-label="Mock mode — illustrative data"
                  className="inline-flex shrink-0 items-center gap-1 font-mono-code text-[10px] font-medium uppercase tracking-wider text-[var(--ink-muted)]"
                >
                  <span
                    aria-hidden="true"
                    className="h-1.5 w-1.5 rounded-full bg-[var(--verdict-assist-border)]"
                  />
                  Mock
                </span>
              ) : null}
            </div>

            <div className="inline-flex items-stretch gap-0">
              <a
                href="#chat"
                onClick={(event) => {
                  event.preventDefault();
                  selectTab("chat");
                }}
                className="inline-flex min-h-[44px] items-center gap-2 whitespace-nowrap rounded-none border border-[var(--ink-primary)] bg-transparent px-3 text-sm font-medium text-[var(--ink-primary)] transition-colors motion-reduce:transition-none hover:bg-[var(--ink-primary)] hover:text-[var(--bg-canvas)] outline-hidden focus-visible:z-10 focus-visible:ring-2 focus-visible:ring-[var(--ink-primary)] focus-visible:ring-offset-2 focus-visible:ring-offset-[var(--bg-canvas)] sm:px-4"
              >
                <span>Open Console</span>
                <ArrowRight className="h-4 w-4 shrink-0" aria-hidden="true" />
              </a>

              <button
                type="button"
                onClick={toggleTheme}
                aria-label={theme === "dark" ? "Switch to light mode" : "Switch to dark mode"}
                aria-pressed={theme === "dark"}
                className="inline-flex min-h-[44px] min-w-[44px] cursor-pointer items-center justify-center rounded-none border border-l-0 border-[var(--ink-primary)] bg-transparent text-[var(--ink-primary)] transition-colors motion-reduce:transition-none hover:bg-[var(--ink-primary)] hover:text-[var(--bg-canvas)] outline-hidden focus-visible:z-10 focus-visible:ring-2 focus-visible:ring-[var(--ink-primary)] focus-visible:ring-offset-2 focus-visible:ring-offset-[var(--bg-canvas)]"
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
    <TriageSessionProvider activeTab={activeTab}>
      <ConsoleShell
        tabs={TABS}
        apiMode={apiMode}
        activeTab={activeTab}
        currentTab={currentTab}
        health={health}
        healthStatus={healthStatus}
        theme={theme}
        onToggleTheme={toggleTheme}
        onSelectTab={selectTab}
        onTabKeyDown={handleTabKeyDown}
        onRetryHealth={() => void checkHealth()}
      />
    </TriageSessionProvider>
  );
}

export default App;
