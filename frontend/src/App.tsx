import { useCallback, useEffect, useState } from "react";
import { Header } from "@/components/Header";
import { EmptyState, OfflineBanner } from "@/components/States";
import { getApiMode, getHealthz } from "@/lib/api";
import type { HealthzResponse } from "@/lib/types";

export type TabId = "triage" | "batch" | "evidence";

const TABS: { id: TabId; label: string; issueRef: string; description: string }[] = [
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
  if (normalized === "triage") return "triage";
  if (normalized === "batch") return "batch";
  if (normalized === "evidence") return "evidence";
  return null;
}

export function App() {
  const apiMode = getApiMode();
  const [activeTab, setActiveTab] = useState<TabId>(
    () => parseHashTab(window.location.hash) ?? "triage",
  );
  const [health, setHealth] = useState<HealthzResponse | null>(null);
  const [healthStatus, setHealthStatus] = useState<"loading" | "ok" | "offline">(
    "loading",
  );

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

  return (
    <div className="flex min-h-screen flex-col bg-[var(--surface-canvas)] text-[var(--ink-primary)]">
      <a href="#main-content" className="skip-link">
        Skip to main content
      </a>

      <Header apiMode={apiMode} health={health} healthStatus={healthStatus} />

      {healthStatus === "offline" ? (
        <OfflineBanner
          message={
            apiMode === "mock"
              ? "Mock contract files are not synced yet (awaiting #1)."
              : "Backend API is unreachable. Verify the server URL and CORS settings."
          }
          onRetry={() => void checkHealth()}
        />
      ) : null}

      <nav
        aria-label="Primary views"
        className="border-b border-[var(--border-hairline)] bg-[var(--surface-panel)]"
      >
        <div
          role="tablist"
          aria-label="Console tabs"
          className="mx-auto flex max-w-6xl items-stretch px-4 sm:px-6"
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
                  "min-h-[44px] border-b-2 px-4 text-sm font-medium transition-colors cursor-pointer whitespace-nowrap",
                  isActive
                    ? "border-[var(--ink-primary)] text-[var(--ink-primary)]"
                    : "border-transparent text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]",
                ].join(" ")}
              >
                {tab.label}
              </button>
            );
          })}
        </div>
      </nav>

      <main
        id="main-content"
        tabIndex={-1}
        className="mx-auto w-full max-w-6xl flex-1 px-4 py-8 sm:px-6"
      >
        <section
          role="tabpanel"
          id={`panel-${currentTab.id}`}
          aria-labelledby={`tab-${currentTab.id}`}
          className="flex flex-col gap-4"
        >
          <h2 className="text-base font-semibold tracking-tight text-[var(--ink-primary)]">
            {currentTab.label}
          </h2>
          <EmptyState
            title={`Scheduled for ${currentTab.issueRef}`}
            description={currentTab.description}
          />
        </section>
      </main>

      <footer className="border-t border-[var(--border-hairline)] bg-[var(--surface-panel)]">
        <div className="mx-auto flex max-w-6xl flex-wrap items-center justify-between gap-2 px-4 py-3 text-xs text-[var(--ink-muted)] sm:px-6">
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
