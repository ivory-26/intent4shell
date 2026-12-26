import { Suspense, lazy } from "react";
import * as m from "motion/react-m";
import { ErrorBoundary } from "@/components/ErrorBoundary";
import { Header } from "@/components/Header";
import { OfflineBanner } from "@/components/States";
import { BatchWorkspace } from "@/components/batch/BatchWorkspace";
import { ChatWorkspace } from "@/components/chat/ChatWorkspace";
import { TriageWorkspace } from "@/components/triage/TriageWorkspace";
import { useTriageSession } from "@/lib/triageSessionContext";
import type { ThemeMode } from "@/lib/theme";
import type { HealthzResponse } from "@/lib/types";

const EvidenceWorkspace = lazy(() =>
  import("@/components/evidence/EvidenceWorkspace").then((mod) => ({
    default: mod.EvidenceWorkspace,
  })),
);

export interface ConsoleTabDef {
  id: "chat" | "triage" | "batch" | "evidence";
  label: string;
  issueRef: string;
  description: string;
}

export interface ConsoleShellProps {
  tabs: readonly ConsoleTabDef[];
  apiMode: "mock" | "live";
  activeTab: "overview" | ConsoleTabDef["id"];
  currentTab: ConsoleTabDef;
  health: HealthzResponse | null;
  healthStatus: "loading" | "ok" | "offline";
  theme: ThemeMode;
  onToggleTheme: () => void;
  onSelectTab: (tabId: "overview" | ConsoleTabDef["id"]) => void;
  onTabKeyDown: (event: React.KeyboardEvent<HTMLButtonElement>, index: number) => void;
  onRetryHealth: () => void;
}

/**
 * Console application shell hosting the top tablist (`Chat | Triage | Batch | Evidence & Scale`),
 * unseen Triage badge driven by `TriageSessionContext`, lazy Evidence view, and provenance footer.
 */
export function ConsoleShell({
  tabs,
  apiMode,
  activeTab,
  currentTab,
  health,
  healthStatus,
  theme,
  onToggleTheme,
  onSelectTab,
  onTabKeyDown,
  onRetryHealth,
}: ConsoleShellProps) {
  const { unseenTriageCount } = useTriageSession();

  const isChat = activeTab === "chat";

  return (
    <div className="flex min-h-screen flex-col bg-[var(--bg-canvas)] text-[var(--ink-primary)]">
      <a href="#main-content" className="skip-link">
        Skip to main content
      </a>

      <Header
        apiMode={apiMode}
        health={health}
        healthStatus={healthStatus}
        theme={theme}
        onToggleTheme={onToggleTheme}
        onNavigateHome={() => onSelectTab("overview")}
        hideMockBanner={isChat}
      />

      {healthStatus === "offline" ? (
        <OfflineBanner
          message={
            apiMode === "mock"
              ? "Mock contract files are missing from public/contracts/ (run npm run sync:contracts)."
              : "Backend API is unreachable. Verify the server URL and CORS settings."
          }
          onRetry={onRetryHealth}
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
          {tabs.map((tab, index) => {
            const isActive = tab.id === activeTab;
            const showUnread = tab.id === "triage" && unseenTriageCount > 0 && !isActive;
            return (
              <button
                key={tab.id}
                role="tab"
                type="button"
                id={`tab-${tab.id}`}
                tabIndex={isActive ? 0 : -1}
                aria-selected={isActive}
                aria-controls={`panel-${tab.id}`}
                onClick={() => onSelectTab(tab.id)}
                onKeyDown={(event) => onTabKeyDown(event, index)}
                className={[
                  "relative inline-flex min-h-[44px] items-center gap-1.5 px-4 text-sm font-medium cursor-pointer whitespace-nowrap",
                  isActive
                    ? "text-[var(--ink-primary)]"
                    : "text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]",
                ].join(" ")}
              >
                <span>{tab.label}</span>
                {showUnread ? (
                  <span
                    data-testid="triage-unread-badge"
                    className="rounded-[2px] border border-[var(--verdict-auto-border)] bg-[var(--verdict-auto-bg)] px-1.5 py-0.5 font-mono-code text-[10px] leading-none font-medium tabular-nums text-[var(--verdict-auto-fg)]"
                  >
                    {`(${unseenTriageCount})`}
                  </span>
                ) : null}
                {isActive ? (
                  <m.span
                    layoutId="console-tab-rule"
                    aria-hidden="true"
                    transition={{ type: "spring", stiffness: 480, damping: 38, mass: 0.8 }}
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
        className={
          isChat
            ? "mx-auto flex w-full max-w-[1360px] flex-1 flex-col px-4 py-4 sm:px-6"
            : "mx-auto w-full max-w-[1360px] flex-1 px-4 py-5 sm:px-6"
        }
      >
        <ErrorBoundary key={currentTab.id} scope={currentTab.label}>
          <section
            role="tabpanel"
            id={`panel-${currentTab.id}`}
            aria-labelledby={`tab-${currentTab.id}`}
            className={isChat ? "flex flex-1 flex-col" : "flex flex-col gap-4"}
          >
            {activeTab === "chat" ? (
              <ChatWorkspace />
            ) : activeTab === "triage" ? (
              <TriageWorkspace onGoToChat={() => onSelectTab("chat")} />
            ) : activeTab === "batch" ? (
              <BatchWorkspace />
            ) : (
              <Suspense
                fallback={
                  <div className="border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-6 text-xs text-[var(--ink-secondary)]">
                    Loading Evidence &amp; Scale…
                  </div>
                }
              >
                <EvidenceWorkspace />
              </Suspense>
            )}
          </section>
        </ErrorBoundary>
      </main>

      {/* Omit operator demo/mock provenance footer on the standalone customer Chat tab. */}
      {!isChat ? (
        <footer className="border-t border-[var(--border-hairline)] bg-[var(--bg-surface)]">
          <div className="mx-auto flex max-w-[1360px] flex-wrap items-center justify-between gap-x-4 gap-y-2 px-4 py-3 text-xs text-[var(--ink-muted)] sm:px-6">
            <span>Demo only — do not paste real personal data.</span>
            <div className="flex flex-wrap items-center gap-x-4 gap-y-1">
              <span>
                {apiMode === "mock"
                  ? "Mock (Illustrative)"
                  : healthStatus === "ok" && health?.status === "degraded"
                    ? "API degraded"
                    : healthStatus === "ok"
                      ? `API ${health?.status ?? "ok"}`
                      : healthStatus === "offline"
                        ? "API unavailable"
                        : "Checking API"}
              </span>
              <dl className="flex items-center gap-3">
                <div className="flex items-center gap-1">
                  <dt>Commit</dt>
                  <dd className="font-mono-code text-[var(--ink-secondary)]">
                    {health?.commit_sha ? health.commit_sha.slice(0, 10) : "—"}
                  </dd>
                </div>
                <div className="flex items-center gap-1">
                  <dt>Artifact</dt>
                  <dd className="font-mono-code text-[var(--ink-secondary)]">
                    {health?.artifact_sha256 ? health.artifact_sha256.slice(0, 10) : "—"}
                  </dd>
                </div>
              </dl>
              <span className="font-mono-code">
                {`mode=${apiMode} · contract=${health?.contract_version ?? "—"}`}
              </span>
            </div>
          </div>
        </footer>
      ) : null}
    </div>
  );
}
