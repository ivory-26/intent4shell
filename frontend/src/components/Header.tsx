import { useState } from "react";
import { AlertTriangle, Moon, Sun } from "lucide-react";
import type { ApiMode } from "@/lib/api";
import { applyTheme, readInitialTheme, type ThemeMode } from "@/lib/theme";
import type { HealthzResponse } from "@/lib/types";

export interface HeaderProps {
  apiMode: ApiMode;
  health: HealthzResponse | null;
  healthStatus: "loading" | "ok" | "offline";
  onNavigateHome?: () => void;
}

export function Header({
  apiMode,
  onNavigateHome,
}: HeaderProps) {
  const [theme, setTheme] = useState<ThemeMode>(() => readInitialTheme());
  const isMock = apiMode === "mock";

  const toggleTheme = () => {
    const next: ThemeMode = theme === "dark" ? "light" : "dark";
    setTheme(next);
    applyTheme(next);
  };

  return (
    <header className="border-b border-[var(--border-hairline)] bg-[var(--bg-surface)]">
      {isMock ? (
        <div
          role="status"
          className="flex items-center justify-center gap-2 border-b border-[var(--verdict-assist-border)] bg-[var(--verdict-assist-bg)] px-4 py-1.5 text-xs font-medium text-[var(--verdict-assist-fg)]"
        >
          <AlertTriangle className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
          <span>Mock mode (illustrative data) — live API calls are disabled.</span>
        </div>
      ) : null}

      <div className="mx-auto flex max-w-[1360px] flex-wrap items-center justify-between gap-4 px-4 py-3 sm:px-6">
        <div className="flex flex-col gap-0.5">
          {onNavigateHome ? (
            <button
              type="button"
              onClick={onNavigateHome}
              className="self-start text-base font-semibold tracking-tight text-[var(--ink-primary)] hover:opacity-80 cursor-pointer"
            >
              IntentFit
            </button>
          ) : (
            <span className="text-base font-semibold tracking-tight text-[var(--ink-primary)]">
              IntentFit
            </span>
          )}
          <span className="text-xs text-[var(--ink-secondary)]">
            Uncertainty-aware fintech support routing console
          </span>
        </div>

        <button
          type="button"
          onClick={toggleTheme}
          aria-label={
            theme === "dark" ? "Switch to light mode" : "Switch to dark mode"
          }
          aria-pressed={theme === "dark"}
          className="inline-flex h-[44px] w-[44px] items-center justify-center border border-[var(--border-control)] rounded-[var(--radius-sm)] bg-[var(--bg-surface)] text-[var(--ink-primary)] hover:bg-[var(--bg-subtle)] cursor-pointer"
        >
          {theme === "dark" ? (
            <Sun className="h-4 w-4" aria-hidden="true" />
          ) : (
            <Moon className="h-4 w-4" aria-hidden="true" />
          )}
        </button>
      </div>
    </header>
  );
}
