import { AlertTriangle, CheckCircle2, Info, XCircle } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import type { ApiMode } from "@/lib/api";
import type { HealthzResponse } from "@/lib/types";

export interface HeaderProps {
  apiMode: ApiMode;
  health: HealthzResponse | null;
  healthStatus: "loading" | "ok" | "offline";
}

function shortSha(value?: string | null): string {
  if (!value) return "—";
  return value.length > 10 ? value.slice(0, 10) : value;
}

export function Header({ apiMode, health, healthStatus }: HeaderProps) {
  const isMock = apiMode === "mock";
  const isDegraded = healthStatus === "ok" && health?.status === "degraded";

  return (
    <header className="border-b border-[var(--border-hairline)] bg-[var(--surface-panel)]">
      {isMock ? (
        <div
          role="status"
          className="flex items-center justify-center gap-2 border-b border-[var(--verdict-assist-border)] bg-[var(--verdict-assist-bg)] px-4 py-1.5 text-xs font-medium text-[var(--verdict-assist-fg)]"
        >
          <AlertTriangle className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
          <span>Mock mode (illustrative data) — live API calls are disabled.</span>
        </div>
      ) : null}

      <div className="mx-auto flex max-w-6xl flex-wrap items-center justify-between gap-4 px-4 py-4 sm:px-6">
        <div className="flex flex-col gap-0.5">
          <h1 className="text-lg font-semibold tracking-tight text-[var(--ink-primary)]">
            IntentFit
          </h1>
          <p className="text-xs text-[var(--ink-secondary)]">
            Uncertainty-aware fintech support routing console
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-3">
          {isMock ? (
            <Badge variant="assist">
              <AlertTriangle className="h-3.5 w-3.5" aria-hidden="true" />
              <span>Mock (Illustrative)</span>
            </Badge>
          ) : isDegraded ? (
            <Badge variant="assist">
              <AlertTriangle className="h-3.5 w-3.5" aria-hidden="true" />
              <span>API degraded</span>
            </Badge>
          ) : healthStatus === "ok" ? (
            <Badge variant="auto">
              <CheckCircle2 className="h-3.5 w-3.5" aria-hidden="true" />
              <span>API {health?.status ?? "ok"}</span>
            </Badge>
          ) : healthStatus === "offline" ? (
            <Badge variant="escalate">
              <XCircle className="h-3.5 w-3.5" aria-hidden="true" />
              <span>API unavailable</span>
            </Badge>
          ) : (
            <Badge variant="neutral">
              <Info className="h-3.5 w-3.5" aria-hidden="true" />
              <span>Checking API</span>
            </Badge>
          )}

          <dl className="flex items-center gap-4 text-xs text-[var(--ink-secondary)]">
            <div className="flex items-center gap-1.5">
              <dt className="text-[var(--ink-muted)]">Commit</dt>
              <dd className="font-mono-code text-[var(--ink-primary)]">
                {shortSha(health?.commit_sha)}
              </dd>
            </div>
            <div className="flex items-center gap-1.5">
              <dt className="text-[var(--ink-muted)]">Artifact</dt>
              <dd className="font-mono-code text-[var(--ink-primary)]">
                {shortSha(health?.artifact_sha256)}
              </dd>
            </div>
          </dl>
        </div>
      </div>

      <div className="border-t border-[var(--border-hairline)] bg-[var(--surface-muted)]">
        <div className="mx-auto flex max-w-6xl items-center gap-2 px-4 py-1.5 text-xs text-[var(--ink-secondary)] sm:px-6">
          <Info className="h-3.5 w-3.5 shrink-0 text-[var(--ink-muted)]" aria-hidden="true" />
          <span>Demo only — do not paste real personal data.</span>
        </div>
      </div>
    </header>
  );
}
