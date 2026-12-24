import { AlertCircle, Inbox, Loader2, WifiOff } from "lucide-react";
import { Button } from "@/components/ui/button";

export function LoadingState({ label = "Loading..." }: { label?: string }) {
  return (
    <div
      role="status"
      aria-live="polite"
      className="flex items-center gap-2.5 border border-[var(--border-hairline)] bg-[var(--surface-panel)] p-6 text-sm text-[var(--ink-secondary)]"
    >
      <Loader2 className="h-4 w-4 animate-spin shrink-0" aria-hidden="true" />
      <span>{label}</span>
    </div>
  );
}

export function EmptyState({
  title,
  description,
}: {
  title: string;
  description: string;
}) {
  return (
    <div className="flex flex-col items-start gap-2 border border-[var(--border-hairline)] bg-[var(--surface-panel)] p-6">
      <div className="flex items-center gap-2 text-sm font-semibold text-[var(--ink-primary)]">
        <Inbox className="h-4 w-4 text-[var(--ink-muted)]" aria-hidden="true" />
        <span>{title}</span>
      </div>
      <p className="max-w-[68ch] text-sm text-[var(--ink-secondary)]">
        {description}
      </p>
    </div>
  );
}

export function ErrorState({
  title = "Unable to load data",
  message,
  onRetry,
}: {
  title?: string;
  message: string;
  onRetry?: () => void;
}) {
  return (
    <div
      role="alert"
      aria-live="assertive"
      className="flex flex-col items-start gap-3 border border-[var(--verdict-escalate-border)] bg-[var(--verdict-escalate-bg)] p-6"
    >
      <div className="flex items-center gap-2 text-sm font-semibold text-[var(--verdict-escalate-fg)]">
        <AlertCircle className="h-4 w-4 shrink-0" aria-hidden="true" />
        <span>{title}</span>
      </div>
      <p className="max-w-[68ch] text-sm text-[var(--verdict-escalate-fg)]">
        {message}
      </p>
      {onRetry ? (
        <Button variant="outline" onClick={onRetry}>
          Retry
        </Button>
      ) : null}
    </div>
  );
}

export function OfflineBanner({
  message = "API unreachable. Check that the backend service is running.",
  onRetry,
}: {
  message?: string;
  onRetry?: () => void;
}) {
  return (
    <div
      role="alert"
      aria-live="polite"
      className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--verdict-assist-border)] bg-[var(--verdict-assist-bg)] px-4 py-2.5 text-xs text-[var(--verdict-assist-fg)]"
    >
      <div className="flex items-center gap-2">
        <WifiOff className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
        <span className="font-medium">{message}</span>
      </div>
      {onRetry ? (
        <Button variant="outline" size="sm" onClick={onRetry}>
          Check again
        </Button>
      ) : null}
    </div>
  );
}
