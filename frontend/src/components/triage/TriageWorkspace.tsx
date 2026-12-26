import { X } from "lucide-react";
import { TriageInspectorPanel } from "@/components/triage/TriageInspectorPanel";
import type { FeedbackState } from "@/components/triage/triageChat.types";
import { useTriageSession } from "@/lib/triageSessionContext";
import { cn } from "@/lib/utils";

export type { FeedbackState };

// Static Tailwind v4 lookup keeps toast verdict styling intact during CSS extraction.
const TOAST_TONE_CLASS = {
  error:
    "border-[var(--verdict-escalate-border)] bg-[var(--verdict-escalate-bg)] text-[var(--verdict-escalate-fg)]",
  saved:
    "border-[var(--verdict-auto-border)] bg-[var(--verdict-auto-bg)] text-[var(--verdict-auto-fg)]",
} as const;

export interface TriageWorkspaceProps {
  /** Navigates back to the standalone Banking Support Chat tab (`#chat`). */
  onGoToChat: () => void;
}

/**
 * Full-width standalone Triage tab consuming shared session state populated by Chat.
 */
export function TriageWorkspace({ onGoToChat }: TriageWorkspaceProps) {
  const session = useTriageSession();

  return (
    <div className="flex w-full min-w-0 flex-col gap-3">
      <TriageInspectorPanel
        turns={session.turns}
        selectedTurn={session.selectedTurn}
        isLatestTurn={session.isLatestTurn}
        runMode={session.runMode}
        compareLoading={session.compareLoading}
        policy={session.policy}
        queueMap={session.queueMap}
        intentLabels={session.intentLabels}
        labelMapError={session.labelMapError}
        feedback={session.activeFeedback}
        feedbackStats={session.feedbackStats}
        onSelectTurn={session.selectTurn}
        onModeChange={session.changeMode}
        onRetryTurn={session.retryTurn}
        onRetryCompare={session.retryCompare}
        onConfirm={() => void session.confirmSelectedTurn()}
        onOverride={(intent, note) => void session.overrideSelectedTurn(intent, note)}
        onGoToChat={onGoToChat}
        onRunPreset={(text) => session.sendCustomerMessage(text)}
      />

      {session.toast ? (
        <div
          role={session.toast.state.status === "error" ? "alert" : "status"}
          aria-live="polite"
          className={cn(
            "fixed right-4 bottom-4 z-50 flex max-w-sm items-center gap-2 rounded-[2px] border px-3 py-2 font-mono-code text-xs font-medium",
            TOAST_TONE_CLASS[session.toast.state.status === "error" ? "error" : "saved"],
          )}
        >
          <span>
            {session.toast.state.message ??
              (session.toast.state.status === "error"
                ? "Feedback submission failed"
                : "Feedback recorded")}
          </span>
          <button
            type="button"
            aria-label="Dismiss notification"
            onClick={session.dismissToast}
            className="inline-flex h-6 w-6 shrink-0 cursor-pointer items-center justify-center hover:opacity-75"
          >
            <X className="h-3.5 w-3.5" aria-hidden="true" />
          </button>
        </div>
      ) : null}
    </div>
  );
}
