import { X } from "lucide-react";
import { CustomerChatPanel } from "@/components/triage/CustomerChatPanel";
import { TriageInspectorPanel } from "@/components/triage/TriageInspectorPanel";
import type { FeedbackState } from "@/components/triage/triageChat.types";
import { useTriageChat } from "@/components/triage/useTriageChat";
import { TRIAGE_PRESETS } from "@/lib/triagePresets";
import { cn } from "@/lib/utils";

export type { FeedbackState };

// Match frozen contract max length for /v1/route and /v1/compare message bodies.
const MAX_TEXT_LEN = 2000;

// Static Tailwind v4 lookup keeps toast verdict styling intact during CSS extraction.
const TOAST_TONE_CLASS = {
  error:
    "border-[var(--verdict-escalate-border)] bg-[var(--verdict-escalate-bg)] text-[var(--verdict-escalate-fg)]",
  saved:
    "border-[var(--verdict-auto-border)] bg-[var(--verdict-auto-bg)] text-[var(--verdict-auto-fg)]",
} as const;

/**
 * Split-screen Triage workspace pairing the customer-facing support chat (left)
 * with the operator IntentFit Triage Inspector (right).
 */
export function TriageWorkspace() {
  const chat = useTriageChat();

  return (
    <div className="grid grid-cols-1 gap-5 lg:grid-cols-[minmax(360px,440px)_minmax(0,1fr)] lg:items-start">
      <CustomerChatPanel
        turns={chat.turns}
        selectedTurnId={chat.selectedTurn?.id ?? null}
        draftText={chat.draftText}
        maxTextLen={MAX_TEXT_LEN}
        isSending={chat.isSending}
        presets={TRIAGE_PRESETS}
        activePresetId={chat.activePresetId}
        onDraftChange={(val) => {
          chat.setDraftText(val);
          chat.setActivePresetId(null);
        }}
        onSendMessage={(msg) => chat.sendCustomerMessage(msg, null)}
        onSelectPreset={chat.handleSelectPreset}
        onSelectTurn={chat.handleSelectTurn}
        onRetryTurn={chat.handleRetryTurn}
        onResetChat={chat.handleResetChat}
      />

      <TriageInspectorPanel
        selectedTurn={chat.selectedTurn}
        isLatestTurn={chat.isLatestTurn}
        runMode={chat.runMode}
        compareLoading={chat.compareLoading}
        policy={chat.policy}
        queueMap={chat.queueMap}
        intentLabels={chat.intentLabels}
        labelMapError={chat.labelMapError}
        feedback={chat.activeFeedback}
        feedbackStats={chat.feedbackStats}
        onModeChange={chat.handleModeChange}
        onRetryTurn={chat.handleRetryTurn}
        onRetryCompare={chat.handleRetryCompare}
        onConfirm={() => void chat.handleConfirm()}
        onOverride={(intent, note) => void chat.handleOverride(intent, note)}
      />

      {chat.toast ? (
        <div
          role={chat.toast.state.status === "error" ? "alert" : "status"}
          aria-live="polite"
          className={cn(
            "fixed right-4 bottom-4 z-50 flex max-w-sm items-center gap-2 rounded-[2px] border px-3 py-2 font-mono-code text-xs font-medium",
            TOAST_TONE_CLASS[chat.toast.state.status === "error" ? "error" : "saved"],
          )}
        >
          <span>
            {chat.toast.state.message ??
              (chat.toast.state.status === "error"
                ? "Feedback submission failed"
                : "Feedback recorded")}
          </span>
          <button
            type="button"
            aria-label="Dismiss notification"
            onClick={chat.dismissToast}
            className="inline-flex h-6 w-6 shrink-0 cursor-pointer items-center justify-center hover:opacity-75"
          >
            <X className="h-3.5 w-3.5" aria-hidden="true" />
          </button>
        </div>
      ) : null}
    </div>
  );
}
