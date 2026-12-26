import { useEffect, useRef, useState } from "react";
import {
  AlertCircle,
  ChevronDown,
  ChevronUp,
  Loader2,
  RotateCcw,
  Send,
} from "lucide-react";
import { EditorialButton } from "@/components/console/EditorialButton";
import { formatTurnTimestamp } from "@/components/triage/triageChatReplies";
import type { CustomerChatPanelProps } from "@/components/triage/triageChat.types";
import type { TriagePreset } from "@/lib/triagePresets";
import { cn } from "@/lib/utils";

// Static Tailwind v4 lookup maps keep utility extraction deterministic at build time.
const CUSTOMER_TURN_STATE_CLASS = {
  selected:
    "border-[var(--verdict-auto-border)] bg-[var(--verdict-auto-bg)]/45 text-[var(--ink-primary)]",
  idle: "border-[var(--border-control)] bg-[var(--bg-canvas)] text-[var(--ink-primary)] hover:border-[var(--ink-primary)]",
} as const;

const PRESET_STATE_CLASS = {
  selected: "border-[var(--verdict-auto-border)] bg-[var(--verdict-auto-bg)]/40",
  idle: "border-[var(--border-hairline)] bg-[var(--bg-canvas)] hover:border-[var(--border-control)]",
} as const;

export function CustomerChatPanel({
  turns,
  selectedTurnId,
  draftText,
  maxTextLen,
  isSending,
  presets,
  activePresetId,
  onDraftChange,
  onSendMessage,
  onSelectPreset,
  onSelectTurn,
  onRetryTurn,
  onResetChat,
}: CustomerChatPanelProps) {
  const [scenariosOpen, setScenariosOpen] = useState(false);
  const presetRefs = useRef<(HTMLButtonElement | null)[]>([]);
  const threadEndRef = useRef<HTMLDivElement | null>(null);
  const prevTurnCountRef = useRef(0);

  // Auto-scroll only when a new turn arrives so inspecting older turns never jumps the viewport.
  useEffect(() => {
    if (turns.length > prevTurnCountRef.current) {
      threadEndRef.current?.scrollIntoView?.({ block: "end", behavior: "smooth" });
    }
    prevTurnCountRef.current = turns.length;
  }, [turns.length]);

  const handleSubmit = (e?: React.FormEvent) => {
    e?.preventDefault();
    if (!draftText.trim() || isSending) return;
    setScenariosOpen(false);
    onSendMessage(draftText);
  };

  const handleKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    // Support Cmd/Ctrl+Enter submission while leaving bare Enter for multi-line messages.
    if ((e.metaKey || e.ctrlKey) && e.key === "Enter") {
      e.preventDefault();
      handleSubmit();
    }
  };

  const handlePresetClick = (preset: TriagePreset) => {
    setScenariosOpen(false);
    onSelectPreset(preset);
  };

  const handlePresetKeyDown = (
    e: React.KeyboardEvent<HTMLButtonElement>,
    idx: number,
  ) => {
    let nextIdx: number | null = null;
    if (e.key === "ArrowDown" || e.key === "ArrowRight")
      nextIdx = (idx + 1) % presets.length;
    else if (e.key === "ArrowUp" || e.key === "ArrowLeft")
      nextIdx = (idx - 1 + presets.length) % presets.length;
    else if (e.key === "Home") nextIdx = 0;
    else if (e.key === "End") nextIdx = presets.length - 1;
    if (nextIdx === null) return;
    e.preventDefault();
    handlePresetClick(presets[nextIdx]);
    presetRefs.current[nextIdx]?.focus();
  };

  const renderScenarioList = () => (
    <div
      role="radiogroup"
      aria-label="Guided demo scenarios"
      className="flex flex-col gap-1.5"
    >
      {presets.map((preset, idx) => {
        const selected = activePresetId === preset.id;
        const isTabStop = selected || (activePresetId === null && idx === 0);
        return (
          <button
            key={preset.id}
            ref={(el) => {
              presetRefs.current[idx] = el;
            }}
            type="button"
            role="radio"
            tabIndex={isTabStop ? 0 : -1}
            aria-checked={selected}
            onClick={() => handlePresetClick(preset)}
            onKeyDown={(e) => handlePresetKeyDown(e, idx)}
            className={cn(
              "flex min-h-[46px] w-full cursor-pointer flex-col gap-0.5 rounded-[2px] border px-3 py-2 text-left outline-hidden transition-colors motion-reduce:transition-none focus-visible:ring-2 focus-visible:ring-[var(--focus-ring)]",
              PRESET_STATE_CLASS[selected ? "selected" : "idle"],
            )}
          >
            <div className="flex w-full items-center justify-between gap-2">
              <div className="flex min-w-0 items-baseline gap-2">
                <span className="font-mono-code text-[11px] tabular-nums text-[var(--ink-muted)]">
                  {preset.num}
                </span>
                <span className="truncate text-xs font-semibold text-[var(--ink-primary)]">
                  {preset.shortLabel}
                </span>
              </div>
              <span className="shrink-0 rounded-[2px] border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 py-0.5 font-mono-code text-[10px] text-[var(--ink-secondary)]">
                {preset.lessonTag}
              </span>
            </div>
            <span className="truncate text-[11px] text-[var(--ink-muted)]">
              {preset.text}
            </span>
          </button>
        );
      })}
    </div>
  );

  return (
    <section
      aria-label="Customer support chat"
      className="flex min-w-0 flex-col rounded-[2px] border border-[var(--border-hairline)] bg-[var(--bg-surface)] lg:sticky lg:top-[72px] lg:max-h-[calc(100vh-96px)]"
    >
      {/* Header: single page H1 lives here alongside customer-view context and reset */}
      <div className="flex items-start justify-between gap-2 border-b border-[var(--border-hairline)] px-4 py-3">
        <div className="flex min-w-0 flex-col gap-1">
          <div className="flex flex-wrap items-center gap-2">
            <h1 className="text-[20px] font-semibold leading-tight tracking-tight text-[var(--ink-primary)]">
              Customer Support Chat
            </h1>
            <span className="rounded-[2px] border border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-1.5 py-0.5 font-mono-code text-[10px] font-medium uppercase tracking-wider text-[var(--ink-secondary)]">
              Customer View
            </span>
          </div>
          <p className="text-xs text-[var(--ink-secondary)]">
            Send a banking request; click any customer message to inspect its triage trace.
          </p>
        </div>

        {turns.length > 0 ? (
          <button
            type="button"
            onClick={onResetChat}
            className="inline-flex min-h-[34px] shrink-0 cursor-pointer items-center gap-1 rounded-[2px] border border-[var(--border-hairline)] bg-transparent px-2.5 text-[11px] font-medium text-[var(--ink-secondary)] hover:border-[var(--border-control)] hover:text-[var(--ink-primary)]"
          >
            <RotateCcw className="h-3 w-3" aria-hidden="true" />
            <span>Reset chat</span>
          </button>
        ) : null}
      </div>

      {/* Scrollable conversation thread */}
      <div
        role="log"
        aria-live="polite"
        aria-relevant="additions text"
        className="flex min-h-[320px] flex-1 flex-col gap-3 overflow-y-auto px-4 py-3.5"
      >
        {/* Persistent welcome message anchors the customer experience */}
        <div className="mr-4 flex flex-col gap-1 rounded-[2px] border border-[var(--border-hairline)] bg-[var(--bg-subtle)]/65 p-3">
          <span className="font-mono-code text-[10px] font-medium uppercase tracking-wider text-[var(--ink-muted)]">
            Banking Support
          </span>
          <p className="text-xs leading-relaxed text-[var(--ink-primary)]">
            Welcome to Banking Support. Describe your issue below or pick a sample
            customer prompt to start.
          </p>
        </div>

        {turns.length === 0 ? (
          <div className="flex flex-col gap-2 pt-1">
            <span className="text-xs font-medium text-[var(--ink-secondary)]">
              Guided Scenarios
            </span>
            {renderScenarioList()}
          </div>
        ) : (
          turns.map((turn) => {
            const isSelected = turn.id === selectedTurnId;
            const timeLabel = formatTurnTimestamp(turn.timestamp);
            return (
              <div key={turn.id} className="flex flex-col gap-2">
                {/* Interactive customer message lets operators jump to any turn's trace */}
                <button
                  type="button"
                  aria-pressed={isSelected}
                  onClick={() => onSelectTurn(turn.id)}
                  className={cn(
                    "ml-4 flex cursor-pointer flex-col gap-1.5 rounded-[2px] border p-3 text-left outline-hidden transition-colors motion-reduce:transition-none focus-visible:ring-2 focus-visible:ring-[var(--focus-ring)]",
                    CUSTOMER_TURN_STATE_CLASS[isSelected ? "selected" : "idle"],
                  )}
                >
                  <div className="flex w-full items-center justify-between gap-2">
                    <span className="font-mono-code text-[10px] font-medium uppercase tracking-wider text-[var(--ink-muted)]">
                      {`You · Turn #${turn.turnNumber}${timeLabel ? ` · ${timeLabel}` : ""}`}
                    </span>
                    {isSelected ? (
                      <span className="rounded-[2px] border border-[var(--verdict-auto-border)] bg-[var(--verdict-auto-bg)] px-1.5 py-0.5 font-mono-code text-[10px] font-medium text-[var(--verdict-auto-fg)]">
                        Inspecting
                      </span>
                    ) : null}
                  </div>
                  <p className="whitespace-pre-wrap break-words text-xs leading-relaxed text-[var(--ink-primary)]">
                    {turn.customerText}
                  </p>
                </button>

                {/* Assistant response state: sending, error with retry, or customer-safe reply */}
                {turn.status === "sending" ? (
                  <div
                    role="status"
                    className="mr-4 flex items-center gap-2 rounded-[2px] border border-[var(--border-hairline)] bg-[var(--bg-subtle)]/65 p-3 text-xs text-[var(--ink-secondary)]"
                  >
                    <Loader2 className="h-3.5 w-3.5 shrink-0 animate-spin" aria-hidden="true" />
                    <span>Routing request…</span>
                  </div>
                ) : null}

                {turn.status === "error" ? (
                  <div
                    role="alert"
                    className="mr-4 flex flex-col gap-2 rounded-[2px] border border-[var(--verdict-escalate-border)] bg-[var(--verdict-escalate-bg)] p-3 text-xs text-[var(--verdict-escalate-fg)]"
                  >
                    <div className="flex items-start gap-2">
                      <AlertCircle className="mt-0.5 h-3.5 w-3.5 shrink-0" aria-hidden="true" />
                      <span>{turn.errorMessage ?? "Unable to reach support routing. Please retry."}</span>
                    </div>
                    <button
                      type="button"
                      onClick={() => onRetryTurn(turn.id)}
                      className="inline-flex min-h-[34px] w-fit cursor-pointer items-center gap-1.5 rounded-[2px] border border-[var(--verdict-escalate-border)] bg-[var(--bg-surface)] px-2.5 text-[11px] font-medium text-[var(--verdict-escalate-fg)] hover:opacity-85"
                    >
                      <RotateCcw className="h-3 w-3" aria-hidden="true" />
                      <span>Retry</span>
                    </button>
                  </div>
                ) : null}

                {turn.status === "ready" && turn.botReply ? (
                  <div className="mr-4 flex flex-col gap-1 rounded-[2px] border border-[var(--border-hairline)] bg-[var(--bg-subtle)]/65 p-3">
                    <span className="font-mono-code text-[10px] font-medium uppercase tracking-wider text-[var(--ink-muted)]">
                      Banking Support
                    </span>
                    <p className="text-xs leading-relaxed text-[var(--ink-primary)]">
                      {turn.botReply}
                    </p>
                  </div>
                ) : null}
              </div>
            );
          })
        )}
        <div ref={threadEndRef} />
      </div>

      {/* Collapsible mid-conversation scenarios drawer keeps 1-click demos accessible */}
      {turns.length > 0 && scenariosOpen ? (
        <div className="max-h-[240px] overflow-y-auto border-t border-[var(--border-hairline)] bg-[var(--bg-subtle)]/40 px-4 py-2.5">
          {renderScenarioList()}
        </div>
      ) : null}

      {/* Bottom message composer */}
      <form
        onSubmit={handleSubmit}
        className="flex flex-col gap-2 border-t border-[var(--border-hairline)] bg-[var(--bg-surface)] px-4 py-3"
      >
        <div className="flex items-baseline justify-between gap-2">
          <label
            htmlFor="triage-message-input"
            className="text-xs font-medium text-[var(--ink-primary)]"
          >
            Customer message
          </label>
          <span className="font-mono-code text-[11px] tabular-nums text-[var(--ink-muted)]">
            {`${draftText.length} / ${maxTextLen}`}
          </span>
        </div>
        <textarea
          id="triage-message-input"
          value={draftText}
          onChange={(e) => onDraftChange(e.target.value)}
          onKeyDown={handleKeyDown}
          maxLength={maxTextLen}
          placeholder="Describe a banking issue (Cmd/Ctrl+Enter to send)..."
          rows={3}
          className="min-h-[82px] w-full resize-y rounded-[2px] border border-[var(--border-control)] bg-[var(--bg-canvas)] p-2.5 text-sm text-[var(--ink-primary)] placeholder:text-[var(--ink-muted)] outline-hidden focus-visible:ring-2 focus-visible:ring-[var(--focus-ring)]"
        />
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            {turns.length > 0 ? (
              <button
                type="button"
                aria-expanded={scenariosOpen}
                onClick={() => setScenariosOpen((prev) => !prev)}
                className="inline-flex min-h-[38px] cursor-pointer items-center gap-1 rounded-[2px] border border-[var(--border-hairline)] bg-transparent px-2.5 text-xs font-medium text-[var(--ink-secondary)] hover:border-[var(--border-control)] hover:text-[var(--ink-primary)]"
              >
                {scenariosOpen ? (
                  <ChevronDown className="h-3.5 w-3.5" aria-hidden="true" />
                ) : (
                  <ChevronUp className="h-3.5 w-3.5" aria-hidden="true" />
                )}
                <span>Scenarios</span>
              </button>
            ) : null}
            <p className="text-[11px] text-[var(--ink-muted)]">
              Demo only — do not paste real personal data.
            </p>
          </div>
          <EditorialButton
            type="submit"
            disabled={!draftText.trim() || isSending}
            className="min-h-[38px] px-4 text-xs"
          >
            {isSending ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />
            ) : (
              <Send className="h-3.5 w-3.5" aria-hidden="true" />
            )}
            <span>{isSending ? "Sending…" : "Send"}</span>
          </EditorialButton>
        </div>
      </form>
    </section>
  );
}
