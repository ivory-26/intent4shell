import { useEffect, useRef } from "react";
import { AlertCircle, Loader2, RotateCcw, Send } from "lucide-react";
import { EditorialButton } from "@/components/console/EditorialButton";
import { formatTurnTimestamp } from "@/components/triage/triageChatReplies";
import { useTriageSession } from "@/lib/triageSessionContext";

// Match frozen backend max_length for /v1/route and /v1/compare message bodies.
const MAX_TEXT_LEN = 2000;

/**
 * Full-height customer-facing Banking Support chat (`#chat`).
 * Keeps sample prompt cards and ML terminology out of `#chat` while retaining
 * the mandatory privacy notice under the free-text composer.
 */
export function ChatWorkspace() {
  const session = useTriageSession();
  const threadEndRef = useRef<HTMLDivElement | null>(null);
  const prevTurnCountRef = useRef(session.turns.length);

  // Scroll only on newly added turns so reviewing earlier messages never jumps.
  useEffect(() => {
    if (session.turns.length > prevTurnCountRef.current) {
      threadEndRef.current?.scrollIntoView?.({ block: "end", behavior: "smooth" });
    }
    prevTurnCountRef.current = session.turns.length;
  }, [session.turns.length]);

  const handleSubmit = (e?: React.FormEvent) => {
    e?.preventDefault();
    if (!session.draftText.trim()) return;
    session.sendCustomerMessage(session.draftText);
  };

  const handleKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    // Allow bare Enter for multi-line messages; Cmd/Ctrl+Enter sends immediately.
    if ((e.metaKey || e.ctrlKey) && e.key === "Enter") {
      e.preventDefault();
      handleSubmit();
    }
  };

  return (
    <section
      aria-label="Banking support chat"
      className="mx-auto flex w-full max-w-3xl flex-1 flex-col overflow-hidden rounded-[2px] border border-[var(--border-hairline)] bg-[var(--bg-surface)] lg:h-[calc(100vh-176px)] lg:max-h-[calc(100vh-176px)] lg:min-h-[460px]"
    >
      <header className="flex shrink-0 items-center justify-between gap-3 border-b border-[var(--border-hairline)] px-5 py-3.5">
        <div className="flex min-w-0 flex-col gap-0.5">
          <h1 className="text-[22px] font-semibold leading-tight tracking-tight text-[var(--ink-primary)]">
            Banking Support
          </h1>
          <p className="text-xs text-[var(--ink-secondary)]">
            How can we help with your account, card, or transfer today?
          </p>
        </div>

        {session.turns.length > 0 ? (
          <button
            type="button"
            onClick={session.resetChat}
            className="inline-flex min-h-[36px] shrink-0 cursor-pointer items-center gap-1.5 rounded-[2px] border border-[var(--border-hairline)] bg-transparent px-3 text-xs font-medium text-[var(--ink-secondary)] hover:border-[var(--border-control)] hover:text-[var(--ink-primary)]"
          >
            <RotateCcw className="h-3.5 w-3.5" aria-hidden="true" />
            <span>New chat</span>
          </button>
        ) : null}
      </header>

      {/* Single internal scroll container keeps the bottom composer pinned without double scrollbars */}
      <div
        role="log"
        aria-live="polite"
        aria-relevant="additions text"
        className="flex min-h-[260px] flex-1 flex-col gap-3.5 overflow-y-auto px-5 py-4"
      >
        <div className="mr-8 flex flex-col gap-1 rounded-[2px] border border-[var(--border-hairline)] bg-[var(--bg-subtle)]/65 p-3.5">
          <span className="font-mono-code text-[10px] font-medium uppercase tracking-wider text-[var(--ink-muted)]">
            Support Assistant
          </span>
          <p className="text-sm leading-relaxed text-[var(--ink-primary)]">
            Welcome to Banking Support. How can we help you today?
          </p>
        </div>

        {session.turns.map((turn) => {
          const timeLabel = formatTurnTimestamp(turn.timestamp);
          return (
            <div key={turn.id} className="flex flex-col gap-2.5">
              <div className="ml-8 flex flex-col gap-1 rounded-[2px] border border-[var(--border-control)] bg-[var(--bg-canvas)] p-3.5">
                <span className="font-mono-code text-[10px] font-medium uppercase tracking-wider text-[var(--ink-muted)]">
                  {`You${timeLabel ? ` · ${timeLabel}` : ""}`}
                </span>
                <p className="whitespace-pre-wrap break-words text-sm leading-relaxed text-[var(--ink-primary)]">
                  {turn.customerText}
                </p>
              </div>

              {turn.status === "sending" ? (
                <div
                  role="status"
                  className="mr-8 flex items-center gap-2 rounded-[2px] border border-[var(--border-hairline)] bg-[var(--bg-subtle)]/65 p-3.5 text-sm text-[var(--ink-secondary)]"
                >
                  <Loader2 className="h-4 w-4 shrink-0 animate-spin" aria-hidden="true" />
                  <span>Sending message…</span>
                </div>
              ) : null}

              {turn.status === "error" ? (
                <div
                  role="alert"
                  className="mr-8 flex flex-col gap-2 rounded-[2px] border border-[var(--verdict-escalate-border)] bg-[var(--verdict-escalate-bg)] p-3.5 text-sm text-[var(--verdict-escalate-fg)]"
                >
                  <div className="flex items-start gap-2">
                    <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />
                    <span>{turn.errorMessage ?? "Unable to send your message. Please try again."}</span>
                  </div>
                  <button
                    type="button"
                    onClick={() => session.retryTurn(turn.id)}
                    className="inline-flex min-h-[36px] w-fit cursor-pointer items-center gap-1.5 rounded-[2px] border border-[var(--verdict-escalate-border)] bg-[var(--bg-surface)] px-3 text-xs font-medium text-[var(--verdict-escalate-fg)] hover:opacity-85"
                  >
                    <RotateCcw className="h-3.5 w-3.5" aria-hidden="true" />
                    <span>Retry</span>
                  </button>
                </div>
              ) : null}

              {(turn.status === "ready" || turn.status === "negated") && turn.botReply ? (
                <div className="mr-8 flex flex-col gap-1 rounded-[2px] border border-[var(--border-hairline)] bg-[var(--bg-subtle)]/65 p-3.5">
                  <span className="font-mono-code text-[10px] font-medium uppercase tracking-wider text-[var(--ink-muted)]">
                    Support Assistant
                  </span>
                  <p className="text-sm leading-relaxed text-[var(--ink-primary)]">
                    {turn.botReply}
                  </p>
                </div>
              ) : null}
            </div>
          );
        })}
        <div ref={threadEndRef} />
      </div>

      {/* Pinned bottom composer */}
      <form
        onSubmit={handleSubmit}
        className="flex shrink-0 flex-col gap-2 border-t border-[var(--border-hairline)] bg-[var(--bg-surface)] px-5 py-3.5"
      >
        <div className="flex items-baseline justify-between gap-2">
          <label
            htmlFor="chat-message-input"
            className="text-xs font-medium text-[var(--ink-primary)]"
          >
            Your message
          </label>
          <span className="font-mono-code text-[11px] tabular-nums text-[var(--ink-muted)]">
            {`${session.draftText.length} / ${MAX_TEXT_LEN}`}
          </span>
        </div>
        <textarea
          id="chat-message-input"
          value={session.draftText}
          onChange={(e) => session.setDraftText(e.target.value)}
          onKeyDown={handleKeyDown}
          maxLength={MAX_TEXT_LEN}
          placeholder="Describe your banking question (Cmd/Ctrl+Enter to send)..."
          rows={3}
          className="min-h-[80px] w-full resize-y rounded-[2px] border border-[var(--border-control)] bg-[var(--bg-canvas)] p-2.5 text-sm text-[var(--ink-primary)] placeholder:text-[var(--ink-muted)] outline-hidden focus-visible:ring-2 focus-visible:ring-[var(--focus-ring)]"
        />
        <div className="flex flex-wrap items-center justify-between gap-2">
          <p className="text-[11px] text-[var(--ink-muted)]">
            Demo only — do not paste real personal data.
          </p>
          <EditorialButton
            type="submit"
            disabled={!session.draftText.trim()}
            className="min-h-[38px] px-4 text-xs"
          >
            {session.isSending ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />
            ) : (
              <Send className="h-3.5 w-3.5" aria-hidden="true" />
            )}
            <span>Send</span>
          </EditorialButton>
        </div>
      </form>
    </section>
  );
}
