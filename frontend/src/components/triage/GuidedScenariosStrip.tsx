import { useRef } from "react";
import { TRIAGE_PRESETS, type TriagePreset } from "@/lib/triagePresets";
import { cn } from "@/lib/utils";

export interface GuidedScenariosStripProps {
  /** Text of the currently inspected turn so matching scenario highlights cleanly. */
  activeText?: string | null;
  onSelectPreset: (preset: TriagePreset) => void;
}

// Static Tailwind v4 lookup keeps active scenario border styling intact after CSS purge.
const SCENARIO_BUTTON_CLASS = {
  active: "border-[var(--verdict-auto-border)] bg-[var(--verdict-auto-bg)]/40",
  idle: "border-[var(--border-hairline)] bg-[var(--bg-canvas)] hover:border-[var(--border-control)]",
} as const;

/**
 * Compact 1-click strip exposing the 5 val-verified `TRIAGE_PRESETS` exclusively
 * inside the operator Triage Inspector (`#triage`), keeping `#chat` uncluttered.
 */
export function GuidedScenariosStrip({
  activeText,
  onSelectPreset,
}: GuidedScenariosStripProps) {
  const buttonRefs = useRef<(HTMLButtonElement | null)[]>([]);
  const activeIdx = TRIAGE_PRESETS.findIndex((p) => p.text === activeText);

  const handleKeyDown = (e: React.KeyboardEvent<HTMLButtonElement>, idx: number) => {
    let nextIdx: number | null = null;
    if (e.key === "ArrowRight" || e.key === "ArrowDown") {
      nextIdx = (idx + 1) % TRIAGE_PRESETS.length;
    } else if (e.key === "ArrowLeft" || e.key === "ArrowUp") {
      nextIdx = (idx - 1 + TRIAGE_PRESETS.length) % TRIAGE_PRESETS.length;
    } else if (e.key === "Home") {
      nextIdx = 0;
    } else if (e.key === "End") {
      nextIdx = TRIAGE_PRESETS.length - 1;
    }
    if (nextIdx === null) return;
    e.preventDefault();
    onSelectPreset(TRIAGE_PRESETS[nextIdx]);
    buttonRefs.current[nextIdx]?.focus();
  };

  return (
    <div
      className="flex flex-col gap-2 rounded-[2px] border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-4 py-3"
    >
      <span className="text-xs font-medium text-[var(--ink-secondary)]">
        Guided Scenarios
      </span>
      <div
        role="radiogroup"
        aria-label="Guided demo scenarios"
        className="grid grid-cols-1 gap-1.5 sm:grid-cols-2 lg:grid-cols-5"
      >
        {TRIAGE_PRESETS.map((preset, idx) => {
          const selected = activeIdx === idx;
          const isTabStop = selected || (activeIdx === -1 && idx === 0);
          return (
            <button
              key={preset.id}
              ref={(el) => {
                buttonRefs.current[idx] = el;
              }}
              type="button"
              role="radio"
              tabIndex={isTabStop ? 0 : -1}
              aria-checked={selected}
              onClick={() => onSelectPreset(preset)}
              onKeyDown={(e) => handleKeyDown(e, idx)}
              className={cn(
                "flex min-h-[58px] cursor-pointer flex-col gap-1 rounded-[2px] border px-2.5 py-2 text-left outline-hidden transition-colors motion-reduce:transition-none focus-visible:ring-2 focus-visible:ring-[var(--focus-ring)]",
                SCENARIO_BUTTON_CLASS[selected ? "active" : "idle"],
              )}
            >
              <div className="flex w-full items-center justify-between gap-1.5">
                <span className="font-mono-code text-[10px] tabular-nums text-[var(--ink-muted)]">
                  {preset.num}
                </span>
                <span className="shrink-0 rounded-[2px] border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-1.5 py-0.5 font-mono-code text-[9px] text-[var(--ink-secondary)]">
                  {preset.lessonTag}
                </span>
              </div>
              <span className="truncate text-xs font-semibold text-[var(--ink-primary)]">
                {preset.shortLabel}
              </span>
            </button>
          );
        })}
      </div>
    </div>
  );
}
