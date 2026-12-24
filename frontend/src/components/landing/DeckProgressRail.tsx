import * as m from "motion/react-m";
import { useReducedMotion, useScroll, useSpring } from "motion/react";
import { cn } from "@/lib/utils";

export interface DeckSlideMeta {
  id: string;
  num: string;
  label: string;
}

export interface DeckProgressRailProps {
  slides: readonly DeckSlideMeta[];
  activeIndex: number;
  onJump: (index: number) => void;
}

export function DeckProgressRail({
  slides,
  activeIndex,
  onJump,
}: DeckProgressRailProps) {
  const reducedMotion = Boolean(useReducedMotion());
  const { scrollYProgress } = useScroll();
  const smoothProgress = useSpring(scrollYProgress, {
    stiffness: 260,
    damping: 36,
    mass: 0.5,
  });
  const progressScale = reducedMotion ? scrollYProgress : smoothProgress;

  return (
    <>
      {/* Desktop sticky right-edge rail */}
      <nav
        aria-label="Overview section navigation"
        className="pointer-events-auto fixed right-3 top-1/2 z-40 hidden -translate-y-1/2 flex-col items-center gap-1 rounded-[var(--radius-xs)] border border-[var(--border-hairline)] bg-[var(--bg-surface)]/92 p-1 backdrop-blur-sm lg:flex"
      >
        <div
          aria-hidden="true"
          className="relative mb-1 h-16 w-[2px] overflow-hidden bg-[var(--border-hairline)]"
        >
          <m.div
            style={{ scaleY: progressScale }}
            className="h-full w-full origin-top bg-[var(--ink-primary)]"
          />
        </div>
        {slides.map((slide, idx) => {
          const isActive = idx === activeIndex;
          return (
            <button
              key={slide.id}
              type="button"
              onClick={() => onJump(idx)}
              aria-current={isActive ? "step" : undefined}
              aria-label={`Slide ${slide.num}: ${slide.label}`}
              title={`${slide.num} — ${slide.label}`}
              className={cn(
                "flex min-h-[44px] min-w-[44px] cursor-pointer items-center justify-center rounded-[var(--radius-xs)] font-mono-code text-[11px] tabular-nums transition-colors motion-reduce:transition-none",
                isActive
                  ? "bg-[var(--ink-primary)] font-semibold text-[var(--ink-inverse)]"
                  : "text-[var(--ink-muted)] hover:bg-[var(--bg-subtle)] hover:text-[var(--ink-primary)]",
              )}
            >
              {slide.num}
            </button>
          );
        })}
      </nav>

      {/* Mobile compact bottom bar */}
      <nav
        aria-label="Overview section navigation"
        className="fixed inset-x-0 bottom-0 z-40 flex flex-col border-t border-[var(--border-hairline)] bg-[var(--bg-surface)]/95 lg:hidden"
      >
        <div aria-hidden="true" className="h-[2px] w-full bg-[var(--border-hairline)]">
          <m.div
            style={{ scaleX: progressScale }}
            className="h-full w-full origin-left bg-[var(--ink-primary)]"
          />
        </div>
        <div className="flex items-center justify-between overflow-x-auto px-1">
          {slides.map((slide, idx) => {
            const isActive = idx === activeIndex;
            return (
              <button
                key={slide.id}
                type="button"
                onClick={() => onJump(idx)}
                aria-current={isActive ? "step" : undefined}
                aria-label={`Slide ${slide.num}: ${slide.label}`}
                className={cn(
                  "flex min-h-[44px] min-w-[44px] flex-1 cursor-pointer items-center justify-center font-mono-code text-[11px] tabular-nums",
                  isActive
                    ? "bg-[var(--ink-primary)] font-semibold text-[var(--ink-inverse)]"
                    : "text-[var(--ink-muted)]",
                )}
              >
                {slide.num}
              </button>
            );
          })}
        </div>
      </nav>
    </>
  );
}
