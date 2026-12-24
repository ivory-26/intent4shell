import { useCallback, useEffect, useRef, useState } from "react";
import { useReducedMotion } from "motion/react";
import {
  DeckSection01Cover,
  DeckSection02Problem,
  DeckSection03HowItWorks,
  DeckSection04Approach,
} from "@/components/landing/DeckIntroSections";
import {
  DeckProgressRail,
  type DeckSlideMeta,
} from "@/components/landing/DeckProgressRail";
import {
  DeckSection05Setup,
  DeckSection06Trust,
  DeckSection07TryIt,
} from "@/components/landing/DeckProofSections";
import {
  loadContractOverview,
  type ContractOverview,
} from "@/lib/contractOverview";

export type ConsoleRouteId = "triage" | "batch" | "evidence";

export interface LandingViewProps {
  onNavigate: (tab: ConsoleRouteId) => void;
}

const DECK_SLIDES: readonly DeckSlideMeta[] = [
  { id: "overview-01", num: "01", label: "Cover" },
  { id: "overview-02", num: "02", label: "Why It Matters" },
  { id: "overview-03", num: "03", label: "How It Works" },
  { id: "overview-04", num: "04", label: "The Approach" },
  { id: "overview-05", num: "05", label: "Live Setup" },
  { id: "overview-06", num: "06", label: "Built to Trust" },
  { id: "overview-07", num: "07", label: "Try It" },
];

export function LandingView({ onNavigate }: LandingViewProps) {
  const [overview, setOverview] = useState<ContractOverview | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [activeIndex, setActiveIndex] = useState(0);
  const ratiosRef = useRef<Map<number, number>>(new Map());
  const reducedMotion = Boolean(useReducedMotion());

  useEffect(() => {
    const controller = new AbortController();
    loadContractOverview(controller.signal)
      .then((data) => {
        if (!controller.signal.aborted) {
          setOverview(data);
          setLoadError(null);
        }
      })
      .catch((err) => {
        if (err instanceof DOMException && err.name === "AbortError") return;
        if (!controller.signal.aborted) {
          setLoadError(
            "Contract specifications could not be loaded from public/contracts/.",
          );
        }
      });
    return () => controller.abort();
  }, []);

  const jumpTo = useCallback(
    (index: number) => {
      const clamped = Math.max(0, Math.min(DECK_SLIDES.length - 1, index));
      const el = document.getElementById(DECK_SLIDES[clamped].id);
      if (el) {
        const prefersReduced =
          reducedMotion ||
          (typeof window !== "undefined" &&
            window.matchMedia?.("(prefers-reduced-motion: reduce)").matches);
        el.scrollIntoView?.({
          behavior: prefersReduced ? "auto" : "smooth",
          block: "start",
        });
        setActiveIndex(clamped);
      }
    },
    [reducedMotion],
  );

  useEffect(() => {
    if (typeof IntersectionObserver === "undefined") return;
    const ratios = ratiosRef.current;
    ratios.clear();
    const nodes = DECK_SLIDES.map((s) => document.getElementById(s.id)).filter(
      Boolean,
    ) as HTMLElement[];
    const observer = new IntersectionObserver(
      (entries) => {
        for (const entry of entries) {
          const idx = Number(entry.target.getAttribute("data-slide-index"));
          if (Number.isFinite(idx)) {
            ratios.set(idx, entry.intersectionRatio);
          }
        }
        let bestIdx: number | null = null;
        let bestRatio = 0;
        for (const [idx, ratio] of ratios.entries()) {
          if (ratio > bestRatio) {
            bestRatio = ratio;
            bestIdx = idx;
          }
        }
        if (bestIdx !== null && bestRatio > 0) {
          setActiveIndex(bestIdx);
        }
      },
      { threshold: [0, 0.25, 0.5, 0.75, 1] },
    );
    nodes.forEach((n) => observer.observe(n));
    return () => observer.disconnect();
  }, []);

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.defaultPrevented || e.ctrlKey || e.metaKey || e.altKey) return;
      const target = e.target;
      if (target instanceof HTMLElement && target.isContentEditable) return;
      if (
        target instanceof Element &&
        target.closest(
          "input, textarea, select, button, [role='slider'], [contenteditable='true'], [data-deck-ignore-keys], [aria-label='3-gate routing architecture schematic']",
        )
      ) {
        return;
      }
      if (e.key === "ArrowDown" || e.key === "PageDown") {
        e.preventDefault();
        jumpTo(activeIndex + 1);
      } else if (e.key === "ArrowUp" || e.key === "PageUp") {
        e.preventDefault();
        jumpTo(activeIndex - 1);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [activeIndex, jumpTo]);

  return (
    <div className="relative flex w-full flex-col">
      <DeckProgressRail
        slides={DECK_SLIDES}
        activeIndex={activeIndex}
        onJump={jumpTo}
      />

      <DeckSection01Cover
        loadError={loadError}
        onLaunchTriage={() => onNavigate("triage")}
        onStartDeck={() => jumpTo(1)}
        onSeeProof={() => jumpTo(5)}
      />
      <DeckSection02Problem overview={overview} />
      <DeckSection03HowItWorks overview={overview} />
      <DeckSection04Approach />
      <DeckSection05Setup overview={overview} />
      <DeckSection06Trust />
      <DeckSection07TryIt onNavigate={onNavigate} />
    </div>
  );
}
