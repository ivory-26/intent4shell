import { useCallback, useEffect, useState } from "react";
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

  const jumpTo = useCallback((index: number) => {
    const clamped = Math.max(0, Math.min(DECK_SLIDES.length - 1, index));
    const el = document.getElementById(DECK_SLIDES[clamped].id);
    if (el) {
      el.scrollIntoView?.({ behavior: "smooth", block: "start" });
      setActiveIndex(clamped);
    }
  }, []);

  useEffect(() => {
    if (typeof IntersectionObserver === "undefined") return;
    const nodes = DECK_SLIDES.map((s) => document.getElementById(s.id)).filter(
      Boolean,
    ) as HTMLElement[];
    const observer = new IntersectionObserver(
      (entries) => {
        for (const entry of entries) {
          if (entry.isIntersecting) {
            const idx = Number(entry.target.getAttribute("data-slide-index"));
            if (Number.isFinite(idx)) setActiveIndex(idx);
          }
        }
      },
      { threshold: 0.4 },
    );
    nodes.forEach((n) => observer.observe(n));
    return () => observer.disconnect();
  }, []);

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      if (
        target instanceof HTMLInputElement ||
        target instanceof HTMLTextAreaElement ||
        target instanceof HTMLSelectElement ||
        target?.closest('[aria-label="3-gate routing architecture schematic"]')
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
    <div className="relative flex flex-col gap-5 pb-16 lg:pb-0">
      <DeckProgressRail
        slides={DECK_SLIDES}
        activeIndex={activeIndex}
        onJump={jumpTo}
      />

      <DeckSection01Cover
        overview={overview}
        loadError={loadError}
        onLaunchTriage={() => onNavigate("triage")}
        onStartDeck={() => jumpTo(2)}
        onSeeProof={() => onNavigate("evidence")}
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
