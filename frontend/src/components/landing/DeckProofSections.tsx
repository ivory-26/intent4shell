import {
  ArrowUpRight,
  Cpu,
  FileSpreadsheet,
  LineChart,
  ShieldCheck,
} from "lucide-react";
import { SlideReveal } from "@/components/landing/DeckMotion";
import { FlowFieldCanvas } from "@/components/landing/FlowFieldCanvas";
import type { ContractOverview } from "@/lib/contractOverview";

export type DeckRouteId = "triage" | "batch" | "evidence";

export function DeckSection05Setup({ overview }: { overview: ContractOverview | null }) {
  const tierSplit = overview
    ? `${overview.tiers.HIGH.count}H / ${overview.tiers.MEDIUM.count}M / ${overview.tiers.LOW.count}L`
    : "—";

  return (
    <section
      id="overview-05"
      data-slide-index={4}
      aria-labelledby="overview-setup-heading"
      className="flex items-center rounded-[var(--radius-xs)] border border-[var(--border-hairline)] bg-[var(--bg-canvas)] px-5 py-16 sm:px-10 md:pr-24 lg:min-h-[75vh] lg:px-14 lg:pr-28"
    >
      <div className="flex w-full flex-col gap-8">
        <SlideReveal className="flex flex-col gap-3">
          <span className="font-mono-code text-xs uppercase tracking-widest text-[var(--ink-muted)]">
            05 / LIVE SETUP
          </span>
          <h2
            id="overview-setup-heading"
            className="text-3xl font-semibold tracking-[-0.025em] text-[var(--ink-primary)] sm:text-4xl lg:text-5xl"
          >
            One locked set of rules, loaded live.
          </h2>
        </SlideReveal>

        <div className="grid grid-cols-2 gap-px border border-[var(--border-hairline)] bg-[var(--border-hairline)] md:grid-cols-3">
          <SlideReveal className="flex flex-col justify-between gap-2 bg-[var(--bg-surface)] p-5 sm:p-7">
            <span className="font-mono-code text-[11px] uppercase tracking-wide text-[var(--ink-muted)]">
              BANKING TOPICS
            </span>
            <span
              data-testid="spec-intent-count"
              className="font-mono-code text-4xl font-semibold tabular-nums text-[var(--ink-primary)] sm:text-5xl lg:text-6xl"
            >
              {overview ? overview.intentCount : "—"}
            </span>
            <span className="font-mono-code text-[11px] text-[var(--ink-secondary)]">
              BANKING77 intents
            </span>
          </SlideReveal>

          <SlideReveal delay={0.04} className="flex flex-col justify-between gap-2 bg-[var(--bg-surface)] p-5 sm:p-7">
            <span className="font-mono-code text-[11px] uppercase tracking-wide text-[var(--ink-muted)]">
              SUPPORT QUEUES
            </span>
            <span
              data-testid="spec-queue-count"
              className="font-mono-code text-4xl font-semibold tabular-nums text-[var(--ink-primary)] sm:text-5xl lg:text-6xl"
            >
              {overview ? overview.queueCount : "—"}
            </span>
            <span className="font-mono-code text-[11px] text-[var(--ink-secondary)]">
              {`Tiers: ${tierSplit}`}
            </span>
          </SlideReveal>

          <SlideReveal delay={0.08} className="flex flex-col justify-between gap-2 bg-[var(--bg-surface)] p-5 sm:p-7">
            <span className="font-mono-code text-[11px] uppercase tracking-wide text-[var(--ink-muted)]">
              SAFETY CHECKS
            </span>
            <span
              data-testid="spec-gate-count"
              className="font-mono-code text-4xl font-semibold tabular-nums text-[var(--ink-primary)] sm:text-5xl lg:text-6xl"
            >
              {overview ? overview.gateCount : "—"}
            </span>
            <span className="font-mono-code text-[11px] text-[var(--ink-secondary)]">
              Ordered gates
            </span>
          </SlideReveal>

          <SlideReveal delay={0.12} className="flex flex-col justify-between gap-2 bg-[var(--bg-surface)] p-5 sm:p-7">
            <span className="font-mono-code text-[11px] uppercase tracking-wide text-[var(--ink-muted)]">
              RISK LEVELS
            </span>
            <span className="font-mono-code text-4xl font-semibold tabular-nums text-[var(--ink-primary)] sm:text-5xl lg:text-6xl">
              {overview ? overview.tierCount : "—"}
            </span>
            <span
              data-testid="spec-tier-count"
              className="font-mono-code text-[11px] text-[var(--ink-secondary)]"
            >
              {overview
                ? `${overview.tierCount} risk tiers · v${overview.contractVersion}`
                : "HIGH / MEDIUM / LOW"}
            </span>
          </SlideReveal>

          <SlideReveal delay={0.16} className="flex flex-col justify-between gap-2 bg-[var(--bg-surface)] p-5 sm:p-7">
            <span className="font-mono-code text-[11px] uppercase tracking-wide text-[var(--ink-muted)]">
              OFF-TOPIC CUTOFF
            </span>
            <span
              data-testid="spec-energy-threshold"
              className="font-mono-code text-4xl font-semibold tabular-nums text-[var(--ink-primary)] sm:text-5xl lg:text-6xl"
            >
              {overview ? `> ${overview.energyThreshold.toFixed(1)}` : "—"}
            </span>
            <span className="font-mono-code text-[11px] text-[var(--ink-secondary)]">
              energy_threshold
            </span>
          </SlideReveal>

          <SlideReveal delay={0.2} className="flex flex-col justify-between gap-2 bg-[var(--bg-surface)] p-5 sm:p-7">
            <span className="font-mono-code text-[11px] uppercase tracking-wide text-[var(--ink-muted)]">
              SIGNAL SCALE
            </span>
            <span className="font-mono-code text-4xl font-semibold tabular-nums text-[var(--ink-primary)] sm:text-5xl lg:text-6xl">
              {overview ? overview.energyTemperature.toFixed(1) : "—"}
            </span>
            <span className="font-mono-code text-[11px] text-[var(--ink-secondary)]">
              Energy temp T_e
            </span>
          </SlideReveal>
        </div>

        <p className="font-mono-code text-xs text-[var(--ink-muted)]">
          Loaded live from public/contracts/. Real accuracy and speed results are inside Evidence &amp; Scale.
        </p>
      </div>
    </section>
  );
}

const TRUST_ITEMS = [
  {
    icon: ShieldCheck,
    title: "Side-by-Side Comparison",
    desc: "Compare calibrated results against the raw baseline on every ticket.",
  },
  {
    icon: FileSpreadsheet,
    title: "Safe Bulk Uploads",
    desc: "Process large CSV or JSON batches smoothly with safe spreadsheet exports.",
  },
  {
    icon: LineChart,
    title: "Live Rule Tuning",
    desc: "Test stricter or looser thresholds and preview the impact before applying.",
  },
  {
    icon: Cpu,
    title: "Automated Testing",
    desc: "Verified across desktop and mobile so changes do not break routing rules.",
  },
] as const;

export function DeckSection06Trust() {
  return (
    <section
      id="overview-06"
      data-slide-index={5}
      aria-labelledby="overview-trust-heading"
      className="flex items-center rounded-[var(--radius-xs)] border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-5 py-16 sm:px-10 md:pr-24 lg:min-h-[70vh] lg:px-14 lg:pr-28"
    >
      <div className="flex w-full flex-col gap-8">
        <SlideReveal className="flex flex-col gap-3">
          <span className="font-mono-code text-xs uppercase tracking-widest text-[var(--ink-muted)]">
            06 / BUILT TO TRUST
          </span>
          <h2
            id="overview-trust-heading"
            className="text-3xl font-semibold tracking-[-0.025em] text-[var(--ink-primary)] sm:text-4xl lg:text-5xl"
          >
            Made to inspect, tune, and audit.
          </h2>
        </SlideReveal>

        <div className="grid gap-px border border-[var(--border-hairline)] bg-[var(--border-hairline)] md:grid-cols-2">
          {TRUST_ITEMS.map((item, i) => {
            const Icon = item.icon;
            return (
              <SlideReveal
                key={item.title}
                delay={i * 0.05}
                className="flex flex-col gap-3 bg-[var(--bg-surface)] p-6 sm:p-8"
              >
                <Icon className="h-5 w-5 text-[var(--ink-primary)]" aria-hidden="true" />
                <h3 className="text-lg font-semibold text-[var(--ink-primary)] sm:text-xl">
                  {item.title}
                </h3>
                <p className="text-sm leading-relaxed text-[var(--ink-secondary)]">
                  {item.desc}
                </p>
              </SlideReveal>
            );
          })}
        </div>
      </div>
    </section>
  );
}

const LAUNCH_TILES: {
  num: string;
  id: DeckRouteId;
  title: string;
  desc: string;
}[] = [
  {
    num: "01",
    id: "triage",
    title: "Triage",
    desc: "Paste one customer message to see where it goes, why, and how sure the model is.",
  },
  {
    num: "02",
    id: "batch",
    title: "Batch",
    desc: "Upload a CSV or list of tickets, filter by decision or risk, and export clean results.",
  },
  {
    num: "03",
    id: "evidence",
    title: "Evidence & Scale",
    desc: "Check real accuracy charts, test rule changes, review mistakes, and estimate capacity.",
  },
];

export function DeckSection07TryIt({
  onNavigate,
}: {
  onNavigate: (tab: DeckRouteId) => void;
}) {
  return (
    <section
      id="overview-07"
      data-slide-index={6}
      aria-labelledby="overview-try-heading"
      className="relative flex items-center overflow-hidden rounded-[var(--radius-xs)] border border-[var(--border-hairline)] bg-[var(--bg-canvas)] px-5 py-16 pb-20 sm:px-10 md:pr-24 lg:min-h-[68vh] lg:px-14 lg:pb-16 lg:pr-28"
    >
      <FlowFieldCanvas variant="horizon" />
      <div className="relative z-10 flex w-full flex-col gap-8">
        <SlideReveal className="flex flex-col gap-3">
          <span className="font-mono-code text-xs uppercase tracking-widest text-[var(--ink-muted)]">
            07 / TRY IT
          </span>
          <h2
            id="overview-try-heading"
            className="text-3xl font-semibold tracking-[-0.025em] text-[var(--ink-primary)] sm:text-4xl lg:text-5xl"
          >
            Try the live console.
          </h2>
        </SlideReveal>

        <div className="grid gap-4 md:grid-cols-3">
          {LAUNCH_TILES.map((tile, i) => (
            <SlideReveal key={tile.id} delay={i * 0.06}>
              <button
                type="button"
                onClick={() => onNavigate(tile.id)}
                className="group flex min-h-[200px] w-full cursor-pointer flex-col justify-between rounded-[var(--radius-xs)] border border-[var(--border-hairline)] bg-[var(--bg-surface)]/92 p-6 text-left backdrop-blur-[2px] transition-colors hover:border-[var(--ink-primary)] hover:bg-[var(--bg-surface)]"
              >
                <div className="flex w-full items-center justify-between font-mono-code text-xs text-[var(--ink-muted)]">
                  <span>{`${tile.num} / ${tile.title.toUpperCase()}`}</span>
                  <ArrowUpRight className="h-4 w-4 text-[var(--ink-primary)] transition-transform group-hover:translate-x-0.5 group-hover:-translate-y-0.5" aria-hidden="true" />
                </div>
                <div className="flex flex-col gap-2">
                  <span className="text-xl font-semibold text-[var(--ink-primary)] sm:text-2xl">
                    {tile.title}
                  </span>
                  <span className="text-sm leading-relaxed text-[var(--ink-secondary)]">
                    {tile.desc}
                  </span>
                </div>
              </button>
            </SlideReveal>
          ))}
        </div>
      </div>
    </section>
  );
}
