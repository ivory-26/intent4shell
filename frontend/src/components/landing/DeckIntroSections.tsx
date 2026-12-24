import { ArrowDown, ArrowUpRight } from "lucide-react";
import { ArchitectureSchematicSvg } from "@/components/landing/ArchitectureSchematicSvg";
import { SlideReveal } from "@/components/landing/DeckMotion";
import { FlowFieldCanvas } from "@/components/landing/FlowFieldCanvas";
import type { ContractOverview } from "@/lib/contractOverview";

export interface DeckCoverProps {
  overview: ContractOverview | null;
  loadError: string | null;
  onLaunchTriage: () => void;
  onStartDeck: () => void;
  onSeeProof: () => void;
}

export function DeckSection01Cover({
  overview,
  loadError,
  onLaunchTriage,
  onStartDeck,
  onSeeProof,
}: DeckCoverProps) {
  return (
    <section
      id="overview-01"
      data-slide-index={0}
      aria-labelledby="landing-hero-title"
      className="relative flex min-h-[calc(100vh-140px)] flex-col justify-between overflow-hidden rounded-[var(--radius-xs)] border border-[var(--border-hairline)] bg-[var(--bg-canvas)] px-5 py-12 sm:px-10 md:pr-24 lg:px-14 lg:pr-28"
    >
      <FlowFieldCanvas variant="hero" />
      <div
        aria-hidden="true"
        className="pointer-events-none absolute inset-0 bg-[var(--bg-canvas)]/60 md:hidden"
      />

      <div className="relative z-10 flex flex-1 flex-col justify-center py-6">
        <div className="flex max-w-[600px] flex-col gap-6 lg:max-w-[52%]">
          <SlideReveal>
            <span className="inline-flex items-center rounded-[var(--radius-xs)] border border-[var(--border-hairline)] bg-[var(--bg-surface)]/92 px-3 py-1 font-mono-code text-xs text-[var(--ink-secondary)]">
              {`INTENTFIT · v${overview?.contractVersion ?? "—"}`}
            </span>
          </SlideReveal>

          <SlideReveal delay={0.06}>
            <h1
              id="landing-hero-title"
              className="text-3xl font-semibold leading-[1.06] tracking-[-0.03em] text-[var(--ink-primary)] sm:text-5xl lg:text-6xl"
            >
              Send every support message to the right place — or straight to a human.
            </h1>
          </SlideReveal>

          <SlideReveal delay={0.12}>
            <p className="max-w-[520px] text-sm leading-relaxed text-[var(--ink-secondary)] sm:text-base">
              IntentFit reads banking tickets with DistilBERT, checks whether the answer is safe to trust, and only automates the ones it is sure about.
            </p>
          </SlideReveal>

          <SlideReveal delay={0.18}>
            <div className="flex flex-wrap items-center gap-2.5 pt-1">
              <button
                type="button"
                onClick={onLaunchTriage}
                className="inline-flex min-h-[44px] cursor-pointer items-center gap-2 rounded-[var(--radius-sm)] border border-[var(--bg-inverse)] bg-[var(--bg-inverse)] px-4 text-sm font-medium text-[var(--ink-inverse)] hover:opacity-90"
              >
                <span>Try Live Triage</span>
                <ArrowUpRight className="h-4 w-4 shrink-0" aria-hidden="true" />
              </button>
              <button
                type="button"
                onClick={onStartDeck}
                className="inline-flex min-h-[44px] cursor-pointer items-center gap-2 rounded-[var(--radius-sm)] border border-[var(--border-control)] bg-[var(--bg-surface)]/92 px-4 text-sm font-medium text-[var(--ink-primary)] hover:bg-[var(--bg-subtle)]"
              >
                <span>How It Works</span>
                <ArrowDown className="h-4 w-4 shrink-0" aria-hidden="true" />
              </button>
              <button
                type="button"
                onClick={onSeeProof}
                className="inline-flex min-h-[44px] cursor-pointer items-center gap-2 rounded-[var(--radius-sm)] border border-[var(--border-hairline)] bg-[var(--bg-surface)]/85 px-4 text-sm font-medium text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]"
              >
                <span>See Proof</span>
              </button>
            </div>
          </SlideReveal>

          {loadError ? (
            <p
              role="alert"
              className="rounded-[var(--radius-xs)] border border-[var(--verdict-assist-border)] bg-[var(--verdict-assist-bg)] px-3 py-2 text-xs text-[var(--verdict-assist-fg)]"
            >
              {loadError}
            </p>
          ) : null}
        </div>
      </div>

      <div className="relative z-10 flex flex-wrap items-center justify-between gap-3 border-t border-[var(--border-hairline)] pt-4 font-mono-code text-xs text-[var(--ink-muted)]">
        <div className="flex flex-wrap items-center gap-x-4 gap-y-2">
          <span className="inline-flex items-center gap-1.5 whitespace-nowrap">
            <span className="h-2 w-2 rounded-[1px] bg-[var(--verdict-auto-border)]" aria-hidden="true" />
            <span className="text-[var(--verdict-auto-fg)]">AUTO_ROUTE</span>
            <span>Automate</span>
          </span>
          <span className="inline-flex items-center gap-1.5 whitespace-nowrap">
            <span className="h-2 w-2 rounded-[1px] bg-[var(--verdict-assist-border)]" aria-hidden="true" />
            <span className="text-[var(--verdict-assist-fg)]">AGENT_ASSIST</span>
            <span>Agent review</span>
          </span>
          <span className="inline-flex items-center gap-1.5 whitespace-nowrap">
            <span className="h-2 w-2 rounded-[1px] bg-[var(--verdict-escalate-border)]" aria-hidden="true" />
            <span className="text-[var(--verdict-escalate-fg)]">HUMAN_ESCALATE</span>
            <span>Human team</span>
          </span>
        </div>
        <span className="hidden md:inline">Use ArrowDown / ArrowUp / PageDown / PageUp</span>
      </div>
    </section>
  );
}

export function DeckSection02Problem({
  overview,
}: {
  overview: ContractOverview | null;
}) {
  const problems = [
    {
      num: "01",
      title: "Look-alike issues",
      body: "Two requests can sound almost identical, like a reversed payment and a pending refund.",
      tag: "Ambiguous intent",
    },
    {
      num: "02",
      title: "Off-topic messages",
      body: overview
        ? `Standard AI still forces unrelated questions into one of ${overview.intentCount} banking intents.`
        : "Standard AI still forces unrelated questions into one of the supported banking intents.",
      tag: "Out-of-scope input",
    },
    {
      num: "03",
      title: "Unequal mistakes",
      body: "Missing a fraud alert costs far more than asking a human to check a fee question.",
      tag: "Asymmetric queue risk",
    },
  ];
  return (
    <section
      id="overview-02"
      data-slide-index={1}
      aria-labelledby="overview-problem-heading"
      className="flex items-center rounded-[var(--radius-xs)] border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-5 py-16 sm:px-10 md:pr-24 lg:min-h-[78vh] lg:px-14 lg:pr-28"
    >
      <div className="grid w-full gap-10 lg:grid-cols-12 lg:items-center">
        <SlideReveal className="flex flex-col gap-5 lg:col-span-6">
          <span className="font-mono-code text-xs uppercase tracking-widest text-[var(--ink-muted)]">
            02 / WHY IT MATTERS
          </span>
          <h2
            id="overview-problem-heading"
            className="text-3xl font-semibold leading-[1.08] tracking-[-0.025em] text-[var(--ink-primary)] sm:text-4xl lg:text-5xl"
          >
            AI sounds confident — even when it is wrong.
          </h2>
          <p className="max-w-[520px] text-sm leading-relaxed text-[var(--ink-secondary)] sm:text-base">
            A standard classifier always picks a category, even for slang, unclear wording, or unrelated messages. In banking, a confident mistake is expensive.
          </p>

          <figure className="rounded-[var(--radius-xs)] border border-[var(--border-hairline)] bg-[var(--bg-canvas)] p-4">
            <svg
              viewBox="0 0 380 132"
              className="w-full"
              role="img"
              aria-label="Conceptual diagram comparing overconfident raw softmax below the ideal diagonal against calibrated confidence"
            >
              <line x1="36" y1="104" x2="352" y2="104" stroke="var(--border-control)" strokeWidth="1" />
              <line x1="36" y1="14" x2="36" y2="104" stroke="var(--border-control)" strokeWidth="1" />
              <line x1="36" y1="104" x2="352" y2="14" stroke="var(--border-control)" strokeDasharray="4 4" strokeWidth="1.25" />
              <text x="150" y="54" fontSize="9" fill="var(--ink-muted)" fontFamily="var(--font-mono)" transform="rotate(-16 150 54)">
                ideal (acc = conf)
              </text>
              <path
                d="M36 102 C 120 96, 210 84, 285 68 C 318 60, 338 50, 352 44"
                fill="none"
                stroke="var(--verdict-escalate-border)"
                strokeWidth="2.2"
              />
              <path
                d="M36 104 C 120 80, 225 50, 352 16"
                fill="none"
                stroke="var(--verdict-auto-border)"
                strokeWidth="2.2"
              />
              <text x="36" y="118" fontSize="9" fill="var(--ink-muted)" fontFamily="var(--font-mono)" textAnchor="middle">0.0</text>
              <text x="194" y="118" fontSize="9" fill="var(--ink-muted)" fontFamily="var(--font-mono)" textAnchor="middle">0.5</text>
              <text x="352" y="118" fontSize="9" fill="var(--ink-muted)" fontFamily="var(--font-mono)" textAnchor="middle">1.0</text>
              <text x="30" y="106" fontSize="9" fill="var(--ink-muted)" fontFamily="var(--font-mono)" textAnchor="end">0.0</text>
              <text x="30" y="61" fontSize="9" fill="var(--ink-muted)" fontFamily="var(--font-mono)" textAnchor="end">0.5</text>
              <text x="30" y="18" fontSize="9" fill="var(--ink-muted)" fontFamily="var(--font-mono)" textAnchor="end">1.0</text>
              <text x="200" y="130" fontSize="9" fill="var(--ink-muted)" fontFamily="var(--font-mono)" textAnchor="middle">
                stated confidence
              </text>
            </svg>
            <figcaption className="mt-2 font-mono-code text-[11px] text-[var(--ink-muted)]">
              Conceptual example — red: raw AI confidence overshoots accuracy; green: calibrated confidence matches reality.
            </figcaption>
          </figure>
        </SlideReveal>

        <div className="flex flex-col divide-y divide-[var(--border-hairline)] border-y border-[var(--border-hairline)] lg:col-span-6">
          {problems.map((p, i) => (
            <SlideReveal key={p.num} delay={i * 0.06} className="py-5">
              <div className="flex items-start gap-4">
                <span className="font-mono-code text-xs tabular-nums text-[var(--ink-muted)]">
                  {p.num}
                </span>
                <div className="flex flex-col gap-1">
                  <h3 className="text-base font-semibold text-[var(--ink-primary)] sm:text-lg">
                    {p.title}
                  </h3>
                  <p className="text-sm leading-relaxed text-[var(--ink-secondary)]">
                    {p.body}
                  </p>
                  <span className="font-mono-code text-[11px] text-[var(--ink-muted)]">
                    {p.tag}
                  </span>
                </div>
              </div>
            </SlideReveal>
          ))}
        </div>
      </div>
    </section>
  );
}

export function DeckSection03HowItWorks({ overview }: { overview: ContractOverview | null }) {
  return (
    <section
      id="overview-03"
      data-slide-index={2}
      aria-labelledby="overview-how-heading"
      className="flex items-center rounded-[var(--radius-xs)] border border-[var(--border-hairline)] bg-[var(--bg-canvas)] px-5 py-16 sm:px-10 md:pr-24 lg:min-h-[78vh] lg:px-14 lg:pr-28"
    >
      <div className="grid w-full gap-10 lg:grid-cols-12 lg:items-center">
        <SlideReveal className="flex flex-col gap-4 lg:col-span-5">
          <span className="font-mono-code text-xs uppercase tracking-widest text-[var(--ink-muted)]">
            03 / HOW IT WORKS
          </span>
          <h2
            id="overview-how-heading"
            className="text-3xl font-semibold leading-[1.08] tracking-[-0.025em] text-[var(--ink-primary)] sm:text-4xl lg:text-5xl"
          >
            Three safety checks before anything automates.
          </h2>
          <p className="text-sm leading-relaxed text-[var(--ink-secondary)] sm:text-base">
            Click any step to see the rule it applies. Every decision includes a clear reason and the top 3 guesses.
          </p>
          <p className="font-mono-code text-xs text-[var(--ink-muted)]">
            {overview
              ? `enabled=${String(overview.oosEnabled)} · E > ${overview.energyThreshold.toFixed(1)}`
              : "routing_policy.json"}
          </p>
        </SlideReveal>

        <SlideReveal delay={0.08} className="min-w-0 lg:col-span-7">
          <ArchitectureSchematicSvg overview={overview} />
        </SlideReveal>
      </div>
    </section>
  );
}

const APPROACH_PILLARS = [
  {
    index: "01",
    title: "Honest Confidence",
    body: 'Adjusts raw scores so "80% sure" actually means right about 80% of the time.',
    tag: "Temperature calibration",
  },
  {
    index: "02",
    title: "Off-Topic Filter",
    body: "Reads raw model signals before probabilities are assigned, catching requests outside banking.",
    tag: "Energy score",
  },
  {
    index: "03",
    title: "Risk Rules",
    body: "High-risk teams like fraud require stronger proof to automate than routine questions.",
    tag: "HIGH / MEDIUM / LOW tiers",
  },
] as const;

export function DeckSection04Approach() {
  return (
    <section
      id="overview-04"
      data-slide-index={3}
      aria-labelledby="overview-approach-heading"
      className="flex items-center rounded-[var(--radius-xs)] border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-5 py-16 sm:px-10 md:pr-24 lg:min-h-[70vh] lg:px-14 lg:pr-28"
    >
      <div className="flex w-full flex-col gap-8">
        <SlideReveal className="flex flex-col gap-3">
          <span className="font-mono-code text-xs uppercase tracking-widest text-[var(--ink-muted)]">
            04 / THE APPROACH
          </span>
          <h2
            id="overview-approach-heading"
            className="text-3xl font-semibold leading-[1.08] tracking-[-0.025em] text-[var(--ink-primary)] sm:text-4xl lg:text-5xl"
          >
            Three jobs, kept separate.
          </h2>
          <p className="max-w-[580px] text-sm leading-relaxed text-[var(--ink-secondary)] sm:text-base">
            Instead of relying on one score for everything, IntentFit splits the decision into three independent checks.
          </p>
        </SlideReveal>

        <div className="grid gap-px border border-[var(--border-hairline)] bg-[var(--border-hairline)] md:grid-cols-3">
          {APPROACH_PILLARS.map((pillar, i) => (
            <SlideReveal
              key={pillar.index}
              delay={i * 0.06}
              className="flex flex-col gap-3 bg-[var(--bg-surface)] p-6 sm:p-7"
            >
              <span className="font-mono-code text-xs tabular-nums text-[var(--ink-muted)]">
                {pillar.index}
              </span>
              <h3 className="text-xl font-semibold text-[var(--ink-primary)]">
                {pillar.title}
              </h3>
              <p className="text-sm leading-relaxed text-[var(--ink-secondary)]">
                {pillar.body}
              </p>
              <span className="mt-auto pt-2 font-mono-code text-[11px] text-[var(--ink-muted)]">
                {pillar.tag}
              </span>
            </SlideReveal>
          ))}
        </div>
      </div>
    </section>
  );
}
