import { useEffect, useState } from "react";
import {
  ArrowRight,
  BarChart3,
  FileSpreadsheet,
  GitBranch,
  ShieldAlert,
  SlidersHorizontal,
  Target,
} from "lucide-react";
import * as m from "motion/react-m";
import { ArchitectureSchematicSvg } from "@/components/landing/ArchitectureSchematicSvg";
import {
  loadContractOverview,
  type ContractOverview,
} from "@/lib/contractOverview";

export type ConsoleRouteId = "triage" | "batch" | "evidence";

export interface LandingViewProps {
  onNavigate: (tab: ConsoleRouteId) => void;
}

const LAUNCHPAD_ITEMS: {
  index: string;
  id: ConsoleRouteId;
  title: string;
  description: string;
  cta: string;
  icon: typeof Target;
}[] = [
  {
    index: "01",
    id: "triage",
    title: "Triage",
    description:
      "Inspect single-message routing verdicts, Top-3 calibrated probabilities, 3-gate precedence, baseline comparison, and operator feedback.",
    cta: "Open Triage",
    icon: Target,
  },
  {
    index: "02",
    id: "batch",
    title: "Batch Ledger",
    description:
      "Submit CSV/TSV or JSON message batches for chunked routing, summary distributions across queues and tiers, and formula-safe export.",
    cta: "Open Batch",
    icon: FileSpreadsheet,
  },
  {
    index: "03",
    id: "evidence",
    title: "Evidence & Scale",
    description:
      "Audit fine-tuning reports, calibration diagrams, interactive Policy Workbench sweeps, error taxonomy, and throughput projections.",
    cta: "Open Evidence",
    icon: BarChart3,
  },
];

export function LandingView({ onNavigate }: LandingViewProps) {
  const [overview, setOverview] = useState<ContractOverview | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);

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
          setLoadError("Contract specifications could not be loaded from public/contracts/.");
        }
      });
    return () => controller.abort();
  }, []);

  const contractBadge = overview
    ? `DETERMINISTIC BANKING ROUTING · CONTRACTS v${overview.contractVersion}`
    : "DETERMINISTIC BANKING ROUTING";

  const tierSplit = overview
    ? `${overview.tiers.HIGH.count}H / ${overview.tiers.MEDIUM.count}M / ${overview.tiers.LOW.count}L`
    : "—";

  return (
    <div className="flex flex-col gap-6">
      {/* Band 1: Asymmetric Editorial Hero */}
      <section
        aria-labelledby="landing-hero-title"
        className="grid grid-cols-1 gap-6 lg:grid-cols-12 lg:items-start"
      >
        <div className="flex min-w-0 flex-col justify-between gap-5 rounded-[var(--radius-xs)] border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-5 sm:p-7 lg:col-span-7">
          <div className="flex flex-col gap-3">
            <span className="font-mono-code text-[12px] font-medium uppercase tracking-wide text-[var(--ink-muted)]">
              {contractBadge}
            </span>
            <h1
              id="landing-hero-title"
              className="text-3xl font-semibold tracking-tight text-[var(--ink-primary)] leading-[1.1] sm:text-[40px]"
            >
              Confidence-gated intent routing for high-stakes banking support.
            </h1>
            <p className="max-w-[60ch] text-sm leading-relaxed text-[var(--ink-secondary)] sm:text-[15px]">
              Raw softmax over-commits on ambiguous and out-of-scope queries.
              IntentFit pairs calibrated DistilBERT probabilities with a raw-logit
              Energy OOD firewall, cross-queue conflict checks, and risk-tier
              thresholds so uncertain messages never silently misroute.
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2.5 pt-1">
            <m.button
              type="button"
              whileTap={{ scale: 0.985 }}
              onClick={() => onNavigate("triage")}
              className="inline-flex min-h-[44px] items-center justify-center gap-2 rounded-[var(--radius-sm)] border border-[var(--bg-inverse)] bg-[var(--bg-inverse)] px-4 text-sm font-medium text-[var(--ink-inverse)] cursor-pointer"
            >
              <span>Launch Triage Console</span>
              <ArrowRight className="h-4 w-4 shrink-0" aria-hidden="true" />
            </m.button>

            <button
              type="button"
              onClick={() => onNavigate("evidence")}
              className="inline-flex min-h-[44px] items-center justify-center gap-2 rounded-[var(--radius-sm)] border border-[var(--border-control)] bg-[var(--bg-surface)] px-4 text-sm font-medium text-[var(--ink-primary)] hover:bg-[var(--bg-subtle)] cursor-pointer"
            >
              <span>Inspect Evidence &amp; Scale</span>
            </button>
          </div>

          {loadError ? (
            <p
              role="alert"
              className="rounded-[var(--radius-xs)] border border-[var(--verdict-assist-border)] bg-[var(--verdict-assist-bg)] px-3 py-2 text-xs text-[var(--verdict-assist-fg)]"
            >
              {loadError}
            </p>
          ) : (
            <p className="font-mono-code text-[12px] text-[var(--ink-muted)]">
              {overview
                ? `Policy source: ${overview.modelVersion} (${overview.provenance}) · T = ${overview.calibrationTemperature.toFixed(2)} · 0 fabricated metrics`
                : "Loading live contract specifications..."}
            </p>
          )}
        </div>

        <div className="min-w-0 lg:col-span-5">
          <ArchitectureSchematicSvg overview={overview} />
        </div>
      </section>

      {/* Band 2: Live Contract Specification Ribbon */}
      <section
        aria-label="Live contract specifications"
        className="grid grid-cols-2 divide-y divide-[var(--border-hairline)] rounded-[var(--radius-xs)] border border-[var(--border-hairline)] bg-[var(--bg-surface)] lg:grid-cols-4 lg:divide-x lg:divide-y-0"
      >
        <div className="flex min-w-0 flex-col gap-1 border-r border-[var(--border-hairline)] p-4 lg:border-r-0">
          <span className="text-[12px] text-[var(--ink-muted)]">
            Intent Taxonomy
          </span>
          <span
            data-testid="spec-intent-count"
            className="font-mono-code text-2xl font-semibold tabular-nums text-[var(--ink-primary)]"
          >
            {overview ? overview.intentCount : "—"}
          </span>
          <span className="font-mono-code text-[12px] text-[var(--ink-secondary)]">
            label_map.json
          </span>
        </div>

        <div className="flex min-w-0 flex-col gap-1 p-4">
          <span className="text-[12px] text-[var(--ink-muted)]">
            Operational Queues
          </span>
          <span
            data-testid="spec-queue-count"
            className="font-mono-code text-2xl font-semibold tabular-nums text-[var(--ink-primary)]"
          >
            {overview ? overview.queueCount : "—"}
          </span>
          <span className="font-mono-code text-[12px] text-[var(--ink-secondary)]">
            {`Tiers: ${tierSplit}`}
          </span>
        </div>

        <div className="flex min-w-0 flex-col gap-1 border-r border-[var(--border-hairline)] p-4 lg:border-r-0">
          <span className="text-[12px] text-[var(--ink-muted)]">
            Policy Gates
          </span>
          <span
            data-testid="spec-gate-count"
            className="font-mono-code text-2xl font-semibold tabular-nums text-[var(--ink-primary)]"
          >
            {overview ? overview.gateCount : "—"}
          </span>
          <span
            data-testid="spec-tier-count"
            className="font-mono-code text-[12px] text-[var(--ink-secondary)]"
          >
            {overview
              ? `${overview.tierCount} risk tiers · v${overview.contractVersion}`
              : "routing_policy.json"}
          </span>
        </div>

        <div className="flex min-w-0 flex-col gap-1 p-4">
          <span className="text-[12px] text-[var(--ink-muted)]">
            Energy OOD Threshold
          </span>
          <span
            data-testid="spec-energy-threshold"
            className="font-mono-code text-2xl font-semibold tabular-nums text-[var(--ink-primary)]"
          >
            {overview ? `> ${overview.energyThreshold.toFixed(1)}` : "—"}
          </span>
          <span className="font-mono-code text-[12px] text-[var(--ink-secondary)]">
            {overview
              ? `T_e = ${overview.energyTemperature.toFixed(1)} · E > thr escalates`
              : "oos_guardrail"}
          </span>
        </div>
      </section>

      {/* Band 3: 3-Gate Governance Matrix */}
      <section aria-labelledby="governance-heading" className="flex flex-col gap-3">
        <div className="flex flex-wrap items-baseline justify-between gap-2">
          <h2
            id="governance-heading"
            className="text-sm font-semibold uppercase tracking-wide text-[var(--ink-secondary)]"
          >
            3-Gate Governance Precedence
          </h2>
          <span className="font-mono-code text-[12px] text-[var(--ink-muted)]">
            Evaluated strictly in order: G1 &gt; G2 &gt; G3
          </span>
        </div>

        <div className="grid grid-cols-1 gap-3 md:grid-cols-3">
          <article className="flex min-w-0 flex-col gap-2 rounded-[var(--radius-xs)] border border-[var(--border-hairline)] border-t-[3px] border-t-[var(--verdict-escalate-border)] bg-[var(--bg-surface)] p-4">
            <div className="flex items-center justify-between gap-2">
              <span className="font-mono-code text-[12px] text-[var(--verdict-escalate-fg)]">
                GATE 01
              </span>
              <ShieldAlert
                className="h-4 w-4 text-[var(--verdict-escalate-fg)] shrink-0"
                aria-hidden="true"
              />
            </div>
            <h3 className="text-sm font-semibold text-[var(--ink-primary)]">
              Energy OOD Firewall
            </h3>
            <p className="text-xs leading-relaxed text-[var(--ink-secondary)]">
              Scores raw logits with Helmholtz energy before softmax normalizes away
              uncertainty. Inputs above the policy threshold exit immediately to{" "}
              <span className="font-mono-code">HUMAN_ESCALATE</span>.
            </p>
            <div className="mt-auto border-t border-[var(--border-hairline)] pt-2 font-mono-code text-[12px] text-[var(--ink-muted)]">
              {overview
                ? `enabled=${String(overview.oosEnabled)} · E > ${overview.energyThreshold.toFixed(1)}`
                : "routing_policy.json"}
            </div>
          </article>

          <article className="flex min-w-0 flex-col gap-2 rounded-[var(--radius-xs)] border border-[var(--border-hairline)] border-t-[3px] border-t-[var(--verdict-assist-border)] bg-[var(--bg-surface)] p-4">
            <div className="flex items-center justify-between gap-2">
              <span className="font-mono-code text-[12px] text-[var(--verdict-assist-fg)]">
                GATE 02
              </span>
              <GitBranch
                className="h-4 w-4 text-[var(--verdict-assist-fg)] shrink-0"
                aria-hidden="true"
              />
            </div>
            <h3 className="text-sm font-semibold text-[var(--ink-primary)]">
              Cross-Queue Conflict Guard
            </h3>
            <p className="text-xs leading-relaxed text-[var(--ink-secondary)]">
              Detects dual-intent messages where Top-1 and Top-2 map to different
              specialist queues within the margin cap. Any conflict involving a HIGH-risk
              queue escalates unconditionally.
            </p>
            <div className="mt-auto border-t border-[var(--border-hairline)] pt-2 font-mono-code text-[12px] text-[var(--ink-muted)]">
              {overview
                ? `margin <= ${overview.crossQueueMarginCap.toFixed(2)} · escalate_high=${String(overview.escalateIfEitherHigh)}`
                : "cross_queue_check"}
            </div>
          </article>

          <article className="flex min-w-0 flex-col gap-2 rounded-[var(--radius-xs)] border border-[var(--border-hairline)] border-t-[3px] border-t-[var(--verdict-auto-border)] bg-[var(--bg-surface)] p-4">
            <div className="flex items-center justify-between gap-2">
              <span className="font-mono-code text-[12px] text-[var(--verdict-auto-fg)]">
                GATE 03
              </span>
              <SlidersHorizontal
                className="h-4 w-4 text-[var(--verdict-auto-fg)] shrink-0"
                aria-hidden="true"
              />
            </div>
            <h3 className="text-sm font-semibold text-[var(--ink-primary)]">
              Risk-Tier Threshold Matrix
            </h3>
            <p className="text-xs leading-relaxed text-[var(--ink-secondary)]">
              Applies separate confidence, margin, and normalized entropy gates based on
              the predicted Top-1 queue risk tier so fraud and account access require
              stricter certainty than card ordering.
            </p>
            <div className="mt-auto border-t border-[var(--border-hairline)] pt-2 font-mono-code text-[12px] text-[var(--ink-muted)]">
              {overview
                ? `H >= ${(overview.tiers.HIGH.thresholds.auto_min_p1 * 100).toFixed(0)}% · M >= ${(overview.tiers.MEDIUM.thresholds.auto_min_p1 * 100).toFixed(0)}% · L >= ${(overview.tiers.LOW.thresholds.auto_min_p1 * 100).toFixed(0)}%`
                : "tier_thresholds"}
            </div>
          </article>
        </div>
      </section>

      {/* Band 4: Console Launchpad */}
      <section aria-labelledby="launchpad-heading" className="flex flex-col gap-3">
        <h2
          id="launchpad-heading"
          className="text-sm font-semibold uppercase tracking-wide text-[var(--ink-secondary)]"
        >
          Operational Consoles
        </h2>

        <div className="grid grid-cols-1 gap-3 md:grid-cols-3">
          {LAUNCHPAD_ITEMS.map((item) => {
            const Icon = item.icon;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => onNavigate(item.id)}
                className="group flex min-h-[44px] min-w-0 flex-col items-start justify-between gap-3 rounded-[var(--radius-xs)] border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-4 text-left hover:border-[var(--border-control)] cursor-pointer"
              >
                <div className="flex w-full items-center justify-between gap-2">
                  <span className="font-mono-code text-[12px] text-[var(--ink-muted)]">
                    {`${item.index} / ${item.title.toUpperCase()}`}
                  </span>
                  <Icon
                    className="h-4 w-4 text-[var(--ink-secondary)] shrink-0"
                    aria-hidden="true"
                  />
                </div>
                <p className="text-xs leading-relaxed text-[var(--ink-secondary)]">
                  {item.description}
                </p>
                <span className="inline-flex items-center gap-1.5 font-mono-code text-[12px] font-semibold text-[var(--ink-primary)]">
                  <span>{item.cta}</span>
                  <ArrowRight className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
                </span>
              </button>
            );
          })}
        </div>
      </section>
    </div>
  );
}
