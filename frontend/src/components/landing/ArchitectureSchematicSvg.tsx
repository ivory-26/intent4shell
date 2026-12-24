import { useState } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  Cpu,
  GitBranch,
  ShieldAlert,
  SlidersHorizontal,
} from "lucide-react";
import * as m from "motion/react-m";
import { useReducedMotion } from "motion/react";
import type { ContractOverview } from "@/lib/contractOverview";
import { cn } from "@/lib/utils";

type StageId = "classifier" | "gate1" | "gate2" | "gate3";

interface StageSpec {
  id: StageId;
  code: string;
  title: string;
  accentClass: string;
  stroke: string;
  icon: typeof Cpu;
  ruleLabel: string;
  outcomeLabel: string;
  outcomeTone: "neutral" | "escalate" | "assist" | "auto";
}

export interface ArchitectureSchematicSvgProps {
  overview: ContractOverview | null;
}

function buildStages(overview: ContractOverview | null): StageSpec[] {
  const intents = overview ? `${overview.intentCount} intents` : "BANKING77";
  const energyT = overview ? `T_e = ${overview.energyTemperature.toFixed(1)}` : "T_e = 1.0";
  const energyThr = overview ? overview.energyThreshold.toFixed(1) : "policy";
  const marginCap = overview ? overview.crossQueueMarginCap.toFixed(2) : "policy";
  const highFloor = overview
    ? `${(overview.tiers.HIGH.thresholds.auto_min_p1 * 100).toFixed(0)}%`
    : "policy";
  const medFloor = overview
    ? `${(overview.tiers.MEDIUM.thresholds.auto_min_p1 * 100).toFixed(0)}%`
    : "policy";
  const lowFloor = overview
    ? `${(overview.tiers.LOW.thresholds.auto_min_p1 * 100).toFixed(0)}%`
    : "policy";

  return [
    {
      id: "classifier",
      code: "S0",
      title: `DistilBERT · ${intents}`,
      accentClass: "border-l-[var(--ink-primary)]",
      stroke: "var(--border-control)",
      icon: Cpu,
      ruleLabel: overview
        ? `Temperature scaling (T = ${overview.calibrationTemperature.toFixed(2)}) produces calibrated probabilities across ${overview.queueCount} queues.`
        : "Emits raw logits for Energy OOD scoring and calibrated probabilities for gating.",
      outcomeLabel: "Logits + Top-3 signals",
      outcomeTone: "neutral",
    },
    {
      id: "gate1",
      code: "G1",
      title: `Energy OOD (${energyT})`,
      accentClass: "border-l-[var(--verdict-escalate-border)]",
      stroke: "var(--verdict-escalate-border)",
      icon: ShieldAlert,
      ruleLabel: `Strict rule: E > ${energyThr} flags out-of-scope inputs immediately before downstream queue rules run.`,
      outcomeLabel: "HUMAN_ESCALATE (early exit)",
      outcomeTone: "escalate",
    },
    {
      id: "gate2",
      code: "G2",
      title: "Cross-Queue Conflict",
      accentClass: "border-l-[var(--verdict-assist-border)]",
      stroke: "var(--verdict-assist-border)",
      icon: GitBranch,
      ruleLabel: `Triggers when Top-1 and Top-2 queues differ and margin (p1 - p2) <= ${marginCap}. HIGH risk on either queue or p1 < assist_min_p1 escalates.`,
      outcomeLabel: "AGENT_ASSIST / HUMAN_ESCALATE",
      outcomeTone: "assist",
    },
    {
      id: "gate3",
      code: "G3",
      title: "Risk-Tier Thresholds",
      accentClass: "border-l-[var(--verdict-auto-border)]",
      stroke: "var(--verdict-auto-border)",
      icon: SlidersHorizontal,
      ruleLabel: `Auto-route p1 floors from routing_policy.json — HIGH: >= ${highFloor}, MEDIUM: >= ${medFloor}, LOW: >= ${lowFloor}.`,
      outcomeLabel: "AUTO_ROUTE / ASSIST / ESCALATE",
      outcomeTone: "auto",
    },
  ];
}

function outcomeBadgeClass(tone: StageSpec["outcomeTone"]): string {
  if (tone === "escalate") {
    return "border-[var(--verdict-escalate-border)] bg-[var(--verdict-escalate-bg)] text-[var(--verdict-escalate-fg)]";
  }
  if (tone === "assist") {
    return "border-[var(--verdict-assist-border)] bg-[var(--verdict-assist-bg)] text-[var(--verdict-assist-fg)]";
  }
  if (tone === "auto") {
    return "border-[var(--verdict-auto-border)] bg-[var(--verdict-auto-bg)] text-[var(--verdict-auto-fg)]";
  }
  return "border-[var(--border-hairline)] bg-[var(--bg-subtle)] text-[var(--ink-secondary)]";
}

function TraceConnector({
  stroke,
  delay,
  reducedMotion,
}: {
  stroke: string;
  delay: number;
  reducedMotion: boolean;
}) {
  return (
    <div aria-hidden="true" className="flex h-4 items-center pl-5">
      <svg width="2" height="16" viewBox="0 0 2 16" fill="none">
        <m.path
          d="M1 0V16"
          stroke={stroke}
          strokeWidth="1.5"
          initial={reducedMotion ? { pathLength: 1 } : { pathLength: 0 }}
          animate={{ pathLength: 1 }}
          transition={
            reducedMotion
              ? { duration: 0.1 }
              : { duration: 0.28, delay, ease: [0.22, 1, 0.36, 1] }
          }
        />
      </svg>
    </div>
  );
}

export function ArchitectureSchematicSvg({
  overview,
}: ArchitectureSchematicSvgProps) {
  const reducedMotion = Boolean(useReducedMotion());
  const stages = buildStages(overview);
  const [selectedId, setSelectedId] = useState<StageId>("gate1");
  const activeStage = stages.find((s) => s.id === selectedId) ?? stages[0];

  return (
    <section
      aria-label="3-gate routing architecture schematic"
      className="flex min-w-0 flex-col gap-2.5 rounded-[var(--radius-xs)] border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-3.5"
    >
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--border-hairline)] pb-2">
        <span className="font-mono-code text-[12px] font-semibold uppercase tracking-wide text-[var(--ink-secondary)]">
          Architecture Schematic
        </span>
        <span className="font-mono-code text-[12px] text-[var(--ink-muted)]">
          {overview ? `contracts v${overview.contractVersion}` : "contracts"}
        </span>
      </div>

      <div className="flex flex-col">
        {stages.map((stage, idx) => {
          const Icon = stage.icon;
          const isSelected = stage.id === selectedId;
          return (
            <div key={stage.id} className="flex flex-col">
              <button
                type="button"
                aria-pressed={isSelected}
                onClick={() => setSelectedId(stage.id)}
                className={cn(
                  "flex min-h-[46px] w-full items-center justify-between gap-2 rounded-[var(--radius-xs)] border border-l-[3px] px-2.5 py-2 text-left cursor-pointer",
                  stage.accentClass,
                  isSelected
                    ? "border-[var(--border-control)] bg-[var(--bg-subtle)]"
                    : "border-[var(--border-hairline)] bg-[var(--bg-canvas)] hover:border-[var(--border-control)]",
                )}
              >
                <div className="flex min-w-0 items-center gap-2">
                  <span className="font-mono-code text-[12px] text-[var(--ink-muted)] shrink-0">
                    {stage.code}
                  </span>
                  <Icon
                    className="h-3.5 w-3.5 shrink-0 text-[var(--ink-secondary)]"
                    aria-hidden="true"
                  />
                  <span className="text-xs font-semibold text-[var(--ink-primary)] truncate">
                    {stage.title}
                  </span>
                </div>
                <span className="font-mono-code text-[12px] text-[var(--ink-muted)] shrink-0">
                  {isSelected ? "ACTIVE" : "INSPECT"}
                </span>
              </button>

              {idx < stages.length - 1 ? (
                <TraceConnector
                  stroke={stage.stroke}
                  delay={idx * 0.08}
                  reducedMotion={reducedMotion}
                />
              ) : null}
            </div>
          );
        })}
      </div>

      <div className="mt-1 grid grid-cols-3 gap-1.5" aria-label="Possible routing outcomes">
        <span className="inline-flex items-center justify-center gap-1 rounded-[var(--radius-xs)] border border-[var(--verdict-auto-border)] bg-[var(--verdict-auto-bg)] px-1.5 py-1 font-mono-code text-[12px] font-medium text-[var(--verdict-auto-fg)]">
          <CheckCircle2 className="h-3 w-3 shrink-0" aria-hidden="true" />
          <span className="truncate">AUTO</span>
        </span>
        <span className="inline-flex items-center justify-center gap-1 rounded-[var(--radius-xs)] border border-[var(--verdict-assist-border)] bg-[var(--verdict-assist-bg)] px-1.5 py-1 font-mono-code text-[12px] font-medium text-[var(--verdict-assist-fg)]">
          <AlertTriangle className="h-3 w-3 shrink-0" aria-hidden="true" />
          <span className="truncate">ASSIST</span>
        </span>
        <span className="inline-flex items-center justify-center gap-1 rounded-[var(--radius-xs)] border border-[var(--verdict-escalate-border)] bg-[var(--verdict-escalate-bg)] px-1.5 py-1 font-mono-code text-[12px] font-medium text-[var(--verdict-escalate-fg)]">
          <ShieldAlert className="h-3 w-3 shrink-0" aria-hidden="true" />
          <span className="truncate">ESCALATE</span>
        </span>
      </div>

      <div
        aria-live="polite"
        data-testid="schematic-detail"
        className="flex flex-col gap-1.5 rounded-[var(--radius-xs)] border border-[var(--border-hairline)] bg-[var(--bg-subtle)] p-2.5 text-[12px]"
      >
        <div className="flex flex-wrap items-center justify-between gap-2">
          <span className="font-semibold text-[var(--ink-primary)]">
            {`${activeStage.code} · ${activeStage.title}`}
          </span>
          <span
            className={cn(
              "rounded-[var(--radius-xs)] border px-1.5 py-0.5 font-mono-code text-[12px]",
              outcomeBadgeClass(activeStage.outcomeTone),
            )}
          >
            {activeStage.outcomeLabel}
          </span>
        </div>
        <p className="leading-snug text-[var(--ink-secondary)]">
          {activeStage.ruleLabel}
        </p>
      </div>
    </section>
  );
}
