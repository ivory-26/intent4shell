import {
  AlertTriangle,
  CheckCircle2,
  Cpu,
  GitBranch,
  ShieldAlert,
  ShieldCheck,
  SlidersHorizontal,
  XOctagon,
} from "lucide-react";
import * as m from "motion/react-m";
import { useReducedMotion } from "motion/react";
import {
  Popover,
  PopoverContent,
  PopoverTrigger,
} from "@/components/ui/popover";
import { cn } from "@/lib/utils";
import type { PolicyConfig, RouteResponse, RoutingAction } from "@/lib/types";

export interface RoutingPipelineSvgProps {
  response: RouteResponse;
  policy: PolicyConfig | null;
}

type GateTone = "neutral" | "pass" | "hold" | "block" | "dim";

interface ToneStyle {
  border: string;
  bg: string;
  fg: string;
  stroke: string;
}

const TONE_STYLES: Record<GateTone, ToneStyle> = {
  neutral: {
    border: "border-[var(--border-hairline)]",
    bg: "bg-[var(--bg-surface)]",
    fg: "text-[var(--ink-primary)]",
    stroke: "var(--border-control)",
  },
  pass: {
    border: "border-[var(--verdict-auto-border)]",
    bg: "bg-[var(--verdict-auto-bg)]",
    fg: "text-[var(--verdict-auto-fg)]",
    stroke: "var(--verdict-auto-border)",
  },
  hold: {
    border: "border-[var(--verdict-assist-border)]",
    bg: "bg-[var(--verdict-assist-bg)]",
    fg: "text-[var(--verdict-assist-fg)]",
    stroke: "var(--verdict-assist-border)",
  },
  block: {
    border: "border-[var(--verdict-escalate-border)]",
    bg: "bg-[var(--verdict-escalate-bg)]",
    fg: "text-[var(--verdict-escalate-fg)]",
    stroke: "var(--verdict-escalate-border)",
  },
  dim: {
    border: "border-dashed border-[var(--border-hairline)]",
    bg: "bg-[var(--bg-subtle)]",
    fg: "text-[var(--ink-muted)]",
    stroke: "var(--border-hairline)",
  },
};

function actionTone(action: RoutingAction): GateTone {
  if (action === "AUTO_ROUTE") return "pass";
  if (action === "AGENT_ASSIST") return "hold";
  return "block";
}

function actionBadgeLabel(action: RoutingAction): string {
  if (action === "AUTO_ROUTE") return "AUTO";
  if (action === "AGENT_ASSIST") return "ASSIST";
  return "ESCALATE";
}

function ConnectorLine({
  d,
  arrowD,
  w,
  h,
  stroke,
  delay,
  dashed,
  reducedMotion,
  className,
}: {
  d: string;
  arrowD: string;
  w: number;
  h: number;
  stroke: string;
  delay: number;
  dashed: boolean;
  reducedMotion: boolean;
  className: string;
}) {
  return (
    <svg width={w} height={h} viewBox={`0 0 ${w} ${h}`} fill="none" className={className}>
      <m.path
        d={d}
        stroke={stroke}
        strokeWidth="1.5"
        strokeDasharray={dashed ? "3 3" : undefined}
        initial={reducedMotion ? { pathLength: 1, opacity: 0.4 } : { pathLength: 0, opacity: 0.3 }}
        animate={{ pathLength: 1, opacity: 1 }}
        transition={reducedMotion ? { duration: 0.15 } : { duration: 0.32, delay, ease: [0.22, 1, 0.36, 1] }}
      />
      <m.path
        d={arrowD}
        stroke={stroke}
        strokeWidth="1.5"
        strokeLinecap="square"
        initial={{ opacity: reducedMotion ? 0.4 : 0 }}
        animate={{ opacity: 1 }}
        transition={reducedMotion ? { duration: 0.15 } : { duration: 0.18, delay: delay + 0.18 }}
      />
    </svg>
  );
}

function Connector({
  stroke,
  delay,
  dashed = false,
  reducedMotion,
}: {
  stroke: string;
  delay: number;
  dashed?: boolean;
  reducedMotion: boolean;
}) {
  return (
    <div aria-hidden="true" className="flex shrink-0 items-center justify-center md:w-6 md:self-center">
      <ConnectorLine d="M0 8H20" arrowD="M16 4L21 8L16 12" w={24} h={16} stroke={stroke} delay={delay} dashed={dashed} reducedMotion={reducedMotion} className="hidden md:block" />
      <ConnectorLine d="M8 0V20" arrowD="M4 16L8 21L12 16" w={16} h={24} stroke={stroke} delay={delay} dashed={dashed} reducedMotion={reducedMotion} className="block md:hidden" />
    </div>
  );
}

interface GatePopoverRow {
  label: string;
  value: string;
  threshold?: string;
}

function PipelineNode({
  stepLabel,
  title,
  badge,
  detail,
  tone,
  icon: Icon,
  dimmed = false,
  rows,
  note,
}: {
  stepLabel: string;
  title: string;
  badge: string;
  detail: string;
  tone: GateTone;
  icon: typeof Cpu;
  dimmed?: boolean;
  rows: GatePopoverRow[];
  note: string;
}) {
  const style = TONE_STYLES[tone];

  return (
    <Popover>
      <PopoverTrigger asChild>
        <button
          type="button"
          className={cn(
            "flex min-h-[68px] w-full flex-col justify-between gap-1.5 rounded-[var(--radius-xs)] border p-2.5 text-left cursor-pointer focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--focus-ring)]",
            style.border,
            style.bg,
            dimmed && "opacity-45",
          )}
          aria-label={`${title}: ${badge}. Press Enter for live threshold details.`}
        >
          <div className="flex w-full items-center justify-between gap-1">
            <span className="font-mono-code text-[12px] text-[var(--ink-muted)]">
              {stepLabel}
            </span>
            <span
              className={cn(
                "inline-flex items-center gap-1 font-mono-code text-[12px] font-medium whitespace-nowrap",
                style.fg,
              )}
            >
              <Icon className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
              <span>{badge}</span>
            </span>
          </div>
          <div className="flex flex-col gap-0.5">
            <span className="text-xs font-semibold text-[var(--ink-primary)] leading-tight">
              {title}
            </span>
            <span className="font-mono-code text-[12px] text-[var(--ink-secondary)] leading-tight truncate">
              {detail}
            </span>
          </div>
        </button>
      </PopoverTrigger>
      <PopoverContent align="start">
        <div className="flex flex-col gap-2">
          <div className="flex items-center justify-between border-b border-[var(--border-hairline)] pb-1.5">
            <span className="font-semibold text-[var(--ink-primary)]">
              {title}
            </span>
            <span className={cn("font-mono-code font-medium", style.fg)}>
              {badge}
            </span>
          </div>
          <dl className="flex flex-col gap-1.5">
            {rows.map((row) => (
              <div
                key={row.label}
                className="flex items-baseline justify-between gap-3"
              >
                <dt className="text-[var(--ink-secondary)]">{row.label}</dt>
                <dd className="font-mono-code text-right text-[var(--ink-primary)]">
                  {row.value}
                  {row.threshold ? (
                    <span className="text-[var(--ink-muted)]">
                      {` / ${row.threshold}`}
                    </span>
                  ) : null}
                </dd>
              </div>
            ))}
          </dl>
          <p className="border-t border-[var(--border-hairline)] pt-1.5 text-[12px] leading-snug text-[var(--ink-muted)]">
            {note}
          </p>
        </div>
      </PopoverContent>
    </Popover>
  );
}

export function RoutingPipelineSvg({
  response,
  policy,
}: RoutingPipelineSvgProps) {
  const reducedMotion = Boolean(useReducedMotion());
  const { signals, reason_codes, action, risk_tier, top3, model, latency_ms } =
    response;

  const isOosBlocked =
    signals.oos_flagged ||
    reason_codes.includes("HUMAN_ESCALATE_OOS_HIGH_ENERGY");

  const hasCrossQueueEscalate =
    reason_codes.includes("HUMAN_ESCALATE_CROSS_QUEUE_HIGH_RISK") ||
    reason_codes.includes("HUMAN_ESCALATE_CROSS_QUEUE_BELOW_ASSIST_FLOOR");
  const hasCrossQueueAssist = reason_codes.includes(
    "AGENT_ASSIST_CROSS_QUEUE_CONFLICT",
  );
  const isCrossQueueTriggered =
    !isOosBlocked &&
    (signals.cross_queue_conflict ||
      hasCrossQueueEscalate ||
      hasCrossQueueAssist);

  const energyThreshold = policy?.oos_guardrail.energy_threshold ?? null;
  const dualMarginCap =
    policy?.cross_queue_check.max_margin_for_dual_intent_flag ?? null;
  const tierThresholds = policy?.tier_thresholds[risk_tier] ?? null;

  const top1Queue = top3[0]?.queue_id ?? response.queue.id;
  const top2Queue = top3[1]?.queue_id ?? "—";

  const gate1Tone: GateTone = isOosBlocked ? "block" : "pass";
  const gate1Badge = isOosBlocked ? "BLOCK · OOD" : "PASS";
  const gate1Icon = isOosBlocked ? XOctagon : ShieldCheck;

  const gate2Tone: GateTone = isOosBlocked
    ? "dim"
    : hasCrossQueueEscalate
      ? "block"
      : hasCrossQueueAssist || signals.cross_queue_conflict
        ? "hold"
        : "pass";
  const gate2Badge = isOosBlocked
    ? "SKIPPED"
    : hasCrossQueueEscalate
      ? "ESCALATE"
      : hasCrossQueueAssist || signals.cross_queue_conflict
        ? "HOLD"
        : "PASS";
  const gate2Icon = isOosBlocked
    ? GitBranch
    : hasCrossQueueEscalate
      ? ShieldAlert
      : hasCrossQueueAssist || signals.cross_queue_conflict
        ? AlertTriangle
        : CheckCircle2;

  const gate3Tone: GateTone =
    isOosBlocked || isCrossQueueTriggered ? "dim" : actionTone(action);
  const gate3Badge =
    isOosBlocked || isCrossQueueTriggered
      ? "SKIPPED"
      : action === "AUTO_ROUTE"
        ? "PASS"
        : action === "AGENT_ASSIST"
          ? "HOLD"
          : "ESCALATE";
  const gate3Icon =
    isOosBlocked || isCrossQueueTriggered
      ? SlidersHorizontal
      : action === "AUTO_ROUTE"
        ? CheckCircle2
        : action === "AGENT_ASSIST"
          ? AlertTriangle
          : ShieldAlert;

  const verdictTone = actionTone(action);
  const verdictBadge = actionBadgeLabel(action);
  const verdictIcon =
    action === "AUTO_ROUTE"
      ? CheckCircle2
      : action === "AGENT_ASSIST"
        ? AlertTriangle
        : ShieldAlert;

  const modelLabel = model === "tuned" ? "Tuned" : "Baseline";

  return (
    <section
      aria-label="3-gate routing pipeline schematic"
      className="rounded-[var(--radius-xs)] border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-3"
    >
      <div className="mb-2.5 flex flex-wrap items-center justify-between gap-2">
        <h2 className="text-xs font-semibold uppercase tracking-wide text-[var(--ink-secondary)]">
          3-Gate Routing Precedence
        </h2>
        <span className="font-mono-code text-[12px] text-[var(--ink-muted)]">
          Select any node to inspect policy thresholds
        </span>
      </div>

      <div className="flex flex-col md:flex-row md:items-stretch">
        <div className="md:min-w-0 md:flex-1">
          <PipelineNode
            stepLabel="S0"
            title="DistilBERT"
            badge={modelLabel}
            detail={`${latency_ms.toFixed(1)} ms`}
            tone="neutral"
            icon={Cpu}
            rows={[
              { label: "Active model", value: response.model_version },
              { label: "Runtime", value: response.runtime_used },
              { label: "Latency", value: `${latency_ms.toFixed(1)} ms` },
              { label: "Policy", value: response.policy_version },
            ]}
            note="Fine-tuned DistilBERT backbone emitting calibrated 77-class logits and runtime latency."
          />
        </div>

        <Connector
          stroke={TONE_STYLES[gate1Tone].stroke}
          delay={0}
          reducedMotion={reducedMotion}
        />

        <div className="md:min-w-0 md:flex-1">
          <PipelineNode
            stepLabel="G1"
            title="Energy OOD"
            badge={gate1Badge}
            detail={`E ${signals.energy_score.toFixed(2)}`}
            tone={gate1Tone}
            icon={gate1Icon}
            rows={[
              {
                label: "Energy score",
                value: signals.energy_score.toFixed(2),
                threshold:
                  energyThreshold !== null
                    ? `<= ${energyThreshold.toFixed(2)}`
                    : "policy unavailable",
              },
              {
                label: "OOS flagged",
                value: signals.oos_flagged ? "true" : "false",
              },
              {
                label: "Rule",
                value: "Strict E > threshold",
              },
            ]}
            note="Gate 1 evaluates raw-logit Helmholtz energy. Exceeding the policy threshold triggers an immediate early exit to HUMAN_ESCALATE."
          />
        </div>

        <Connector
          stroke={isOosBlocked ? "var(--border-hairline)" : TONE_STYLES[gate2Tone].stroke}
          delay={0.08}
          dashed={isOosBlocked}
          reducedMotion={reducedMotion}
        />

        <div className="md:min-w-0 md:flex-1">
          <PipelineNode
            stepLabel="G2"
            title="Cross-Queue"
            badge={gate2Badge}
            detail={`${top1Queue.slice(0, 8)} / ${top2Queue.slice(0, 8)}`}
            tone={gate2Tone}
            icon={gate2Icon}
            dimmed={isOosBlocked}
            rows={[
              { label: "Top-1 queue", value: top1Queue },
              { label: "Top-2 queue", value: top2Queue },
              {
                label: "Margin (p1 - p2)",
                value: signals.margin.toFixed(3),
                threshold:
                  dualMarginCap !== null
                    ? `> ${dualMarginCap.toFixed(2)}`
                    : "policy unavailable",
              },
              {
                label: "Conflict flag",
                value: signals.cross_queue_conflict ? "true" : "false",
              },
            ]}
            note="Gate 2 checks whether Top-1 and Top-2 intents land in different queues within the policy margin cap."
          />
        </div>

        <Connector
          stroke={
            isOosBlocked || isCrossQueueTriggered
              ? "var(--border-hairline)"
              : TONE_STYLES[gate3Tone].stroke
          }
          delay={0.16}
          dashed={isOosBlocked || isCrossQueueTriggered}
          reducedMotion={reducedMotion}
        />

        <div className="md:min-w-0 md:flex-1">
          <PipelineNode
            stepLabel="G3"
            title="Tier Thresholds"
            badge={gate3Badge}
            detail={`p1 ${(signals.p1 * 100).toFixed(0)}%`}
            tone={gate3Tone}
            icon={gate3Icon}
            dimmed={isOosBlocked || isCrossQueueTriggered}
            rows={[
              {
                label: "p1 confidence",
                value: `${(signals.p1 * 100).toFixed(1)}%`,
                threshold: tierThresholds
                  ? `>= ${(tierThresholds.auto_min_p1 * 100).toFixed(0)}%`
                  : undefined,
              },
              {
                label: "Margin",
                value: signals.margin.toFixed(3),
                threshold: tierThresholds
                  ? `>= ${tierThresholds.auto_min_margin.toFixed(2)}`
                  : undefined,
              },
              {
                label: "Norm. entropy",
                value: signals.entropy_norm.toFixed(3),
                threshold: tierThresholds
                  ? `<= ${tierThresholds.auto_max_entropy.toFixed(2)}`
                  : undefined,
              },
              {
                label: "Assist floor",
                value: tierThresholds
                  ? `${(tierThresholds.assist_min_p1 * 100).toFixed(0)}%`
                  : "—",
              },
            ]}
            note={`Gate 3 enforces the ${risk_tier}-risk tier thresholds from /v1/policy for the predicted Top-1 queue.`}
          />
        </div>

        <Connector
          stroke={TONE_STYLES[verdictTone].stroke}
          delay={0.24}
          reducedMotion={reducedMotion}
        />

        <div className="md:min-w-0 md:flex-1">
          <PipelineNode
            stepLabel="OUT"
            title="Verdict"
            badge={verdictBadge}
            detail={risk_tier}
            tone={verdictTone}
            icon={verdictIcon}
            rows={[
              { label: "Action", value: action },
              { label: "Risk tier", value: risk_tier },
              { label: "Queue", value: response.queue.name },
              { label: "Reason codes", value: reason_codes.join(", ") },
            ]}
            note={response.explanation}
          />
        </div>
      </div>

      {isOosBlocked ? (
        <div
          className="mt-2.5 flex items-center gap-2 rounded-[var(--radius-xs)] border border-[var(--verdict-escalate-border)] bg-[var(--verdict-escalate-bg)] px-2.5 py-1.5 text-[12px] text-[var(--verdict-escalate-fg)]"
          data-testid="oos-early-exit-spur"
        >
          <XOctagon className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
          <span className="font-mono-code font-medium">
            EARLY-EXIT SPUR · Gate 1 OOD bypasses Gates 2 &amp; 3 directly to HUMAN_ESCALATE
          </span>
        </div>
      ) : null}

      {isCrossQueueTriggered ? (
        <div
          className={cn(
            "mt-2.5 flex items-center gap-2 rounded-[var(--radius-xs)] border px-2.5 py-1.5 text-[12px]",
            hasCrossQueueEscalate
              ? "border-[var(--verdict-escalate-border)] bg-[var(--verdict-escalate-bg)] text-[var(--verdict-escalate-fg)]"
              : "border-[var(--verdict-assist-border)] bg-[var(--verdict-assist-bg)] text-[var(--verdict-assist-fg)]",
          )}
          data-testid="cross-queue-spur"
        >
          <AlertTriangle className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
          <span className="font-mono-code font-medium">
            {hasCrossQueueEscalate
              ? "CROSS-QUEUE SPUR · HIGH-risk or low-confidence conflict bypasses Gate 3 to HUMAN_ESCALATE"
              : "CROSS-QUEUE SPUR · Dual-intent conflict routed to AGENT_ASSIST"}
          </span>
        </div>
      ) : null}
    </section>
  );
}
