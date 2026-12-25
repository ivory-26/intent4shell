import { useState } from "react";
import * as m from "motion/react-m";
import { humanizeQueue } from "@/lib/humanize";
import { cn } from "@/lib/utils";
import type { PolicyConfig, QueueMap, RouteResponse } from "@/lib/types";

export interface GatePrecedenceStepperProps {
  response?: RouteResponse | null;
  policy?: PolicyConfig | null;
  queueMap?: QueueMap | null;
  preview?: boolean;
}

type NodeStatus = "pass" | "pass-out" | "block" | "escalate" | "assist" | "skipped" | "preview" | "out";

interface StepNode {
  id: "s0" | "g1" | "g2" | "g3" | "out";
  line1: string;
  line2: string;
  badge: string;
  status: NodeStatus;
  detail: string;
  ariaLabel: string;
}

function statusBorder(status: NodeStatus): string {
  if (status === "block" || status === "escalate") {
    return "border-[var(--verdict-escalate-border)] bg-[var(--verdict-escalate-bg)] text-[var(--verdict-escalate-fg)]";
  }
  if (status === "assist") {
    return "border-[var(--verdict-assist-border)] bg-[var(--verdict-assist-bg)] text-[var(--verdict-assist-fg)]";
  }
  if (status === "pass-out") {
    return "border-[var(--verdict-auto-border)] bg-[var(--verdict-auto-bg)] text-[var(--verdict-auto-fg)]";
  }
  if (status === "pass") {
    return "border-[var(--border-control)] bg-[var(--bg-surface)] text-[var(--ink-primary)]";
  }
  if (status === "skipped") {
    return "border-[var(--border-subtle)] bg-[var(--bg-subtle)] text-[var(--ink-muted)] opacity-60";
  }
  return "border-[var(--border-control)] bg-[var(--bg-surface)] text-[var(--ink-primary)]";
}

function buildNodes(
  response: RouteResponse | null | undefined,
  policy: PolicyConfig | null | undefined,
  queueMap: QueueMap | null | undefined,
  preview: boolean,
): { nodes: StepNode[]; tripGate: "g1" | "g2" | "none"; strokeColor: string } {
  const energyThr = policy?.oos_guardrail.energy_threshold;
  const conflictMargin = policy?.cross_queue_check.max_margin_for_dual_intent_flag;
  const highFloor = policy?.tier_thresholds.HIGH.auto_min_p1;
  const medFloor = policy?.tier_thresholds.MEDIUM.auto_min_p1;
  const lowFloor = policy?.tier_thresholds.LOW.auto_min_p1;

  if (preview || !response) {
    return {
      tripGate: "none",
      strokeColor: "var(--border-control)",
      nodes: [
        {
          id: "s0",
          line1: "S0 Input",
          line2: "DistilBERT",
          badge: "Ready",
          status: "preview",
          detail: "Tokenizes message and extracts calibrated probabilities plus raw logits.",
          ariaLabel: "S0 Input: Ready",
        },
        {
          id: "g1",
          line1: "G1 Scope",
          line2: "OOD Energy",
          badge: energyThr != null ? `<= ${energyThr.toFixed(1)}` : "Guardrail",
          status: "preview",
          detail:
            energyThr != null
              ? `Raw-logit Energy must stay <= ${energyThr.toFixed(2)} (otherwise bypasses G2 and G3 directly to Human Escalate).`
              : "Checks raw-logit Energy score against the contract OOS threshold.",
          ariaLabel: `G1 Scope OOD Energy: ${energyThr != null ? `limit ${energyThr.toFixed(1)}` : "Guardrail"}`,
        },
        {
          id: "g2",
          line1: "G2 Queue",
          line2: "Conflict",
          badge: conflictMargin != null ? `Δ <= ${conflictMargin.toFixed(2)}` : "Check",
          status: "preview",
          detail:
            conflictMargin != null
              ? `Checks whether top two candidates map to different teams within margin <= ${conflictMargin.toFixed(2)}.`
              : "Checks for cross-queue ambiguity between the top two candidate intents.",
          ariaLabel: "G2 Queue Conflict check",
        },
        {
          id: "g3",
          line1: "G3 Risk",
          line2: "Tier Gate",
          badge: highFloor != null ? `H ${(highFloor * 100).toFixed(0)}%` : "Policy",
          status: "preview",
          detail:
            highFloor != null && medFloor != null && lowFloor != null
              ? `Per-tier confidence floors: HIGH ${(highFloor * 100).toFixed(0)}%, MEDIUM ${(medFloor * 100).toFixed(0)}%, LOW ${(lowFloor * 100).toFixed(0)}%.`
              : "Applies tier-specific confidence, margin, and entropy thresholds.",
          ariaLabel: "G3 Risk Tier Gate thresholds",
        },
        {
          id: "out",
          line1: "OUT",
          line2: "Decision",
          badge: "3 Actions",
          status: "out",
          detail: "Outputs Auto-Route, Agent Assist, or Human Escalate with full trace.",
          ariaLabel: "OUT Decision",
        },
      ],
    };
  }

  const { signals, action, risk_tier: riskTier } = response;
  const g1Blocked = signals.oos_flagged;
  const g2Conflict = !g1Blocked && signals.cross_queue_conflict;
  const primaryQueue = response.queue.name || humanizeQueue(response.queue.id, queueMap);
  const altItem = response.top3.find((item) => item.queue_id !== response.queue.id);
  const altQueue = altItem ? humanizeQueue(altItem.queue_id, queueMap) : "Another queue";
  const tierFloor = policy?.tier_thresholds[riskTier]?.auto_min_p1;

  const tripGate: "g1" | "g2" | "none" = g1Blocked ? "g1" : g2Conflict ? "g2" : "none";
  const strokeColor =
    action === "AUTO_ROUTE"
      ? "var(--border-control)"
      : action === "AGENT_ASSIST"
        ? "var(--verdict-assist-border)"
        : "var(--verdict-escalate-border)";

  const g1Badge = g1Blocked ? "BLOCK · OOD" : "PASS";
  const g2Badge = g1Blocked
    ? "Skipped"
    : g2Conflict
      ? action === "AGENT_ASSIST"
        ? "ASSIST · CONFLICT"
        : "ESCALATE"
      : "PASS";
  const g2AssistFloor = policy?.tier_thresholds[riskTier]?.assist_min_p1;
  const g2LowP1 =
    (g2AssistFloor != null && signals.p1 < g2AssistFloor) ||
    response.reason_codes.some((c) => c.includes("LOW_P1") || c.includes("BELOW"));
  const g2Detail = g1Blocked
    ? "Skipped after Gate 1 OOD early exit."
    : g2Conflict
      ? action === "AGENT_ASSIST"
        ? `Top candidates span ${primaryQueue} and ${altQueue} (margin ${signals.margin.toFixed(2)}); no High-risk queue and confidence >= ${g2AssistFloor != null ? `${(g2AssistFloor * 100).toFixed(0)}%` : "assist floor"}, so routed to Agent Assist.`
        : `Top candidates span ${primaryQueue} and ${altQueue} (margin ${signals.margin.toFixed(2)}). ${g2LowP1 ? `Escalated because confidence (${(signals.p1 * 100).toFixed(1)}%) is below the assist floor${g2AssistFloor != null ? ` (${(g2AssistFloor * 100).toFixed(0)}%)` : ""}.` : "Escalated because a candidate queue is High-risk."}`
      : `No cross-queue conflict detected (${primaryQueue}).`;
  const g3Badge =
    g1Blocked || g2Conflict
      ? "Skipped"
      : action === "AUTO_ROUTE"
        ? "PASS"
        : action === "AGENT_ASSIST"
          ? "ASSIST"
          : "ESCALATE";
  const outLabel =
    action === "AUTO_ROUTE"
      ? "Auto-Route"
      : action === "AGENT_ASSIST"
        ? "Agent Assist"
        : "Escalate";

  return {
    tripGate,
    strokeColor,
    nodes: [
      {
        id: "s0",
        line1: "S0 Input",
        line2: `${response.model === "tuned" ? "Calibrated" : "Raw Rung 0"}`,
        badge: `${(signals.p1 * 100).toFixed(0)}%`,
        status: "preview",
        detail: `Candidate destination: ${primaryQueue} (${riskTier} risk). Top-1 confidence: ${(signals.p1 * 100).toFixed(1)}%.`,
        ariaLabel: `S0 Input: ${(signals.p1 * 100).toFixed(0)} percent`,
      },
      {
        id: "g1",
        line1: "G1 Scope",
        line2: "OOD Energy",
        badge: g1Badge,
        status: g1Blocked ? "block" : "pass",
        detail:
          energyThr != null
            ? `Energy ${signals.energy_score.toFixed(2)} vs limit <= ${energyThr.toFixed(2)}. ${g1Blocked ? "Bypassed G2 and G3 directly to Human Escalate." : "Message is in-domain."}`
            : `Energy ${signals.energy_score.toFixed(2)}.`,
        ariaLabel: `G1 Energy OOD: ${g1Badge}`,
      },
      {
        id: "g2",
        line1: "G2 Queue",
        line2: "Conflict",
        badge: g2Badge,
        status: g1Blocked
          ? "skipped"
          : g2Conflict
            ? action === "AGENT_ASSIST"
              ? "assist"
              : "escalate"
            : "pass",
        detail: g2Detail,
        ariaLabel: `G2 Queue Conflict: ${g2Badge}`,
      },
      {
        id: "g3",
        line1: "G3 Risk",
        line2: `${riskTier} Tier`,
        badge: g3Badge,
        status:
          g1Blocked || g2Conflict
            ? "skipped"
            : action === "AUTO_ROUTE"
              ? "pass"
              : action === "AGENT_ASSIST"
                ? "assist"
                : "escalate",
        detail:
          g1Blocked || g2Conflict
            ? "Skipped after an earlier gate exited."
            : `Destination: ${primaryQueue} (${riskTier}). Confidence ${(signals.p1 * 100).toFixed(1)}%${tierFloor != null ? ` vs ${(tierFloor * 100).toFixed(0)}% auto-route floor` : ""}.`,
        ariaLabel: `G3 Risk Tier: ${g3Badge}`,
      },
      {
        id: "out",
        line1: "OUT",
        line2: outLabel,
        badge: response.needs_review ? "Review" : "Clear",
        status:
          action === "AUTO_ROUTE"
            ? "pass-out"
            : action === "AGENT_ASSIST"
              ? "assist"
              : "escalate",
        detail: `Final verdict: ${outLabel} for ${primaryQueue}.`,
        ariaLabel: `OUT: ${outLabel}`,
      },
    ],
  };
}

/**
 * Custom 3-gate precedence stepper:
 * - Desktop (md+): horizontal SVG spine with animated signal trace and 36px early-exit bypass track.
 * - Mobile (<md): vertical left-spine timeline for zero horizontal overflow at 360px.
 */
export function GatePrecedenceStepper({
  response,
  policy,
  queueMap,
  preview = false,
}: GatePrecedenceStepperProps) {
  const [selectedId, setSelectedId] = useState<StepNode["id"] | null>(null);
  const { nodes, tripGate, strokeColor } = buildNodes(response, policy, queueMap, preview);
  const activeNode = nodes.find((n) => n.id === selectedId) ?? null;

  // Desktop SVG coordinates across 680px viewBox
  const mainSpineD = "M 68 38 L 612 38";
  const g1BypassD = "M 204 38 L 204 82 L 612 82 L 612 58";
  const g2BypassD = "M 340 38 L 340 82 L 612 82 L 612 58";

  const tracePath =
    tripGate === "g1"
      ? "M 68 38 L 204 38 L 204 82 L 612 82 L 612 58"
      : tripGate === "g2"
        ? "M 68 38 L 340 38 L 340 82 L 612 82 L 612 58"
        : mainSpineD;

  return (
    <section
      aria-label="3-gate routing precedence stepper"
      className="relative rounded-[2px] border border-[var(--border-subtle)] bg-[var(--bg-surface)] p-3"
    >
      <div className="mb-2 flex items-center justify-between gap-2">
        <h2 className="text-xs font-semibold uppercase tracking-wide text-[var(--ink-secondary)]">
          {preview ? "Live Pipeline Preview" : "3-Gate Precedence Trace"}
        </h2>
        <span className="font-mono-code text-[11px] text-[var(--ink-muted)]">
          Click any gate for rules
        </span>
      </div>

      {/* Desktop horizontal spine */}
      <div className="hidden overflow-x-auto md:block">
        <div className="relative min-w-[640px] pb-2">
          <svg
            viewBox="0 0 680 96"
            className="pointer-events-none block h-[96px] w-full"
            aria-hidden="true"
          >
            {/* Base rails */}
            <path d={mainSpineD} fill="none" stroke="var(--border-subtle)" strokeWidth="1.5" />
            <path
              d={g1BypassD}
              fill="none"
              stroke="var(--border-subtle)"
              strokeWidth="1"
              strokeDasharray="3 4"
            />
            <path
              d={g2BypassD}
              fill="none"
              stroke="var(--border-subtle)"
              strokeWidth="1"
              strokeDasharray="3 4"
            />

            {/* Animated active signal path */}
            {!preview && response ? (
              <m.path
                key={`${response.request_id}-${tripGate}-${response.action}`}
                d={tracePath}
                fill="none"
                stroke={strokeColor}
                strokeWidth="2.25"
                initial={{ pathLength: 0 }}
                animate={{ pathLength: 1 }}
                transition={{ duration: 0.25, ease: [0.22, 1, 0.36, 1] }}
              />
            ) : null}
          </svg>

          {/* Interactive buttons overlaid on spine coordinates */}
          <div className="absolute inset-x-0 top-1 grid grid-cols-5 gap-2 px-1">
            {nodes.map((node) => {
              const isOpen = selectedId === node.id;
              return (
                <button
                  key={node.id}
                  type="button"
                  aria-label={node.ariaLabel}
                  aria-expanded={isOpen}
                  onClick={() => setSelectedId((prev) => (prev === node.id ? null : node.id))}
                  className={cn(
                    "flex min-h-[56px] w-full cursor-pointer flex-col items-center justify-center rounded-[2px] border px-1.5 py-1 text-center outline-hidden transition-colors motion-reduce:transition-none focus-visible:ring-2 focus-visible:ring-[var(--focus-ring)]",
                    statusBorder(node.status),
                    isOpen && "ring-1 ring-[var(--ink-primary)]",
                  )}
                >
                  <span className="text-[11px] font-semibold leading-tight">
                    {node.line1}
                  </span>
                  <span className="text-[10px] leading-tight opacity-85">
                    {node.line2}
                  </span>
                  <span className="mt-0.5 font-mono-code text-[10px] font-semibold leading-tight">
                    {node.badge}
                  </span>
                </button>
              );
            })}
          </div>

          {tripGate === "g1" ? (
            <span
              data-testid="oos-early-exit-spur"
              className="mt-[-22px] ml-[32%] inline-block font-mono-code text-[10px] font-medium text-[var(--verdict-escalate-fg)]"
            >
              OOD early exit bypasses G2 &amp; G3
            </span>
          ) : tripGate === "g2" ? (
            <span
              data-testid="conflict-early-exit-spur"
              className={cn(
                "mt-[-22px] ml-[44%] inline-block font-mono-code text-[10px] font-medium",
                response?.action === "AGENT_ASSIST"
                  ? "text-[var(--verdict-assist-fg)]"
                  : "text-[var(--verdict-escalate-fg)]",
              )}
            >
              {response?.action === "AGENT_ASSIST"
                ? "Cross-queue conflict -> Agent Assist"
                : "Cross-queue conflict bypasses G3"}
            </span>
          ) : null}
        </div>
      </div>

      {/* Mobile vertical timeline */}
      <ol className="flex flex-col border-l border-[var(--border-control)] pl-3 md:hidden">
        {nodes.map((node) => {
          const isOpen = selectedId === node.id;
          return (
            <li key={node.id} className="relative py-1">
              <button
                type="button"
                aria-label={node.ariaLabel}
                aria-expanded={isOpen}
                onClick={() => setSelectedId((prev) => (prev === node.id ? null : node.id))}
                className={cn(
                  "flex min-h-[44px] w-full cursor-pointer items-center justify-between gap-2 rounded-[2px] border px-2.5 py-1.5 text-left outline-hidden focus-visible:ring-2 focus-visible:ring-[var(--focus-ring)]",
                  statusBorder(node.status),
                )}
              >
                <span className="text-xs font-medium">{`${node.line1} · ${node.line2}`}</span>
                <span className="font-mono-code text-[11px] font-semibold">{node.badge}</span>
              </button>
            </li>
          );
        })}
      </ol>

      {/* Accessible detail popover */}
      {activeNode ? (
        <div
          role="region"
          aria-label={`${activeNode.line1} rule details`}
          className="mt-2 rounded-[2px] border border-[var(--border-control)] bg-[var(--bg-subtle)] px-3 py-2 text-xs text-[var(--ink-primary)]"
        >
          <span className="font-semibold">{`${activeNode.line1} ${activeNode.line2}: `}</span>
          <span className="text-[var(--ink-secondary)]">{activeNode.detail}</span>
        </div>
      ) : null}
    </section>
  );
}
