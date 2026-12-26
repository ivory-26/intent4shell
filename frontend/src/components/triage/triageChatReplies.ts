import { humanizeQueue } from "@/lib/humanize";
import type { QueueMap, RouteResponse, RoutingAction } from "@/lib/types";
import type { HandlingSource } from "@/components/triage/triageChat.types";

const FALLBACK_QUEUE_LABEL = "Support";
const FALLBACK_REPLY =
  "Thank you for reaching out. Your message has been received and a support specialist will review it shortly.";

const VALID_ACTIONS = new Set<RoutingAction>([
  "AUTO_ROUTE",
  "AGENT_ASSIST",
  "HUMAN_ESCALATE",
]);

// Narrow classic pre-LLM menu triggers: matches bare greetings/help requests so
// real banking issues always get full routing replies while greetings show the menu.
const CLASSIC_MENU_RE =
  /^(?:hi|hello|hey|good\s+(?:morning|afternoon|evening)|help|menu|start|options|what\s+can\s+you\s+do)[!.?,\s]*$/i;

export const CLASSIC_MENU_REPLY =
  "Welcome to Banking Support. I can connect you with the right team for: Cards & PINs, Transfers & Payments, Account Access & Security, Disputes & Fraud, ATM & Cash, or Fees & Statements. Please briefly describe your issue so I can direct your request.";

const NEGATED_REASON_REPLIES: Record<string, string> = {
  empty_or_whitespace:
    "Please enter a brief banking question so I can connect you with the right support team.",
  control_characters:
    "Your message contained unsupported characters. Please resend your banking question as plain text.",
  prompt_injection:
    "I can only help with banking support questions. Please describe your account, card, transfer, or payment issue.",
  gibberish_symbols:
    "I could not read that message. Please describe your banking question using a few words.",
  gibberish_repeated:
    "I could not read that message. Please describe your banking issue briefly in plain words.",
};

/** Returns true for bare greetings/menu requests eligible for classic pre-LLM menu copy. */
export function isClassicMenuGreeting(text: string | null | undefined): boolean {
  if (typeof text !== "string") return false;
  return CLASSIC_MENU_RE.test(text.trim());
}

/**
 * Derives an accurate Inspector handling-source badge from the response's
 * `runtime_used` field so stub, PyTorch bench, and ONNX runs never misreport provenance.
 */
export function deriveHandlingSource(
  runtimeUsed: string | null | undefined,
  customerText?: string | null,
): HandlingSource {
  if (isClassicMenuGreeting(customerText)) return "classic_menu";
  if (runtimeUsed === "onnx_fp32" || runtimeUsed === "onnx_int8") return "onnx_local";
  if (runtimeUsed === "pytorch") return "pytorch_local";
  if (runtimeUsed === "stub") return "stub_local";
  return "model_local";
}

/**
 * Returns deterministic, customer-safe refusal copy when the offline pre-guard
 * negates junk, control-char, or injection inputs prior to model inference.
 */
export function buildNegatedGuardReply(
  guardReason?: string | null,
  fallbackMessage?: string | null,
): string {
  if (guardReason && guardReason in NEGATED_REASON_REPLIES) {
    return NEGATED_REASON_REPLIES[guardReason];
  }
  const cleanFallback = typeof fallbackMessage === "string" ? fallbackMessage.trim() : "";
  if (cleanFallback) return cleanFallback;
  return NEGATED_REASON_REPLIES.gibberish_symbols;
}

/**
 * Resolves a safe, human-readable queue name from the API response and frozen
 * `queue_map.json`. Never exposes raw snake_case IDs when a display name exists.
 */
function resolveCustomerQueueName(
  result: RouteResponse,
  queueMap?: QueueMap | null,
): string {
  const fromResponse = typeof result.queue?.name === "string" ? result.queue.name.trim() : "";
  if (fromResponse) return fromResponse;

  const queueId = typeof result.queue?.id === "string" ? result.queue.id.trim() : "";
  if (!queueId) return FALLBACK_QUEUE_LABEL;

  const humanized = humanizeQueue(queueId, queueMap);
  return humanized === "—" ? FALLBACK_QUEUE_LABEL : humanized;
}

/**
 * Builds a deterministic, customer-safe support reply from a live routing verdict.
 *
 * Security & trust invariants:
 * - Zero external API or LLM calls.
 * - Derives strictly from decision action (`review_recommendation` / `action`),
 *   queue name, risk tier, `needs_review`, and gate boolean flags.
 * - Never fabricates account mutations (refunds, card locks, fee waivers) or ETAs.
 * - Never leaks internal ML terms (logits, energy, entropy, softmax, confidence,
 *   temperature) into customer-facing chat copy; those belong only in the Inspector.
 */
export function buildCustomerSupportReply(
  result: RouteResponse | null | undefined,
  queueMap?: QueueMap | null,
  customerText?: string | null,
): string {
  // Show classic pre-LLM menu copy for bare greetings while the Inspector still shows model telemetry.
  if (isClassicMenuGreeting(customerText)) {
    return CLASSIC_MENU_REPLY;
  }

  // Guard malformed or partial payloads so the chat thread never crashes on unexpected shapes.
  if (!result || typeof result !== "object") {
    return FALLBACK_REPLY;
  }

  // Prefer review_recommendation when valid, falling back to action per contract v1.1.0 parity.
  const rawDecision = result.review_recommendation ?? result.action;
  if (typeof rawDecision !== "string" || !VALID_ACTIONS.has(rawDecision as RoutingAction)) {
    return FALLBACK_REPLY;
  }
  const decision = rawDecision as RoutingAction;
  const queueName = resolveCustomerQueueName(result, queueMap);
  const oosFlagged = Boolean(result.signals?.oos_flagged);
  const conflictFlagged = Boolean(result.signals?.cross_queue_conflict);
  const isHighRisk = result.risk_tier === "HIGH";
  const needsReview = Boolean(result.needs_review);

  // Gate 1 (OOS) always precedes queue routing: guide the customer to rephrase banking topics.
  if (decision === "HUMAN_ESCALATE" && oosFlagged) {
    return "I can only assist with banking support requests, and I could not match your message to a banking topic. Please rephrase your account, card, transfer, or payment question, or wait for a human specialist if you still need help.";
  }

  // Direct automated routing applies only when all gates passed and no review flag is set.
  if (decision === "AUTO_ROUTE" && !needsReview) {
    return `Thanks for contacting Banking Support. I have routed your request directly to our ${queueName} team for fast handling, and no additional details are needed right now. Our team will follow up through your account channel if anything else is needed.`;
  }

  // Agent assist keeps the customer informed that a specialist reviews pre-filled context.
  if (decision === "AGENT_ASSIST") {
    if (conflictFlagged) {
      return `Thank you for sharing those details. Your message appears to involve more than one banking area, so a support specialist is reviewing it with context for our ${queueName} team to make sure it reaches the right place. Please do not share passwords, PINs, or full card numbers here.`;
    }
    return `Thank you for reaching out. A support specialist is reviewing your request with context prepared for our ${queueName} team so you receive an accurate response. Please stay nearby in case they ask one quick follow-up question.`;
  }

  // High-risk or cross-queue escalation prioritizes immediate handoff to a senior human specialist.
  if (isHighRisk && conflictFlagged) {
    return `Because your message touches a security-sensitive banking matter across more than one area, I am prioritizing an immediate transfer to a senior human specialist connected with our ${queueName} team. No account actions have been taken automatically — please keep your personal details private while we connect you.`;
  }

  if (isHighRisk) {
    return `Your request involves a security-sensitive matter, so I am transferring you directly to a senior human specialist on our ${queueName} team for immediate review. No automated changes have been made to your account, and a specialist will guide you through the next steps.`;
  }

  return `I want to make sure your request is handled carefully, so I am transferring this conversation directly to a senior human specialist with our ${queueName} team. They will review your message and continue from here.`;
}

/**
 * Formats an ISO turn timestamp as compact local HH:MM for chronological chat metadata.
 * Falls back to an empty string if given an unparseable timestamp value.
 */
export function formatTurnTimestamp(iso: string): string {
  const parsed = Date.parse(iso);
  if (Number.isNaN(parsed)) return "";
  return new Date(parsed).toLocaleTimeString([], {
    hour: "2-digit",
    minute: "2-digit",
  });
}
