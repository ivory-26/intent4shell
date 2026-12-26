import type { PolicyConfig, QueueMap, RouteResponse } from "@/lib/types";

const ACRONYM_MAP: Record<string, string> = {
  atm: "ATM",
  pin: "PIN",
  fx: "FX",
  id: "ID",
  iban: "IBAN",
  swift: "SWIFT",
  bic: "BIC",
  cvv: "CVV",
  sms: "SMS",
  pos: "POS",
  nfc: "NFC",
  uk: "UK",
  eu: "EU",
  us: "US",
  visa: "Visa",
  mastercard: "Mastercard",
  sepa: "SEPA",
  direct: "Direct",
  debit: "Debit",
  apple: "Apple",
  google: "Google",
  pay: "Pay",
};

const LOWERCASE_WORDS = new Set([
  "a",
  "an",
  "and",
  "at",
  "by",
  "for",
  "from",
  "in",
  "my",
  "of",
  "on",
  "or",
  "the",
  "to",
  "with",
]);

/**
 * Deterministically turns a raw BANKING77 intent slug into crisp Title Case
 * prose for Layer 1 display, preserving known acronyms and brand names while
 * stripping stray trailing punctuation (e.g. `reverted_card_payment?`).
 */
export function humanizeIntent(slug: string): string {
  const cleaned = slug.trim().replace(/[?!.,;:]+$/g, "");
  if (!cleaned) return "—";

  const words = cleaned.split(/[_\s-]+/).filter(Boolean);
  if (words.length === 0) return "—";

  return words
    .map((raw, index) => {
      const lower = raw.toLowerCase();
      if (lower in ACRONYM_MAP) return ACRONYM_MAP[lower];
      if (index > 0 && LOWERCASE_WORDS.has(lower)) return lower;
      return lower.charAt(0).toUpperCase() + lower.slice(1);
    })
    .join(" ");
}

/**
 * Resolves a queue slug to its canonical display name from frozen
 * `queue_map.json`, with deterministic title-case fallback.
 */
export function humanizeQueue(slug: string, queueMap?: QueueMap | null): string {
  const trimmed = slug.trim();
  if (!trimmed) return "—";

  if (queueMap?.queues) {
    const match = Array.isArray(queueMap.queues)
      ? queueMap.queues.find((q) => q.id === trimmed)
      : queueMap.queues[trimmed];
    if (match?.name) return match.name;
  }

  return humanizeIntent(trimmed);
}

/**
 * Synthesizes a single plain-English rationale sentence explaining the routing
 * decision using the active gate, live contract thresholds, and humanized
 * queue names — avoiding raw UPPER_SNAKE enums in Layer 1.
 */
export function synthesizeRationale(
  result: RouteResponse,
  policy?: PolicyConfig | null,
  queueMap?: QueueMap | null,
): string {
  const { signals, action, risk_tier: riskTier } = result;
  const primaryQueue =
    result.queue?.name || humanizeQueue(result.queue?.id ?? "", queueMap);

  if (signals.oos_flagged) {
    const thr = policy?.oos_guardrail.energy_threshold;
    const thrText = thr != null ? ` (limit ${thr.toFixed(2)})` : "";
    return `Raw Energy (${signals.energy_score.toFixed(2)}) crossed the out-of-scope guardrail${thrText}, so automated routing was blocked before queue scoring.`;
  }

  if (signals.cross_queue_conflict) {
    const alt = result.top3.find((item) => item.queue_id !== result.queue.id);
    const altQueue = alt ? humanizeQueue(alt.queue_id, queueMap) : "a second team";
    const marginLimit = policy?.cross_queue_check.max_margin_for_dual_intent_flag;
    const marginNote =
      marginLimit != null ? ` within the ${marginLimit.toFixed(2)} conflict window` : "";
    if (action === "AGENT_ASSIST") {
      return `Top candidates span ${primaryQueue} and ${altQueue} (margin ${signals.margin.toFixed(2)})${marginNote}. With no High-risk queue and sufficient confidence, this case goes to agent assist.`;
    }
    const assistFloor = policy?.tier_thresholds[riskTier]?.assist_min_p1;
    const lowP1 =
      (assistFloor != null && signals.p1 < assistFloor) ||
      result.reason_codes.some((c) => c.includes("LOW_P1") || c.includes("BELOW"));
    const reason = lowP1
      ? `confidence (${(signals.p1 * 100).toFixed(1)}%) sits below the ${assistFloor != null ? `${(assistFloor * 100).toFixed(0)}% ` : ""}assist floor`
      : "at least one candidate queue is High-risk";
    return `Top candidates span ${primaryQueue} and ${altQueue} (margin ${signals.margin.toFixed(2)})${marginNote}; escalated to a human specialist because ${reason}.`;
  }

  const tierCfg = policy?.tier_thresholds[riskTier];
  const tierLabel = `${riskTier.charAt(0)}${riskTier.slice(1).toLowerCase()}-risk`;

  if (action === "AUTO_ROUTE") {
    // Only cite the policy floor when loaded thresholds match this verdict's policy
    // version (when non-overridden); avoids stale-high and stale-low floor claims.
    const floorVal = tierCfg?.auto_min_p1;
    const versionMismatch =
      !result.policy_overridden &&
      Boolean(policy?.model_version && result.policy_version && result.policy_version !== policy.model_version);
    const floorNote =
      floorVal != null && !versionMismatch && signals.p1 >= floorVal
        ? ` (meets ${(floorVal * 100).toFixed(0)}% floor)`
        : floorVal != null
          ? ` (policy sync pending; response policy ${result.policy_version})`
          : "";
    return `Passed scope, queue-conflict, and ${tierLabel} checks at ${(signals.p1 * 100).toFixed(1)}% confidence${floorNote} for ${primaryQueue}.`;
  }

  if (action === "AGENT_ASSIST") {
    if (tierCfg != null && signals.p1 < tierCfg.auto_min_p1) {
      return `Confidence (${(signals.p1 * 100).toFixed(1)}%) sits below the ${(tierCfg.auto_min_p1 * 100).toFixed(0)}% ${tierLabel} auto-route floor, so an agent should confirm before sending to ${primaryQueue}.`;
    }
    if (tierCfg != null && signals.margin < tierCfg.auto_min_margin) {
      return `Top-1 margin (${signals.margin.toFixed(2)}) is below the ${tierCfg.auto_min_margin.toFixed(2)} ${tierLabel} minimum, so an agent should confirm before routing to ${primaryQueue}.`;
    }
    if (tierCfg != null && signals.entropy_norm > tierCfg.auto_max_entropy) {
      return `Normalized entropy (${signals.entropy_norm.toFixed(2)}) exceeds the ${tierCfg.auto_max_entropy.toFixed(2)} ${tierLabel} limit, holding this ticket for agent review.`;
    }
    return `Uncertainty signals sit in the agent-assist band for ${primaryQueue}, so a quick human check is recommended.`;
  }

  return `Escalated to a human specialist because ${tierLabel} safety checks were not satisfied for automatic routing to ${primaryQueue}.`;
}
