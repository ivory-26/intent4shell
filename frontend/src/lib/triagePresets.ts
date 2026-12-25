export type PresetCategory =
  | "auto_route"
  | "typo_slang"
  | "cross_queue"
  | "high_risk_unsure"
  | "oos_energy";

export interface TriagePreset {
  id: PresetCategory;
  shortLabel: string;
  categoryLabel: string;
  provenanceLabel: string;
  text: string;
}

/**
 * Five starting preset texts from docs/DEMO_SCRIPT.md §2.
 * Each teaches one mechanism: clear auto-route, phrasing robustness,
 * cross-queue safety, tier confidence floor, and OOS abstention.
 * Re-verify against the trained model on `val` during integration.
 */
export const TRIAGE_PRESETS: readonly TriagePreset[] = [
  {
    id: "auto_route",
    shortLabel: "Clear transfer delay",
    categoryLabel: "In-domain auto-route",
    provenanceLabel: "demo script · verify on val",
    text: "I sent £200 to my sister's account yesterday morning but she still hasn't received it. The transfer shows as completed in my app.",
  },
  {
    id: "typo_slang",
    shortLabel: "Typo + slang",
    categoryLabel: "Phrasing robustness",
    provenanceLabel: "demo script · verify on val",
    text: "yo my card got swallowd by the cash mashine lol, how do i get it back??",
  },
  {
    id: "cross_queue",
    shortLabel: "Cross-queue dual intent",
    categoryLabel: "Cross-queue safety",
    provenanceLabel: "demo script · verify on val",
    text: "I think someone got into my account — there's a transfer to an account I don't know and my card is missing from my wallet.",
  },
  {
    id: "high_risk_unsure",
    shortLabel: "High-risk, unsure",
    categoryLabel: "Tier confidence floor",
    provenanceLabel: "demo script · verify on val",
    text: "There's a card payment on my statement I don't remember making. It might have been me but I'm not sure.",
  },
  {
    id: "oos_energy",
    shortLabel: "Out of scope",
    categoryLabel: "OOS abstention",
    provenanceLabel: "demo script · verify on val",
    text: "Hey, can you recommend a good pizza place near King's Cross? Also what's the weather tomorrow?",
  },
] as const;

/**
 * Classifies free-form text into one of the 5 illustrative mock scenarios
 * when running in mock mode without a live backend.
 */
export function matchMockScenario(text: string): PresetCategory {
  const normalized = text.toLowerCase();
  if (
    /\b(weather|recipe|pasta|movie|flight|hotel|sports|pizza|joke|king's cross)\b/.test(
      normalized,
    )
  ) {
    return "oos_energy";
  }
  if (
    /\b(missing from my wallet|someone got into my account)\b/.test(normalized) ||
    (/\b(transfer)\b/.test(normalized) && /\b(card)\b/.test(normalized) && /\b(missing|stolen|don't know)\b/.test(normalized))
  ) {
    return "cross_queue";
  }
  if (
    /\b(don't remember making|not sure|compromised|not recognise|not recognize|unrecognised|unrecognized|fraud|stolen|hacked|unauthorized|unauthorised)\b/.test(
      normalized,
    )
  ) {
    return "high_risk_unsure";
  }
  if (/\b(swallowd|swallowed|cash mashine|atm|lol)\b/.test(normalized)) {
    return "typo_slang";
  }
  return "auto_route";
}
