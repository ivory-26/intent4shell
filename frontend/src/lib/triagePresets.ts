export type PresetCategory =
  | "auto_route"
  | "typo_slang"
  | "cross_queue"
  | "high_risk_unsure"
  | "oos_energy";

export interface TriagePreset {
  id: PresetCategory;
  num: string;
  shortLabel: string;
  lessonTag: string;
  text: string;
}

/**
 * Five guided banking scenarios demonstrating each mechanism of the 3-gate
 * routing engine: clear auto-route, phrasing robustness, cross-queue safety,
 * tier confidence floor, and out-of-scope abstention.
 */
export const TRIAGE_PRESETS: readonly TriagePreset[] = [
  {
    id: "auto_route",
    num: "01",
    shortLabel: "Clear transfer delay",
    lessonTag: "Auto-Route",
    text: "I sent £200 to my sister's account yesterday morning but she still hasn't received it. The transfer shows as completed in my app.",
  },
  {
    id: "typo_slang",
    num: "02",
    shortLabel: "Typo + slang",
    lessonTag: "Robustness",
    text: "yo my card got swallowd by the cash mashine lol, how do i get it back??",
  },
  {
    id: "cross_queue",
    num: "03",
    shortLabel: "Cross-queue dual intent",
    lessonTag: "Queue Conflict",
    text: "I think someone got into my account — there's a transfer to an account I don't know and my card is missing from my wallet.",
  },
  {
    id: "high_risk_unsure",
    num: "04",
    shortLabel: "High-risk, unsure",
    lessonTag: "Tier Floor",
    text: "There's a card payment on my statement I don't remember making. It might have been me but I'm not sure.",
  },
  {
    id: "oos_energy",
    num: "05",
    shortLabel: "Out of scope",
    lessonTag: "OOD Guardrail",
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
