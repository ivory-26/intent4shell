export type PresetCategory =
  | "auto_route"
  | "cross_queue"
  | "high_risk_fraud"
  | "oos_energy"
  | "calibration_compare";

export interface TriagePreset {
  id: PresetCategory;
  shortLabel: string;
  categoryLabel: string;
  text: string;
}

export const TRIAGE_PRESETS: readonly TriagePreset[] = [
  {
    id: "auto_route",
    shortLabel: "ATM card swallowed",
    categoryLabel: "In-domain clear",
    text: "The ATM swallowed my debit card after I entered my PIN and will not give it back.",
  },
  {
    id: "cross_queue",
    shortLabel: "Cross-queue dispute",
    categoryLabel: "Ambiguous conflict",
    text: "My pending transfer still has not arrived and I also want to cancel my card payment fee.",
  },
  {
    id: "high_risk_fraud",
    shortLabel: "Unauthorized charge",
    categoryLabel: "High-risk fraud",
    text: "There is a card payment on my statement that I do not recognise and I think my card was compromised.",
  },
  {
    id: "oos_energy",
    shortLabel: "Out-of-domain query",
    categoryLabel: "Energy OOD exit",
    text: "What is the weather forecast for tomorrow and can you recommend a pasta recipe?",
  },
  {
    id: "calibration_compare",
    shortLabel: "Borderline exchange",
    categoryLabel: "Compare tuned vs baseline",
    text: "I exchanged money in the app before traveling and the rate looks slightly different from yesterday.",
  },
] as const;

/**
 * Classifies free-form text into one of the 5 illustrative mock scenarios
 * when running in mock mode without a live backend.
 */
export function matchMockScenario(text: string): PresetCategory {
  const normalized = text.toLowerCase();
  if (
    /\b(weather|recipe|pasta|movie|flight|hotel|sports|pizza|joke)\b/.test(
      normalized,
    )
  ) {
    return "oos_energy";
  }
  if (
    /\b(compromised|not recognise|not recognize|unrecognised|unrecognized|fraud|stolen|hacked|unauthorized|unauthorised)\b/.test(
      normalized,
    )
  ) {
    return "high_risk_fraud";
  }
  if (
    /\b(pending transfer|fee|cancel my card)\b/.test(normalized) &&
    /\b(also|and)\b/.test(normalized)
  ) {
    return "cross_queue";
  }
  if (/\b(exchange|rate|currency|yesterday)\b/.test(normalized)) {
    return "calibration_compare";
  }
  return "auto_route";
}
