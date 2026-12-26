import type { PolicyConfig } from "./types";

export const fmtPct = (v: number | null | undefined, digits = 1): string =>
  v != null && Number.isFinite(v) ? `${(v * 100).toFixed(digits)}%` : "—";

export const fmtNum = (v: number | null | undefined, digits = 3): string =>
  v != null && Number.isFinite(v) ? v.toFixed(digits) : "—";

export const fmtMs = (v: number | null | undefined): string =>
  v != null && Number.isFinite(v) ? `${v.toFixed(0)} ms` : "—";

export const fmtIsoDate = (raw: string | null | undefined): string => {
  if (!raw) return "—";
  const dt = new Date(raw);
  if (Number.isNaN(dt.getTime())) return raw;
  return `${dt.toISOString().replace("T", " ").slice(0, 16)}Z`;
};

export const fmtCi = (
  low: number | null | undefined,
  high: number | null | undefined,
  digits = 3,
  asPct = false,
): string => {
  if (low == null || high == null || !Number.isFinite(low) || !Number.isFinite(high)) {
    return "CI: —";
  }
  const f = (n: number) => (asPct ? `${(n * 100).toFixed(1)}%` : n.toFixed(digits));
  return `95% CI [${f(low)}, ${f(high)}]`;
};

export const provenanceBadgeLabel = (raw: string | null | undefined): string => {
  if (!raw) return "provenance: unknown";
  const lower = raw.toLowerCase();
  if (lower.includes("illustrative") || lower.includes("mock")) {
    return "Illustrative / Mock";
  }
  if (lower.includes("measured")) return "Verified Artifact";
  if (lower.includes("projected")) return "Projected";
  return raw;
};

export type PolicyPresetId = "conservative" | "balanced" | "throughput";

export function applyPolicyPreset(
  base: PolicyConfig,
  preset: PolicyPresetId,
): PolicyConfig {
  const clamp = (n: number, min: number, max: number) =>
    Math.min(max, Math.max(min, Number(n.toFixed(3))));

  if (preset === "balanced") {
    return structuredClone(base);
  }
  const delta = preset === "conservative" ? 0.04 : -0.05;
  const energyDelta = preset === "conservative" ? -0.6 : 0.6;
  const next = structuredClone(base);
  for (const tier of ["HIGH", "MEDIUM", "LOW"] as const) {
    const assistFloor = base.tier_thresholds[tier].assist_min_p1;
    next.tier_thresholds[tier].auto_min_p1 = clamp(
      base.tier_thresholds[tier].auto_min_p1 + delta,
      Math.max(0.5, assistFloor),
      0.99,
    );
    next.tier_thresholds[tier].auto_min_margin = clamp(
      base.tier_thresholds[tier].auto_min_margin + delta * 0.8,
      0.01,
      0.9,
    );
  }
  next.oos_guardrail.energy_threshold = Number(
    (base.oos_guardrail.energy_threshold + energyDelta).toFixed(2),
  );
  return next;
}
