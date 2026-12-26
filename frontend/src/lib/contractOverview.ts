import { resolveMockContractUrl } from "./api";
import type { LabelMapData, QueueMapData, QueueMapEntry } from "./policyMath";
import type { PolicyConfig, RiskTier, TierThreshold } from "./types";

export interface TierQueueSummary {
  tier: RiskTier;
  count: number;
  queues: QueueMapEntry[];
  thresholds: TierThreshold;
}

export interface ContractOverview {
  contractVersion: string;
  modelVersion: string;
  provenance: string;
  intentCount: number;
  queueCount: number;
  gateCount: number;
  tierCount: number;
  energyTemperature: number;
  energyThreshold: number;
  oosEnabled: boolean;
  crossQueueEnabled: boolean;
  crossQueueMarginCap: number;
  escalateIfEitherHigh: boolean;
  calibrationTemperature: number;
  tiers: Record<RiskTier, TierQueueSummary>;
}

function normalizeQueueList(queueMap: QueueMapData): QueueMapEntry[] {
  if (Array.isArray(queueMap.queues)) {
    return queueMap.queues;
  }
  return Object.values(queueMap.queues);
}

export function deriveContractOverview(params: {
  labelMap: LabelMapData;
  queueMap: QueueMapData;
  policy: PolicyConfig;
}): ContractOverview {
  const { labelMap, queueMap, policy } = params;
  const queues = normalizeQueueList(queueMap);

  const byTier: Record<RiskTier, QueueMapEntry[]> = {
    HIGH: [],
    MEDIUM: [],
    LOW: [],
  };
  for (const queue of queues) {
    byTier[queue.risk_tier].push(queue);
  }

  const gateCount = [
    policy.oos_guardrail,
    policy.cross_queue_check,
    policy.tier_thresholds,
  ].filter(Boolean).length;
  const tierCount = Object.keys(policy.tier_thresholds).length;

  return {
    contractVersion: policy.contract_version,
    modelVersion: policy.model_version,
    provenance: policy.provenance ?? "illustrative",
    intentCount: labelMap.num_labels,
    queueCount: queues.length,
    gateCount,
    tierCount,
    energyTemperature: policy.oos_guardrail.energy_temperature,
    energyThreshold: policy.oos_guardrail.energy_threshold,
    oosEnabled: policy.oos_guardrail.enabled,
    crossQueueEnabled: policy.cross_queue_check.enabled,
    crossQueueMarginCap: policy.cross_queue_check.max_margin_for_dual_intent_flag,
    escalateIfEitherHigh:
      policy.cross_queue_check.escalate_if_either_queue_high_risk,
    calibrationTemperature: policy.calibration.temperature,
    tiers: {
      HIGH: {
        tier: "HIGH",
        count: byTier.HIGH.length,
        queues: byTier.HIGH,
        thresholds: policy.tier_thresholds.HIGH,
      },
      MEDIUM: {
        tier: "MEDIUM",
        count: byTier.MEDIUM.length,
        queues: byTier.MEDIUM,
        thresholds: policy.tier_thresholds.MEDIUM,
      },
      LOW: {
        tier: "LOW",
        count: byTier.LOW.length,
        queues: byTier.LOW,
        thresholds: policy.tier_thresholds.LOW,
      },
    },
  };
}

function isAbortError(error: unknown): boolean {
  return (
    typeof error === "object" &&
    error !== null &&
    (error as { name?: unknown }).name === "AbortError"
  );
}

async function fetchJson<T>(filename: string, signal?: AbortSignal): Promise<T> {
  let res: Response;
  try {
    res = await fetch(resolveMockContractUrl(filename), { signal });
  } catch (error) {
    if (isAbortError(error)) {
      throw error;
    }
    const reason = error instanceof Error ? error.message : String(error);
    throw new Error(`Network error loading contract "${filename}": ${reason}`);
  }
  if (!res.ok) {
    throw new Error(`Failed to load contract "${filename}" (${res.status})`);
  }
  try {
    return (await res.json()) as T;
  } catch (error) {
    if (isAbortError(error)) {
      throw error;
    }
    const reason = error instanceof Error ? error.message : String(error);
    throw new Error(`Invalid JSON in contract "${filename}": ${reason}`);
  }
}

export async function loadContractOverview(
  signal?: AbortSignal,
): Promise<ContractOverview> {
  try {
    const [labelMap, queueMap, policy] = await Promise.all([
      fetchJson<LabelMapData>("label_map.json", signal),
      fetchJson<QueueMapData>("queue_map.json", signal),
      fetchJson<PolicyConfig>("routing_policy.json", signal),
    ]);
    return deriveContractOverview({ labelMap, queueMap, policy });
  } catch (error) {
    if (isAbortError(error)) {
      throw error;
    }
    if (error instanceof Error) {
      throw error;
    }
    throw new Error(`Failed to load contract overview: ${String(error)}`);
  }
}
