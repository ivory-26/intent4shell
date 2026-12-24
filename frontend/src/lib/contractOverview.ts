import { resolveMockContractUrl } from "./api";
import type { LabelMapData, QueueMapData, QueueMapEntry } from "./policyMath";
import type { PolicyConfig, RiskTier, TierThreshold } from "./types";

export const CONTRACT_ACTION_COUNT = 3;
export const CONTRACT_GATE_COUNT = 3;
export const CONTRACT_REASON_CODE_COUNT = 9;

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
  actionCount: number;
  reasonCodeCount: number;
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

  return {
    contractVersion: policy.contract_version,
    modelVersion: policy.model_version,
    provenance: policy.provenance ?? "illustrative",
    intentCount: labelMap.num_labels,
    queueCount: queues.length,
    gateCount: CONTRACT_GATE_COUNT,
    actionCount: CONTRACT_ACTION_COUNT,
    reasonCodeCount: CONTRACT_REASON_CODE_COUNT,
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

async function fetchJson<T>(filename: string, signal?: AbortSignal): Promise<T> {
  const res = await fetch(resolveMockContractUrl(filename), { signal });
  if (!res.ok) {
    throw new Error(`Failed to load contract "${filename}" (${res.status})`);
  }
  return (await res.json()) as T;
}

export async function loadContractOverview(
  signal?: AbortSignal,
): Promise<ContractOverview> {
  const [labelMap, queueMap, policy] = await Promise.all([
    fetchJson<LabelMapData>("label_map.json", signal),
    fetchJson<QueueMapData>("queue_map.json", signal),
    fetchJson<PolicyConfig>("routing_policy.json", signal),
  ]);
  return deriveContractOverview({ labelMap, queueMap, policy });
}
