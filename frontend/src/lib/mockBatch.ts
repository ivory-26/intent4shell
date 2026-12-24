import { buildMockRouteResponse } from "./mockTriage";
import type { LabelMapData, QueueMapData } from "./policyMath";
import type {
  BatchRouteItem,
  BatchRouteResponse,
  BatchRouteResultRow,
  BatchRouteSummary,
  CompareResponse,
  ModelKey,
  PolicyConfig,
  RiskTier,
  RouteResponse,
  RoutingAction,
} from "./types";

export const SAMPLE_BATCH_ITEMS: BatchRouteItem[] = [
  {
    id: "t_001",
    text: "I sent a bank transfer yesterday and the recipient still has not received it",
    label: "transfer_not_received_by_recipient",
  },
  {
    id: "t_002",
    text: "my card was swallowed by the atm lol",
    label: "card_swallowed",
  },
  {
    id: "t_003",
    text: "My card was stolen and my transfer has not arrived either",
    label: "lost_or_stolen_card",
  },
  {
    id: "t_004",
    text: "There is an unrecognised card payment on my statement",
    label: "card_payment_not_recognised",
  },
  {
    id: "t_005",
    text: "Can you recommend a movie to watch tonight?",
  },
  {
    id: "t_006",
    text: "Please check why my transfer still has not arrived",
    label: "transfer_not_received_by_recipient",
  },
  {
    id: "t_007",
    text: "The atm machine kept my debit card this morning",
    label: "card_swallowed",
  },
  {
    id: "t_008",
    text: "Unrecognised charge appeared on my card statement",
    label: "not_a_real_intent",
  },
];

export function chunkBatchItems<T>(
  items: readonly T[],
  chunkSize = 150,
): T[][] {
  const safeSize = Math.max(1, Math.floor(chunkSize));
  const chunks: T[][] = [];
  for (let i = 0; i < items.length; i += safeSize) {
    chunks.push(items.slice(i, i + safeSize));
  }
  return chunks;
}

function computeScoredMetrics(
  results: readonly BatchRouteResultRow[],
): BatchRouteSummary["scored"] {
  const labeled = results.filter(
    (r) => r.ok && r.prediction && r.label && r.label_valid !== false,
  );
  if (labeled.length === 0) return null;

  let top1Hits = 0;
  let top3Hits = 0;
  const classes = new Set<string>();
  const tp = new Map<string, number>();
  const fp = new Map<string, number>();
  const fn = new Map<string, number>();
  const support = new Map<string, number>();

  // 15-bin ECE
  const numBins = 15;
  const binCounts = new Array<number>(numBins).fill(0);
  const binAcc = new Array<number>(numBins).fill(0);
  const binConf = new Array<number>(numBins).fill(0);

  for (const row of labeled) {
    const truth = row.label as string;
    const pred = (row.prediction as RouteResponse).predicted_intent;
    const conf = (row.prediction as RouteResponse).confidence;
    const top3 = (row.prediction as RouteResponse).top3.map((t) => t.intent);

    classes.add(truth);
    classes.add(pred);
    support.set(truth, (support.get(truth) ?? 0) + 1);

    const correct = pred === truth;
    if (correct) {
      top1Hits += 1;
      tp.set(truth, (tp.get(truth) ?? 0) + 1);
    } else {
      fp.set(pred, (fp.get(pred) ?? 0) + 1);
      fn.set(truth, (fn.get(truth) ?? 0) + 1);
    }
    if (top3.includes(truth)) {
      top3Hits += 1;
    }

    const bin = Math.min(numBins - 1, Math.floor(conf * numBins));
    binCounts[bin] += 1;
    binConf[bin] += conf;
    binAcc[bin] += correct ? 1 : 0;
  }

  let macroSum = 0;
  let weightedSum = 0;
  let totalSupport = 0;

  for (const cls of classes) {
    const t = tp.get(cls) ?? 0;
    const f = fp.get(cls) ?? 0;
    const n = fn.get(cls) ?? 0;
    const denom = 2 * t + f + n;
    const f1 = denom > 0 ? (2 * t) / denom : 0;
    macroSum += f1;
    const sup = support.get(cls) ?? 0;
    weightedSum += f1 * sup;
    totalSupport += sup;
  }

  let ece15 = 0;
  for (let b = 0; b < numBins; b++) {
    if (binCounts[b] > 0) {
      ece15 += Math.abs(binAcc[b] - binConf[b]) / labeled.length;
    }
  }

  return {
    accuracy_top1: Number((top1Hits / labeled.length).toFixed(4)),
    accuracy_top3: Number((top3Hits / labeled.length).toFixed(4)),
    macro_f1: classes.size > 0 ? Number((macroSum / classes.size).toFixed(4)) : 0,
    weighted_f1:
      totalSupport > 0 ? Number((weightedSum / totalSupport).toFixed(4)) : 0,
    ece15: Number(ece15.toFixed(4)),
  };
}

export function buildBatchSummary(
  results: readonly BatchRouteResultRow[],
): BatchRouteSummary {
  const actions: Record<RoutingAction, number> = {
    AUTO_ROUTE: 0,
    AGENT_ASSIST: 0,
    HUMAN_ESCALATE: 0,
  };
  const tiers: Record<RiskTier, number> = {
    HIGH: 0,
    MEDIUM: 0,
    LOW: 0,
  };
  const queues: Record<string, number> = {};
  let ok = 0;
  let errors = 0;

  for (const row of results) {
    if (row.ok && row.prediction) {
      ok += 1;
      actions[row.prediction.action] += 1;
      tiers[row.prediction.risk_tier] += 1;
      queues[row.prediction.queue.id] =
        (queues[row.prediction.queue.id] ?? 0) + 1;
    } else {
      errors += 1;
    }
  }

  return {
    n: results.length,
    ok,
    errors,
    actions,
    tiers,
    queues,
    scored: computeScoredMetrics(results),
  };
}

/**
 * Merges chunked batch responses into one unified ledger.
 * Note: client-side macro-F1 divides by observed classes across merged rows
 * as an approximation when chunked and may differ slightly from a single-request summary.
 */
export function mergeBatchResponses(
  responses: readonly BatchRouteResponse[],
  model: ModelKey,
): BatchRouteResponse {
  const allResults = responses.flatMap((r) => r.results);
  const last = responses[responses.length - 1];
  return {
    results: allResults,
    summary: buildBatchSummary(allResults),
    request_id: last?.request_id,
    model,
    contract_version: last?.contract_version,
  };
}

function makeReqId(seed: number): string {
  return `req_${seed.toString(16).padStart(16, "0").slice(0, 16)}`;
}

export function buildMockBatchResponse(params: {
  items: readonly BatchRouteItem[];
  model: ModelKey;
  sampleRoute: RouteResponse;
  sampleCompare: CompareResponse;
  policy: PolicyConfig;
  queueMap: QueueMapData;
  labelMap?: LabelMapData;
}): BatchRouteResponse {
  const validLabelSet = params.labelMap
    ? new Set(Object.values(params.labelMap.id2label))
    : null;

  const results: BatchRouteResultRow[] = params.items.map((item, idx) => {
    const labelPresent = typeof item.label === "string" && item.label.trim().length > 0;
    const rawLabel = labelPresent ? item.label!.trim() : null;
    const labelValid = rawLabel
      ? validLabelSet
        ? validLabelSet.has(rawLabel)
        : Boolean(params.queueMap.intent_to_queue[rawLabel])
      : undefined;

    if (!item.text || !item.text.trim()) {
      return {
        id: item.id,
        ok: false,
        label: rawLabel,
        label_valid: labelValid,
        label_match: null,
        error: {
          code: "VALIDATION_ERROR",
          message: "Message text cannot be empty.",
        },
      };
    }

    const pred = buildMockRouteResponse({
      text: item.text,
      model: params.model,
      sampleRoute: params.sampleRoute,
      sampleCompare: params.sampleCompare,
      policy: params.policy,
      queueMap: params.queueMap,
    });

    const prediction: RouteResponse = {
      ...pred,
      request_id: makeReqId(idx + 1),
    };

    return {
      id: item.id,
      ok: true,
      prediction,
      label: rawLabel,
      label_valid: labelValid,
      label_match:
        rawLabel && labelValid
          ? prediction.predicted_intent === rawLabel
            ? rawLabel
            : null
          : null,
    };
  });

  return {
    results,
    summary: buildBatchSummary(results),
    request_id: makeReqId(0xba7c0),
    model: params.model,
    contract_version: params.policy.contract_version,
  };
}
