import {
  evaluateDatasetSweep,
  type DatasetSweepSummary,
  type LabelMapData,
  type QueueMapData,
  type SweepRecord,
} from "./policyMath";
import type { PolicyConfig } from "./types";

export interface PolicySweepWorkerRequest {
  requestId: number;
  records: SweepRecord[];
  policy: PolicyConfig;
  labelMap: LabelMapData;
  queueMap: QueueMapData;
}

export type PolicySweepWorkerResponse =
  | { requestId: number; ok: true; summary: DatasetSweepSummary }
  | { requestId: number; ok: false; error: string };

const workerScope = self as unknown as {
  onmessage: ((event: MessageEvent<PolicySweepWorkerRequest>) => void) | null;
  postMessage: (message: PolicySweepWorkerResponse) => void;
};

workerScope.onmessage = (event) => {
  const { requestId, records, policy, labelMap, queueMap } = event.data;
  try {
    const summary = evaluateDatasetSweep(records, policy, labelMap, queueMap);
    workerScope.postMessage({ requestId, ok: true, summary });
  } catch (err) {
    const message =
      err instanceof Error ? err.message : "Policy sweep worker failed.";
    workerScope.postMessage({ requestId, ok: false, error: message });
  }
};
