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

export interface PolicySweepWorkerResponse {
  requestId: number;
  summary: DatasetSweepSummary;
}

const workerScope = self as unknown as {
  onmessage: ((event: MessageEvent<PolicySweepWorkerRequest>) => void) | null;
  postMessage: (message: PolicySweepWorkerResponse) => void;
};

workerScope.onmessage = (event) => {
  const { requestId, records, policy, labelMap, queueMap } = event.data;
  const summary = evaluateDatasetSweep(records, policy, labelMap, queueMap);
  workerScope.postMessage({ requestId, summary });
};
