import { useEffect, useRef, useState } from "react";
import {
  evaluateDatasetSweep,
  type DatasetSweepSummary,
  type LabelMapData,
  type QueueMapData,
  type SweepRecord,
} from "./policyMath";
import type { PolicySweepWorkerResponse } from "./policySweep.worker";
import type { PolicyConfig } from "./types";

export function usePolicySweep(params: {
  records: SweepRecord[];
  policy: PolicyConfig | null;
  labelMap: LabelMapData | null;
  queueMap: QueueMapData | null;
}): { summary: DatasetSweepSummary | null; isComputing: boolean } {
  const { records, policy, labelMap, queueMap } = params;
  const [summary, setSummary] = useState<DatasetSweepSummary | null>(null);
  const [isComputing, setIsComputing] = useState(false);
  const workerRef = useRef<Worker | null>(null);
  const reqIdRef = useRef(0);

  useEffect(() => {
    if (typeof Worker === "undefined") return;
    const worker = new Worker(
      new URL("./policySweep.worker.ts", import.meta.url),
      { type: "module" },
    );
    workerRef.current = worker;
    worker.onmessage = (event: MessageEvent<PolicySweepWorkerResponse>) => {
      if (event.data.requestId === reqIdRef.current) {
        setSummary(event.data.summary);
        setIsComputing(false);
      }
    };
    return () => {
      worker.terminate();
      workerRef.current = null;
    };
  }, []);

  useEffect(() => {
    if (!policy || !labelMap || !queueMap || records.length === 0) {
      setSummary(null);
      setIsComputing(false);
      return;
    }

    const nextId = ++reqIdRef.current;
    const rafId = requestAnimationFrame(() => {
      if (workerRef.current) {
        setIsComputing(true);
        workerRef.current.postMessage({
          requestId: nextId,
          records,
          policy,
          labelMap,
          queueMap,
        });
      } else {
        setSummary(evaluateDatasetSweep(records, policy, labelMap, queueMap));
        setIsComputing(false);
      }
    });

    return () => cancelAnimationFrame(rafId);
  }, [records, policy, labelMap, queueMap]);

  return { summary, isComputing };
}
