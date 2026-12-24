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
}): {
  summary: DatasetSweepSummary | null;
  isComputing: boolean;
  error: string | null;
} {
  const { records, policy, labelMap, queueMap } = params;
  const [summary, setSummary] = useState<DatasetSweepSummary | null>(null);
  const [isComputing, setIsComputing] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const workerRef = useRef<Worker | null>(null);
  const reqIdRef = useRef(0);
  const activeWorkerReqIdRef = useRef<number | null>(null);
  const rafRef = useRef<number | null>(null);

  useEffect(() => {
    if (typeof Worker === "undefined") return;
    const worker = new Worker(
      new URL("./policySweep.worker.ts", import.meta.url),
      { type: "module" },
    );
    workerRef.current = worker;

    worker.onmessage = (event: MessageEvent<PolicySweepWorkerResponse>) => {
      if (event.data.requestId !== reqIdRef.current) return;
      activeWorkerReqIdRef.current = null;
      if (event.data.ok) {
        setSummary(event.data.summary);
        setError(null);
      } else {
        setSummary(null);
        setError(event.data.error);
      }
      setIsComputing(false);
    };

    worker.onerror = (event) => {
      if (activeWorkerReqIdRef.current !== reqIdRef.current) return;
      activeWorkerReqIdRef.current = null;
      setSummary(null);
      setIsComputing(false);
      setError(event.message || "Policy sweep worker encountered an error.");
    };

    return () => {
      if (rafRef.current !== null) {
        cancelAnimationFrame(rafRef.current);
        rafRef.current = null;
      }
      worker.terminate();
      workerRef.current = null;
    };
  }, []);

  useEffect(() => {
    if (rafRef.current !== null) {
      cancelAnimationFrame(rafRef.current);
      rafRef.current = null;
    }

    if (!policy || !labelMap || !queueMap || records.length === 0) {
      reqIdRef.current += 1;
      activeWorkerReqIdRef.current = null;
      setSummary(null);
      setError(null);
      setIsComputing(false);
      return;
    }

    const nextId = ++reqIdRef.current;
    rafRef.current = requestAnimationFrame(() => {
      rafRef.current = null;
      if (workerRef.current) {
        activeWorkerReqIdRef.current = nextId;
        setIsComputing(true);
        setError(null);
        workerRef.current.postMessage({
          requestId: nextId,
          records,
          policy,
          labelMap,
          queueMap,
        });
      } else {
        activeWorkerReqIdRef.current = null;
        try {
          setSummary(evaluateDatasetSweep(records, policy, labelMap, queueMap));
          setError(null);
        } catch (err) {
          setSummary(null);
          setError(
            err instanceof Error ? err.message : "Policy sweep failed.",
          );
        }
        setIsComputing(false);
      }
    });

    return () => {
      if (rafRef.current !== null) {
        cancelAnimationFrame(rafRef.current);
        rafRef.current = null;
      }
    };
  }, [records, policy, labelMap, queueMap]);

  return { summary, isComputing, error };
}
