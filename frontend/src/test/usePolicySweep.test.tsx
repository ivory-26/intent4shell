import { act, renderHook } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { usePolicySweep } from "../lib/usePolicySweep";
import type {
  DatasetSweepSummary,
  LabelMapData,
  QueueMapData,
  SweepRecord,
} from "../lib/policyMath";
import type {
  PolicySweepWorkerRequest,
  PolicySweepWorkerResponse,
} from "../lib/policySweep.worker";
import type { PolicyConfig } from "../lib/types";

class FakeWorker {
  static latest: FakeWorker | null = null;
  onmessage: ((event: MessageEvent<PolicySweepWorkerResponse>) => void) | null =
    null;
  onerror: ((event: ErrorEvent) => void) | null = null;
  lastPosted: PolicySweepWorkerRequest | null = null;

  constructor() {
    FakeWorker.latest = this;
  }

  postMessage(msg: PolicySweepWorkerRequest) {
    this.lastPosted = msg;
  }

  terminate() {}
}

const dummyLabelMap: LabelMapData = { num_labels: 1, id2label: { "0": "a" } };
const dummyQueueMap: QueueMapData = {
  queues: { q1: { id: "q1", name: "Q1", risk_tier: "LOW" } },
  intent_to_queue: { a: "q1" },
};
const dummyPolicy = {
  contract_version: "1.2.0",
  model_version: "v1",
  calibration: { method: "temperature", temperature: 1, fit_source: "oof", fit_split: "train_fit" },
  oos_guardrail: { enabled: false, method: "energy", energy_temperature: 1, energy_threshold: 0, threshold_quantile: 0.95, fit_split: "train_fit" },
  cost_matrix: { wrong_auto_route: { HIGH: 10, MEDIUM: 3, LOW: 1 }, missed_oos_auto_route: 8, unnecessary_agent_assist: 0.5, unnecessary_human_escalate: 1 },
  tier_thresholds: {
    HIGH: { auto_min_p1: 0.9, auto_min_margin: 0.2, auto_max_entropy: 0.35, assist_min_p1: 0.55 },
    MEDIUM: { auto_min_p1: 0.8, auto_min_margin: 0.15, auto_max_entropy: 0.45, assist_min_p1: 0.45 },
    LOW: { auto_min_p1: 0.7, auto_min_margin: 0.1, auto_max_entropy: 0.55, assist_min_p1: 0.35 },
  },
  cross_queue_check: { enabled: true, max_margin_for_dual_intent_flag: 0.1, escalate_if_either_queue_high_risk: true },
  reported_oof_metrics_per_tier: {
    HIGH: { precision: null, coverage: null, expected_cost: null },
    MEDIUM: { precision: null, coverage: null, expected_cost: null },
    LOW: { precision: null, coverage: null, expected_cost: null },
  },
  splits: {},
  cost_tier_source: "true_queue",
  threshold_tier_source: "predicted_top1_queue",
} as PolicyConfig;

const dummySummary: DatasetSweepSummary = {
  total: 1,
  counts: { AUTO_ROUTE: 1, AGENT_ASSIST: 0, HUMAN_ESCALATE: 0 },
  autoRouteCoverage: 1,
  agentAssistRate: 0,
  humanEscalateRate: 0,
  autoRouteQueuePrecision: 1,
  highRiskAutoErrors: 0,
  expectedCostTotal: 0,
  expectedCostMean: 0,
  costComponents: {
    wrongAutoHigh: 0,
    wrongAutoMedium: 0,
    wrongAutoLow: 0,
    unnecessaryAssist: 0,
    unnecessaryEscalate: 0,
  },
};

describe("usePolicySweep worker hardening", () => {
  beforeEach(() => {
    FakeWorker.latest = null;
    vi.stubGlobal("Worker", FakeWorker);
    vi.stubGlobal("requestAnimationFrame", (cb: FrameRequestCallback) => {
      cb(0);
      return 1;
    });
    vi.stubGlobal("cancelAnimationFrame", () => {});
  });

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it("ignores stale worker responses arriving after state is cleared", () => {
    const records: SweepRecord[] = [{ logits: [5] }];
    const { result, rerender } = renderHook(
      ({ recs }) =>
        usePolicySweep({
          records: recs,
          policy: dummyPolicy,
          labelMap: dummyLabelMap,
          queueMap: dummyQueueMap,
        }),
      { initialProps: { recs: records } },
    );

    const worker = FakeWorker.latest!;
    const staleId = worker.lastPosted!.requestId;
    expect(result.current.isComputing).toBe(true);

    // Clear records before the worker responds
    rerender({ recs: [] });
    expect(result.current.summary).toBeNull();
    expect(result.current.isComputing).toBe(false);

    // Late response from stale request must be ignored
    act(() => {
      worker.onmessage?.({
        data: { requestId: staleId, ok: true, summary: dummySummary },
      } as MessageEvent<PolicySweepWorkerResponse>);
    });
    expect(result.current.summary).toBeNull();
    expect(result.current.isComputing).toBe(false);
  });

  it("clears isComputing and exposes error on worker error and ok:false message", () => {
    const records1: SweepRecord[] = [{ logits: [5] }];
    const records2: SweepRecord[] = [{ logits: [6] }];
    const { result, rerender } = renderHook(
      ({ recs }) =>
        usePolicySweep({
          records: recs,
          policy: dummyPolicy,
          labelMap: dummyLabelMap,
          queueMap: dummyQueueMap,
        }),
      { initialProps: { recs: records1 } },
    );

    const worker = FakeWorker.latest!;
    const reqId = worker.lastPosted!.requestId;
    expect(result.current.isComputing).toBe(true);

    act(() => {
      worker.onmessage?.({
        data: { requestId: reqId, ok: false, error: "bad logits" },
      } as MessageEvent<PolicySweepWorkerResponse>);
    });
    expect(result.current.isComputing).toBe(false);
    expect(result.current.error).toBe("bad logits");
    expect(result.current.summary).toBeNull();

    // Start a fresh in-flight request before firing worker.onerror
    rerender({ recs: records2 });
    expect(result.current.isComputing).toBe(true);

    act(() => {
      worker.onerror?.({ message: "worker crashed" } as ErrorEvent);
    });
    expect(result.current.isComputing).toBe(false);
    expect(result.current.error).toBe("worker crashed");
    expect(result.current.summary).toBeNull();
  });

  it("ignores stale worker.onerror after state is cleared", () => {
    const records: SweepRecord[] = [{ logits: [5] }];
    const { result, rerender } = renderHook(
      ({ recs }) =>
        usePolicySweep({
          records: recs,
          policy: dummyPolicy,
          labelMap: dummyLabelMap,
          queueMap: dummyQueueMap,
        }),
      { initialProps: { recs: records } },
    );

    const worker = FakeWorker.latest!;
    rerender({ recs: [] });
    expect(result.current.error).toBeNull();

    act(() => {
      worker.onerror?.({ message: "late crash" } as ErrorEvent);
    });
    expect(result.current.error).toBeNull();
    expect(result.current.isComputing).toBe(false);
  });
});
