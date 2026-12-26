import fs from "node:fs";
import path from "node:path";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { LazyMotion, domMax } from "motion/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { AblationTrainingPanel } from "@/components/evidence/AblationTrainingPanel";
import { ErrorGalleryPanel } from "@/components/evidence/ErrorGalleryPanel";
import { EvidenceWorkspace } from "@/components/evidence/EvidenceWorkspace";
import {
  computePolicyDiff,
  PolicyWorkbenchPanel,
} from "@/components/evidence/PolicyWorkbenchPanel";
import { ScaleWorkbenchPanel } from "@/components/evidence/ScaleWorkbenchPanel";
import { applyPolicyPreset, fmtIsoDate, fmtNum, fmtPct } from "@/lib/evidenceMath";
import type { EvalSummaryReport, K6SummaryReport } from "@/lib/evidenceTypes";
import type { PolicyConfig } from "@/lib/types";

const contractsDir = path.resolve(import.meta.dirname, "../../../contracts");
const readJson = (rel: string) =>
  JSON.parse(fs.readFileSync(path.join(contractsDir, rel), "utf8"));

const evalSummary = readJson("mocks/eval_summary.mock.json") as EvalSummaryReport;
const ablation = readJson("mocks/ablation_table.mock.json");
const trainingLog = readJson("mocks/training_log.mock.json");
const augmentation = readJson("mocks/augmentation_report.mock.json");
const errorTaxonomy = readJson("mocks/error_taxonomy.mock.json");
const k6Summary = readJson("mocks/k6_summary.mock.json");
const validationLogits = readJson("mocks/validation_logits.mock.json");
const policy = readJson("routing_policy.json") as PolicyConfig;
const labelMap = readJson("label_map.json");
const queueMap = readJson("queue_map.json");

function mockReportsFetch(overrides?: {
  evalSummary?: EvalSummaryReport | null;
  empty?: boolean;
}) {
  return vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
    const url = String(input);
    const jsonRes = (data: unknown, status = 200) =>
      new Response(JSON.stringify(data), {
        status,
        headers: { "Content-Type": "application/json" },
      });

    if (overrides?.empty) return jsonRes({}, 404);
    if (url.includes("eval_summary")) {
      return overrides?.evalSummary === null
        ? jsonRes({}, 404)
        : jsonRes(overrides?.evalSummary ?? evalSummary);
    }
    if (url.includes("ablation_table")) return jsonRes(ablation);
    if (url.includes("training_log")) return jsonRes(trainingLog);
    if (url.includes("augmentation_report")) return jsonRes(augmentation);
    if (url.includes("error_taxonomy")) return jsonRes(errorTaxonomy);
    if (url.includes("k6_summary")) return jsonRes(k6Summary);
    if (url.includes("validation_logits")) return jsonRes(validationLogits);
    if (url.includes("routing_policy.json")) return jsonRes(policy);
    if (url.includes("label_map.json")) return jsonRes(labelMap);
    if (url.includes("queue_map.json")) return jsonRes(queueMap);
    return jsonRes({}, 404);
  });
}

function renderEvidence() {
  return render(
    <LazyMotion features={domMax} strict>
      <EvidenceWorkspace />
    </LazyMotion>,
  );
}

describe("evidenceMath helpers", () => {
  it("formats nullable values honestly and applies policy presets without mutating base", () => {
    expect(fmtPct(null)).toBe("—");
    expect(fmtNum(undefined, 3)).toBe("—");
    expect(fmtIsoDate("invalid-ts")).toBe("invalid-ts");

    const baseHigh = policy.tier_thresholds.HIGH.auto_min_p1;
    const cons = applyPolicyPreset(policy, "conservative");
    const thru = applyPolicyPreset(policy, "throughput");
    expect(policy.tier_thresholds.HIGH.auto_min_p1).toBe(baseHigh);
    expect(cons.tier_thresholds.HIGH.auto_min_p1).toBeGreaterThan(baseHigh);
    expect(thru.tier_thresholds.HIGH.auto_min_p1).toBeLessThan(baseHigh);
  });
});

describe("EvidenceWorkspace QA", () => {
  afterEach(() => {
    vi.restoreAllMocks();
    vi.unstubAllEnvs();
  });

  it("renders dynamic report metrics, calibrated vs Rung 0 labels, ablation, policy workbench, scale calculator, and failure gallery", async () => {
    vi.stubEnv("VITE_API_MODE", "mock");
    mockReportsFetch();

    renderEvidence();

    expect(
      screen.getByRole("heading", { level: 1, name: "Evidence & Scale" }),
    ).toBeTruthy();

    await waitFor(() => {
      expect(screen.getByRole("region", { name: /headline evaluation kpis/i })).toBeTruthy();
    });

    expect(
      screen.getByText(/Tuned \(calibrated, T fit on OOF\) vs Vanilla fine-tune \(Rung 0, raw softmax\)/i),
    ).toBeTruthy();
    expect(screen.getByRole("region", { name: /per-tier scorecard/i })).toBeTruthy();
    expect(screen.getByRole("region", { name: /per-queue scorecard/i })).toBeTruthy();
    expect(screen.getByRole("region", { name: /ablation ladder/i })).toBeTruthy();
    expect(screen.getByText("ml/configs/rung0_vanilla.yaml")).toBeTruthy();
    expect(screen.getByText("Kaggle T4 x2 (placeholder)")).toBeTruthy();
    expect(screen.getByRole("region", { name: /policy workbench/i })).toBeTruthy();
    expect(screen.getByText(/Split:\s*val\s*\(n=1\)/i)).toBeTruthy();
    expect(screen.getByRole("region", { name: "Policy diff view" })).toBeTruthy();
    expect(screen.getByRole("region", { name: "Nested-CV stability bands" })).toBeTruthy();
    expect(screen.getByText("No changes from active policy")).toBeTruthy();
    expect(screen.getByRole("table", { name: "Risk-coverage data table" })).toBeTruthy();
    expect(screen.getByText("Recall @ Thr")).toBeTruthy();
    expect(screen.getAllByTestId("augmentation-example").length).toBeGreaterThan(3);
    expect(screen.getByRole("region", { name: /volume scaling calculator/i })).toBeTruthy();
    expect(screen.getByRole("region", { name: /failure gallery/i })).toBeTruthy();

    // Apply to live API must be disabled in mock mode.
    const applyBtn = screen.getByRole("button", { name: /apply to live api/i });
    expect((applyBtn as HTMLButtonElement).disabled).toBe(true);

    // Interactive volume slider updates projected reviews/day cleanly.
    const slider = screen.getByLabelText(/daily volume/i);
    fireEvent.change(slider, { target: { value: "250000" } });
    expect(screen.getByText("250,000 msgs/day")).toBeTruthy();

    // Policy preset switch updates draft thresholds and diff view.
    fireEvent.click(screen.getByRole("button", { name: "conservative" }));
    expect(screen.getByRole("button", { name: "conservative" }).getAttribute("aria-pressed")).toBe("true");
    expect(screen.queryByText("No changes from active policy")).toBeNull();
    expect(screen.getByText("tier_thresholds.MEDIUM.auto_min_p1")).toBeTruthy();
  });

  it("proves zero hardcoded metrics by rendering alternate JSON and nullable guards", async () => {
    vi.stubEnv("VITE_API_MODE", "mock");
    const customEval: EvalSummaryReport = {
      ...evalSummary,
      provenance: "measured",
      models: {
        baseline: {
          ...evalSummary.models.baseline,
          metrics: {
            accuracy_top1: null,
            macro_f1: null,
            ece15_raw: null,
          },
        },
        tuned: {
          ...evalSummary.models.tuned,
          metrics: {
            accuracy_top1: 0.777,
            macro_f1: 0.654,
            ece15_calibrated: null,
            ece15_raw: 0.111,
          },
        },
      },
    };
    mockReportsFetch({ evalSummary: customEval });

    renderEvidence();
    await waitFor(() => {
      expect(screen.getByText("77.7%")).toBeTruthy();
    });
    expect(screen.getByText("0.654")).toBeTruthy();
    expect(screen.getAllByText("Verified Artifact").length).toBeGreaterThanOrEqual(1);
    expect(screen.getAllByText("—").length).toBeGreaterThanOrEqual(1);
  });

  it("shows honest empty state when all reports return 404", async () => {
    vi.stubEnv("VITE_API_MODE", "mock");
    mockReportsFetch({ empty: true });

    renderEvidence();
    await waitFor(() => {
      expect(screen.getByText("No evidence reports available")).toBeTruthy();
    });
  });

  it("renders event-day card when only event_input_summary is available", async () => {
    vi.stubEnv("VITE_API_MODE", "live");
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = String(input);
      if (url.includes("event_input_summary")) {
        return new Response(
          JSON.stringify({
            provenance: "measured_event_day_input",
            source: "event_day_input",
            used_for_training: false,
            received_at: "2026-12-24T09:05:00Z",
            file_name: "only_event.csv",
            n: 12,
            actions: { AUTO_ROUTE: 8, AGENT_ASSIST: 2, HUMAN_ESCALATE: 2 },
            scored: { accuracy_top1: null, macro_f1: null, ece15: null },
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      return new Response("{}", { status: 404, headers: { "Content-Type": "application/json" } });
    });

    renderEvidence();
    await waitFor(() => {
      expect(screen.getByLabelText("Event-day evidence summary")).toBeTruthy();
    });
    expect(screen.getAllByText(/only_event\.csv/).length).toBeGreaterThanOrEqual(2);
    expect(screen.getByText("Verified Artifact")).toBeTruthy();
  });

  it("switches training rung/fold selector and clamps HIGH auto_min_p1 floor to assist_min_p1", () => {
    render(
      <AblationTrainingPanel
        ablation={null}
        augmentation={null}
        trainingLog={{
          entries: [
            { rung: 0, fold: 0, epoch: 1, train_loss: 0.9, val_loss: 0.8 },
            { rung: 4, fold: 1, epoch: 1, train_loss: 0.5, val_loss: 0.4 },
          ],
          runs: [],
        }}
      />,
    );
    const select = screen.getByLabelText("Training rung and fold") as HTMLSelectElement;
    expect(select.value).toBe("4:1");
    fireEvent.change(select, { target: { value: "0:0" } });
    expect(select.value).toBe("0:0");

    render(
      <PolicyWorkbenchPanel
        basePolicy={policy}
        evalSummary={evalSummary}
        records={[]}
        labelMap={null}
        queueMap={null}
      />,
    );
    const highSlider = screen.getByLabelText(/HIGH auto_min_p1/i) as HTMLInputElement;
    expect(Number(highSlider.min)).toBeGreaterThanOrEqual(policy.tier_thresholds.HIGH.assist_min_p1);
  });

  it("sends full multi-tier overlay payload on PUT /v1/policy", async () => {
    vi.stubEnv("VITE_API_MODE", "live");
    let capturedBody: Record<string, unknown> | null = null;
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const url = String(input);
      if (url.includes("/v1/policy") && init?.method === "PUT") {
        capturedBody = JSON.parse(String(init.body ?? "{}")) as Record<string, unknown>;
        return new Response(
          JSON.stringify({
            model: "tuned",
            base_version: "1.0.0",
            overlay_version: "ov-1",
            policy_overridden: true,
            policy,
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      return new Response("{}", { status: 404 });
    });

    render(
      <PolicyWorkbenchPanel
        basePolicy={policy}
        evalSummary={evalSummary}
        records={[]}
        labelMap={null}
        queueMap={null}
      />,
    );

    fireEvent.click(screen.getByRole("button", { name: "conservative" }));
    fireEvent.click(screen.getByRole("button", { name: /apply to live api/i }));

    await waitFor(() => {
      expect(capturedBody).not.toBeNull();
    });
    const body = capturedBody as unknown as {
      tier_thresholds: Record<string, unknown>;
      cost_matrix: Record<string, unknown>;
    };
    expect(Object.keys(body.tier_thresholds).sort()).toEqual(["HIGH", "LOW", "MEDIUM"]);
    expect(body.cost_matrix).toBeTruthy();
  });

  it("syncs minutesPerReview when k6 loads asynchronously and displays dynamic stage names", () => {
    const { rerender } = render(
      <ScaleWorkbenchPanel k6={null} defaultReviewRate={0.2} defaultCostPerMsg={0.25} />,
    );
    expect(screen.getByText("6.0 min")).toBeTruthy();

    const asyncK6: K6SummaryReport = {
      ...k6Summary,
      modes: [
        {
          mode: "custom_mode",
          runtime: "onnx_int8",
          stages: [
            { label: "burst_25x", vus: 25, p50_ms: 21, p95_ms: 55, p99_ms: 88, rps: 190 },
          ],
        },
      ],
      capacity: {
        measured_rps: { rps: 190, replicas_headroom_factor: 0.7 },
        projection_assumptions: { escalation_rate: 0.2, aht_minutes: 9.5 },
      },
    };
    rerender(
      <ScaleWorkbenchPanel k6={asyncK6} defaultReviewRate={0.2} defaultCostPerMsg={0.25} />,
    );
    expect(screen.getByText("9.5 min")).toBeTruthy();
    expect(screen.getByText(/burst_25x/)).toBeTruthy();
    expect(screen.getByText("88 ms")).toBeTruthy();
  });

  it("renders missing-input guards in ScaleWorkbenchPanel instead of 0 replicas or 0.0 FTE", () => {
    render(
      <ScaleWorkbenchPanel k6={null} defaultReviewRate={null} defaultCostPerMsg={null} />,
    );
    expect(screen.getByText("Requires k6_summary")).toBeTruthy();
    expect(screen.getAllByText("Requires eval_summary")).toHaveLength(2);
  });

  it("surfaces error banner and Retry button on HTTP 500 report failure", async () => {
    vi.stubEnv("VITE_API_MODE", "live");
    vi.spyOn(globalThis, "fetch").mockImplementation(async () => {
      return new Response(
        JSON.stringify({ error: { code: "INTERNAL_ERROR", message: "Backend unavailable", details: {} } }),
        { status: 500, headers: { "Content-Type": "application/json" } },
      );
    });

    renderEvidence();
    await waitFor(() => {
      expect(screen.getByRole("alert").textContent).toMatch(/Backend unavailable/i);
    });
    expect(screen.getByRole("button", { name: /retry/i })).toBeTruthy();
  });

  it("excludes sealed test split rows from Policy Workbench sweep", async () => {
    vi.stubEnv("VITE_API_MODE", "mock");
    const logitsBase = Array.from({ length: 77 }, (_, i) => (i === 18 ? 4.0 : -1.0));
    const mixedLogits = {
      ...validationLogits,
      records: [
        {
          id: "val_only_1",
          split: "val",
          intent: "card_swallowed",
          logits_baseline: logitsBase,
          logits_tuned: logitsBase,
        },
        {
          id: "test_sealed_1",
          split: "test",
          intent: "compromised_card",
          logits_baseline: logitsBase,
          logits_tuned: logitsBase,
        },
        {
          id: "unknown_split_1",
          intent: "card_arrival",
          logits_baseline: logitsBase,
          logits_tuned: logitsBase,
        },
      ],
    };
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = String(input);
      const jsonRes = (data: unknown) =>
        new Response(JSON.stringify(data), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      if (url.includes("validation_logits")) return jsonRes(mixedLogits);
      if (url.includes("routing_policy.json")) return jsonRes(policy);
      if (url.includes("label_map.json")) return jsonRes(labelMap);
      if (url.includes("queue_map.json")) return jsonRes(queueMap);
      return new Response("{}", { status: 404 });
    });

    renderEvidence();
    await waitFor(() => {
      expect(screen.getByText(/Split:\s*val\s*\(n=1\)/i)).toBeTruthy();
    });
  });

  it("derives config/hyperparam table rows from entries when trainingLog.runs is omitted", () => {
    render(
      <AblationTrainingPanel
        ablation={null}
        augmentation={null}
        trainingLog={{
          entries: [
            {
              rung: 4,
              fold: 0,
              epoch: 1,
              train_loss: 0.9,
              val_loss: 0.7,
              gpu: "gpu-t4",
              seed: 42,
              lr: 2e-5,
              epoch_time_s: 12.5,
            },
            {
              rung: 4,
              fold: 0,
              epoch: 2,
              train_loss: 0.5,
              val_loss: 0.4,
            },
          ],
          runs: undefined,
        }}
      />,
    );

    expect(screen.getByText("R4")).toBeTruthy();
    expect(screen.getByText("gpu-t4")).toBeTruthy();
    expect(screen.getByText("42")).toBeTruthy();
    expect(screen.getByText("2.0e-5")).toBeTruthy();
    expect(screen.getByText("12.5")).toBeTruthy();
  });

  it("refreshes draft from server policy on live DELETE /v1/policy reset and shows extended diff fields", async () => {
    vi.stubEnv("VITE_API_MODE", "live");
    const serverBase: PolicyConfig = structuredClone(policy);
    serverBase.tier_thresholds.HIGH.auto_min_p1 = 0.87;
    const onPolicyReset = vi.fn();

    let deleted = false;
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const url = String(input);
      if (url.includes("/v1/policy") && init?.method === "DELETE") {
        deleted = true;
        return new Response(null, { status: 204 });
      }
      if (url.includes("/v1/policy") && (!init?.method || init.method === "GET")) {
        return new Response(
          JSON.stringify({
            model: "tuned",
            base_version: "1.0.0",
            overlay_version: "base",
            policy_overridden: false,
            policy: serverBase,
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      return new Response("{}", { status: 404 });
    });

    render(
      <PolicyWorkbenchPanel
        basePolicy={policy}
        evalSummary={evalSummary}
        records={[]}
        labelMap={null}
        queueMap={null}
        onPolicyReset={onPolicyReset}
      />,
    );

    fireEvent.click(screen.getByRole("button", { name: "conservative" }));
    fireEvent.click(screen.getByRole("button", { name: "Reset" }));
    await waitFor(() => {
      expect(deleted).toBe(true);
      expect(onPolicyReset).toHaveBeenCalledWith(serverBase);
    });
    const highSlider = screen.getByLabelText(/HIGH auto_min_p1/i) as HTMLInputElement;
    expect(highSlider.value).toBe("0.87");

    // Verify extended diff comparison includes assist_min_p1, auto_max_entropy, and cost_matrix cells.
    const modified = structuredClone(policy);
    modified.tier_thresholds.HIGH.assist_min_p1 += 0.05;
    modified.tier_thresholds.LOW.auto_max_entropy -= 0.05;
    modified.cost_matrix.wrong_auto_route.MEDIUM += 1;
    modified.cost_matrix.wrong_auto_route.LOW += 0.5;
    modified.cost_matrix.missed_oos_auto_route += 2;
    const diffFields = computePolicyDiff(policy, modified).map((r) => r.field);
    expect(diffFields).toContain("tier_thresholds.HIGH.assist_min_p1");
    expect(diffFields).toContain("tier_thresholds.LOW.auto_max_entropy");
    expect(diffFields).toContain("cost_matrix.wrong_auto_route.MEDIUM");
    expect(diffFields).toContain("cost_matrix.wrong_auto_route.LOW");
    expect(diffFields).toContain("cost_matrix.missed_oos_auto_route");
  });

  it("renders empty-state message when ErrorGalleryPanel family filter matches zero rows", () => {
    render(
      <ErrorGalleryPanel
        taxonomy={{
          family_counts: { rare_family: 0 },
          records: [],
        }}
      />,
    );
    fireEvent.click(screen.getByRole("button", { name: "rare_family" }));
    expect(
      screen.getByText("No failure examples match this family filter."),
    ).toBeTruthy();
  });
});
