import fs from "node:fs";
import path from "node:path";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { LazyMotion, domMax } from "motion/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { EvidenceWorkspace } from "@/components/evidence/EvidenceWorkspace";
import { applyPolicyPreset, fmtIsoDate, fmtNum, fmtPct } from "@/lib/evidenceMath";
import type { EvalSummaryReport } from "@/lib/evidenceTypes";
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
    expect(screen.getByRole("region", { name: /ablation ladder/i })).toBeTruthy();
    expect(screen.getByRole("region", { name: /policy workbench/i })).toBeTruthy();
    expect(screen.getByRole("region", { name: /volume scaling calculator/i })).toBeTruthy();
    expect(screen.getByRole("region", { name: /failure gallery/i })).toBeTruthy();

    // Apply to live API must be disabled in mock mode.
    const applyBtn = screen.getByRole("button", { name: /apply to live api/i });
    expect((applyBtn as HTMLButtonElement).disabled).toBe(true);

    // Interactive volume slider updates projected reviews/day cleanly.
    const slider = screen.getByLabelText(/daily volume/i);
    fireEvent.change(slider, { target: { value: "250000" } });
    expect(screen.getByText("250,000 msgs/day")).toBeTruthy();

    // Policy preset switch updates draft thresholds.
    fireEvent.click(screen.getByRole("button", { name: "conservative" }));
    expect(screen.getByRole("button", { name: "conservative" }).getAttribute("aria-pressed")).toBe("true");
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
});
