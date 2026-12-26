import {
  CartesianGrid,
  ReferenceLine,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { fmtCi, fmtNum, fmtPct, provenanceBadgeLabel } from "@/lib/evidenceMath";
import type { EvalSummaryReport } from "@/lib/evidenceTypes";

export interface CalibrationOodPanelProps {
  report: EvalSummaryReport;
}

export function CalibrationOodPanel({ report }: CalibrationOodPanelProps) {
  const tuned = report.models.tuned;
  const baseline = report.models.baseline;
  const deltas = report.deltas?.metrics;

  const baseBins = baseline.calibration?.reliability_bins ?? [];
  const tunedBins = tuned.calibration?.reliability_bins ?? [];
  const tunedReliabilityPts = tunedBins
    .filter((b) => b.mean_confidence != null && b.accuracy != null)
    .map((b) => ({
      confidence: Number(((b.mean_confidence as number) * 100).toFixed(1)),
      accuracy: Number(((b.accuracy as number) * 100).toFixed(1)),
    }));
  const baseReliabilityPts = baseBins
    .filter((b) => b.mean_confidence != null && b.accuracy != null)
    .map((b) => ({
      confidence: Number(((b.mean_confidence as number) * 100).toFixed(1)),
      accuracy: Number(((b.accuracy as number) * 100).toFixed(1)),
    }));
  const hasReliability = tunedReliabilityPts.length > 0 || baseReliabilityPts.length > 0;

  const tunedRc = tuned.risk_coverage?.points ?? [];
  const baseRc = baseline.risk_coverage?.points ?? [];
  const tunedRcPts = tunedRc
    .filter((pt) => pt.coverage != null && pt.accuracy != null)
    .map((pt) => ({
      coverage: Number(((pt.coverage as number) * 100).toFixed(1)),
      risk: Number(((1 - (pt.accuracy as number)) * 100).toFixed(2)),
    }));
  const baseRcPts = baseRc
    .filter((pt) => pt.coverage != null && pt.accuracy != null)
    .map((pt) => ({
      coverage: Number(((pt.coverage as number) * 100).toFixed(1)),
      risk: Number(((1 - (pt.accuracy as number)) * 100).toFixed(2)),
    }));
  const hasRc = tunedRcPts.length > 0 || baseRcPts.length > 0;
  // Key baseline risk-coverage points by rounded threshold so mismatched arrays stay aligned.
  const baseRcByThr = new Map(baseRc.map((p) => [p.threshold.toFixed(2), p]));
  const rcTableRows = tunedRc.map((pt) => {
    const key = pt.threshold.toFixed(2);
    const basePt = baseRcByThr.get(key);
    return {
      threshold: key,
      tunedCov: pt.coverage,
      tunedAcc: pt.accuracy,
      tunedRisk: pt.accuracy != null ? 1 - pt.accuracy : null,
      baseCov: basePt?.coverage ?? null,
      baseAcc: basePt?.accuracy ?? null,
      baseRisk: basePt?.accuracy != null ? 1 - (basePt.accuracy as number) : null,
    };
  });

  return (
    <div className="flex flex-col gap-4">
      <section
        aria-label="Headline evaluation KPIs"
        className="border border-[var(--border-hairline)] bg-[var(--bg-surface)]"
      >
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--border-hairline)] px-4 py-2.5 text-xs">
          <span className="font-medium text-[var(--ink-primary)]">
            Tuned (calibrated, T fit on OOF) vs Vanilla fine-tune (Rung 0, raw softmax)
          </span>
          <span className="font-mono-code text-[11px] text-[var(--ink-secondary)]">
            split={report.split?.name ?? "—"} · n={report.split?.n ?? report.test_eval_count ?? "—"} ·{" "}
            {provenanceBadgeLabel(report.provenance)}
          </span>
        </div>

        <div className="grid grid-cols-2 divide-x divide-y divide-[var(--border-hairline)] md:grid-cols-4 md:divide-y-0">
          <div className="flex flex-col gap-1 p-4">
            <span className="text-[11px] font-medium uppercase tracking-wide text-[var(--ink-muted)]">
              Top-1 Accuracy
            </span>
            <span className="font-mono-code text-2xl font-semibold tabular-nums text-[var(--ink-primary)]">
              {fmtPct(tuned.metrics.accuracy_top1)}
            </span>
            <span className="font-mono-code text-[11px] tabular-nums text-[var(--ink-secondary)]">
              Rung 0: {fmtPct(baseline.metrics.accuracy_top1)}
            </span>
            <span className="font-mono-code text-[11px] tabular-nums text-[var(--ink-muted)]">
              {fmtCi(deltas?.accuracy_top1?.ci_low, deltas?.accuracy_top1?.ci_high, 3, true)}
            </span>
          </div>

          <div className="flex flex-col gap-1 p-4">
            <span className="text-[11px] font-medium uppercase tracking-wide text-[var(--ink-muted)]">
              Macro-F1
            </span>
            <span className="font-mono-code text-2xl font-semibold tabular-nums text-[var(--ink-primary)]">
              {fmtNum(tuned.metrics.macro_f1, 3)}
            </span>
            <span className="font-mono-code text-[11px] tabular-nums text-[var(--ink-secondary)]">
              Rung 0: {fmtNum(baseline.metrics.macro_f1, 3)}
            </span>
            <span className="font-mono-code text-[11px] tabular-nums text-[var(--ink-muted)]">
              {fmtCi(deltas?.macro_f1?.ci_low, deltas?.macro_f1?.ci_high, 3)}
            </span>
          </div>

          <div className="flex flex-col gap-1 p-4">
            <span className="text-[11px] font-medium uppercase tracking-wide text-[var(--ink-muted)]">
              ECE-15 (Calibrated)
            </span>
            <span className="font-mono-code text-2xl font-semibold tabular-nums text-[var(--ink-primary)]">
              {fmtNum(tuned.metrics.ece15_calibrated, 3)}
            </span>
            <span className="font-mono-code text-[11px] tabular-nums text-[var(--ink-secondary)]">
              Raw: {fmtNum(tuned.metrics.ece15_raw, 3)} · Rung 0 raw: {fmtNum(baseline.metrics.ece15_raw, 3)}
            </span>
            <span className="font-mono-code text-[11px] tabular-nums text-[var(--ink-muted)]">
              {fmtCi(deltas?.ece15_calibrated?.ci_low, deltas?.ece15_calibrated?.ci_high, 3)}
            </span>
          </div>

          <div className="flex flex-col gap-1 p-4">
            <span className="text-[11px] font-medium uppercase tracking-wide text-[var(--ink-muted)]">
              Expected Cost / Msg
            </span>
            <span className="font-mono-code text-2xl font-semibold tabular-nums text-[var(--ink-primary)]">
              {fmtNum(report.cost?.expected_cost_per_message?.tuned?.value ?? report.headline?.expected_cost_per_message, 3)}
            </span>
            <span className="font-mono-code text-[11px] tabular-nums text-[var(--ink-secondary)]">
              Rung 0: {fmtNum(report.cost?.expected_cost_per_message?.baseline?.value, 3)}
            </span>
            <span className="font-mono-code text-[11px] tabular-nums text-[var(--ink-muted)]">
              {fmtCi(deltas?.expected_cost?.ci_low, deltas?.expected_cost?.ci_high, 3)}
            </span>
          </div>
        </div>
      </section>

      <div className="grid gap-4 lg:grid-cols-2">
        <section
          aria-label="Reliability diagram"
          className="flex flex-col gap-3 border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-4"
        >
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h2 className="text-sm font-semibold text-[var(--ink-primary)]">
              Reliability Diagram (Calibration)
            </h2>
            <span className="font-mono-code text-[11px] text-[var(--ink-muted)]">
              T={fmtNum(tuned.calibration?.temperature, 2)}
            </span>
          </div>
          {hasReliability ? (
            <div className="h-[220px] w-full">
              <ResponsiveContainer width="100%" height="100%">
                <ScatterChart>
                  <CartesianGrid stroke="var(--border-hairline)" strokeDasharray="3 3" />
                  <XAxis
                    type="number"
                    dataKey="confidence"
                    name="Mean confidence"
                    unit="%"
                    domain={[0, 100]}
                    tick={{ fontSize: 11, fill: "var(--ink-muted)" }}
                  />
                  <YAxis
                    type="number"
                    dataKey="accuracy"
                    name="Accuracy"
                    unit="%"
                    domain={[0, 100]}
                    tick={{ fontSize: 11, fill: "var(--ink-muted)" }}
                  />
                  <Tooltip cursor={{ strokeDasharray: "3 3" }} />
                  <ReferenceLine
                    segment={[{ x: 0, y: 0 }, { x: 100, y: 100 }]}
                    stroke="var(--border-control)"
                    strokeDasharray="4 4"
                  />
                  <Scatter
                    name="Tuned (calibrated)"
                    data={tunedReliabilityPts}
                    fill="var(--ink-primary)"
                    line={{ stroke: "var(--ink-primary)", strokeWidth: 2 }}
                  />
                  <Scatter
                    name="Vanilla fine-tune (Rung 0, raw)"
                    data={baseReliabilityPts}
                    fill="var(--ink-muted)"
                    line={{ stroke: "var(--ink-muted)", strokeWidth: 1.5 }}
                  />
                </ScatterChart>
              </ResponsiveContainer>
            </div>
          ) : (
            <p className="text-xs text-[var(--ink-muted)]">No reliability bins reported.</p>
          )}
        </section>

        <section
          aria-label="Risk-coverage curve"
          className="flex flex-col gap-3 border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-4"
        >
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h2 className="text-sm font-semibold text-[var(--ink-primary)]">
              Risk–Coverage Tradeoff
            </h2>
            <span className="font-mono-code text-[11px] text-[var(--ink-muted)]">
              AURC={fmtNum(tuned.risk_coverage?.aurc, 3)} · E-AURC={fmtNum(tuned.risk_coverage?.e_aurc, 3)}
            </span>
          </div>
          {hasRc ? (
            <>
              <div className="h-[220px] w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <ScatterChart>
                    <CartesianGrid stroke="var(--border-hairline)" strokeDasharray="3 3" />
                    <XAxis
                      type="number"
                      dataKey="coverage"
                      name="Coverage"
                      unit="%"
                      domain={[0, 100]}
                      tick={{ fontSize: 11, fill: "var(--ink-muted)" }}
                    />
                    <YAxis
                      type="number"
                      dataKey="risk"
                      name="Selective risk"
                      unit="%"
                      domain={["auto", "auto"]}
                      tick={{ fontSize: 11, fill: "var(--ink-muted)" }}
                    />
                    <Tooltip cursor={{ strokeDasharray: "3 3" }} />
                    <Scatter
                      name="Tuned (calibrated)"
                      data={tunedRcPts}
                      fill="var(--ink-primary)"
                      line={{ stroke: "var(--ink-primary)", strokeWidth: 2 }}
                    />
                    <Scatter
                      name="Vanilla fine-tune (Rung 0, raw)"
                      data={baseRcPts}
                      fill="var(--ink-muted)"
                      line={{ stroke: "var(--ink-muted)", strokeWidth: 1.5 }}
                    />
                  </ScatterChart>
                </ResponsiveContainer>
              </div>
              <div className="overflow-x-auto border-t border-[var(--border-hairline)] pt-2">
                <table className="w-full min-w-[440px] border-collapse text-left text-[11px]" aria-label="Risk-coverage data table">
                  <thead>
                    <tr className="border-b border-[var(--border-hairline)] text-[var(--ink-muted)]">
                      <th className="py-1 pr-2">Thresh.</th>
                      <th className="py-1 px-2 text-right">Tuned Cov</th>
                      <th className="py-1 px-2 text-right">Tuned Risk (Acc)</th>
                      <th className="py-1 px-2 text-right">Base Cov</th>
                      <th className="py-1 pl-2 text-right">Base Risk (Acc)</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[var(--border-hairline)] font-mono-code tabular-nums">
                    {rcTableRows.map((r) => (
                      <tr key={r.threshold}>
                        <td className="py-1 pr-2 text-[var(--ink-primary)]">{r.threshold}</td>
                        <td className="py-1 px-2 text-right">{fmtPct(r.tunedCov)}</td>
                        <td className="py-1 px-2 text-right">
                          {fmtPct(r.tunedRisk)} ({fmtPct(r.tunedAcc)})
                        </td>
                        <td className="py-1 px-2 text-right">{fmtPct(r.baseCov)}</td>
                        <td className="py-1 pl-2 text-right">
                          {fmtPct(r.baseRisk)} ({fmtPct(r.baseAcc)})
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </>
          ) : (
            <p className="text-xs text-[var(--ink-muted)]">No risk-coverage points reported.</p>
          )}
        </section>
      </div>

      <section
        aria-label="OOS detector bakeoff"
        className="border border-[var(--border-hairline)] bg-[var(--bg-surface)]"
      >
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--border-hairline)] px-4 py-2.5">
          <h2 className="text-sm font-semibold text-[var(--ink-primary)]">
            OOS Detector Comparison
          </h2>
          <span className="font-mono-code text-[11px] text-[var(--ink-muted)]">
            probe n={report.oos?.probe?.n ?? "—"} · threshold={fmtNum(report.oos?.operating_threshold, 2)}
            {report.oos?.probe?.synthetic ? " · synthetic (directional)" : ""}
          </span>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full min-w-[560px] border-collapse text-left text-xs">
            <thead>
              <tr className="border-b border-[var(--border-hairline)] bg-[var(--bg-canvas)] text-[11px] font-medium uppercase tracking-wide text-[var(--ink-muted)]">
                <th className="px-4 py-2">Signal</th>
                <th className="px-4 py-2 text-right">AUROC</th>
                <th className="px-4 py-2 text-right">FPR@95%TPR</th>
                <th className="px-4 py-2 text-right">TPR@1%FPR</th>
                <th className="px-4 py-2 text-right">Recall @ Thr</th>
                <th className="px-4 py-2 text-right">ID Flag Rate</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[var(--border-hairline)] font-mono-code tabular-nums">
              {(report.oos?.detector_bakeoff ?? []).map((row) => (
                <tr key={row.signal}>
                  <td className="px-4 py-2 text-[var(--ink-primary)]">{row.signal}</td>
                  <td className="px-4 py-2 text-right">{fmtNum(row.auroc, 3)}</td>
                  <td className="px-4 py-2 text-right">{fmtPct(row.fpr_at_95_tpr)}</td>
                  <td className="px-4 py-2 text-right">{fmtPct(row.tpr_at_1_fpr)}</td>
                  <td className="px-4 py-2 text-right">{fmtPct(row.recall_at_operating_threshold)}</td>
                  <td className="px-4 py-2 text-right">{fmtPct(row.id_flag_rate)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}
