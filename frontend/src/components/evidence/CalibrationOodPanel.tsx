import {
  CartesianGrid,
  Line,
  LineChart,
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
  const rcData = tunedRc.map((pt, i) => ({
    threshold: pt.threshold.toFixed(2),
    tunedCoverage: pt.coverage != null ? Number((pt.coverage * 100).toFixed(1)) : null,
    tunedPrecision: pt.precision_queue != null ? Number((pt.precision_queue * 100).toFixed(1)) : null,
    basePrecision:
      baseRc[i]?.precision_queue != null
        ? Number(((baseRc[i].precision_queue as number) * 100).toFixed(1))
        : null,
  }));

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
          {rcData.length > 0 ? (
            <div className="h-[220px] w-full">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={rcData}>
                  <CartesianGrid stroke="var(--border-hairline)" strokeDasharray="3 3" />
                  <XAxis dataKey="threshold" tick={{ fontSize: 11, fill: "var(--ink-muted)" }} />
                  <YAxis domain={["auto", 100]} unit="%" tick={{ fontSize: 11, fill: "var(--ink-muted)" }} />
                  <Tooltip />
                  <Line type="monotone" dataKey="tunedPrecision" name="Tuned queue precision %" stroke="var(--ink-primary)" strokeWidth={2} />
                  <Line type="monotone" dataKey="basePrecision" name="Rung 0 queue precision %" stroke="var(--ink-muted)" strokeWidth={1.5} />
                </LineChart>
              </ResponsiveContainer>
            </div>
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
