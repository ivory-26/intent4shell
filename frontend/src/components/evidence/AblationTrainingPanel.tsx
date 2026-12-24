import {
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { fmtNum, fmtPct, provenanceBadgeLabel } from "@/lib/evidenceMath";
import type {
  AblationTableReport,
  AugmentationReport,
  TrainingLogReport,
} from "@/lib/evidenceTypes";

export interface AblationTrainingPanelProps {
  ablation: AblationTableReport | null;
  trainingLog: TrainingLogReport | null;
  augmentation: AugmentationReport | null;
}

export function AblationTrainingPanel({
  ablation,
  trainingLog,
  augmentation,
}: AblationTrainingPanelProps) {
  const lossData = (trainingLog?.entries ?? []).map((e) => ({
    epoch: `E${e.epoch}`,
    trainLoss: e.train_loss ?? null,
    valLoss: e.val_loss ?? null,
  }));

  return (
    <div className="flex flex-col gap-4">
      {ablation ? (
        <section
          aria-label="Ablation ladder"
          className="border border-[var(--border-hairline)] bg-[var(--bg-surface)]"
        >
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--border-hairline)] px-4 py-2.5">
            <h2 className="text-sm font-semibold text-[var(--ink-primary)]">
              Ablation Ladder (Rung 0 → Rung 5)
            </h2>
            <span className="font-mono-code text-[11px] text-[var(--ink-secondary)]">
              {provenanceBadgeLabel(ablation.provenance)} · split={ablation.split?.name ?? "—"}
            </span>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full min-w-[680px] border-collapse text-left text-xs">
              <thead>
                <tr className="border-b border-[var(--border-hairline)] bg-[var(--bg-canvas)] text-[11px] font-medium uppercase tracking-wide text-[var(--ink-muted)]">
                  <th className="px-4 py-2">Rung</th>
                  <th className="px-4 py-2">Configuration</th>
                  <th className="px-4 py-2">Status</th>
                  <th className="px-4 py-2 text-right">Top-1</th>
                  <th className="px-4 py-2 text-right">Macro-F1</th>
                  <th className="px-4 py-2 text-right">ECE-15</th>
                  <th className="px-4 py-2 text-right">NLL</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[var(--border-hairline)] font-mono-code tabular-nums">
                {ablation.rows.map((row) => (
                  <tr
                    key={row.rung}
                    className={row.status === "not_run" ? "text-[var(--ink-muted)]" : ""}
                  >
                    <td className="px-4 py-2">R{row.rung}</td>
                    <td className="px-4 py-2 font-sans text-[var(--ink-primary)]">
                      {row.name}
                    </td>
                    <td className="px-4 py-2">{row.status}</td>
                    <td className="px-4 py-2 text-right">
                      {fmtPct(row.metrics?.accuracy_top1)}
                    </td>
                    <td className="px-4 py-2 text-right">
                      {fmtNum(row.metrics?.macro_f1, 3)}
                    </td>
                    <td className="px-4 py-2 text-right">
                      {fmtNum(row.metrics?.ece15, 3)}
                    </td>
                    <td className="px-4 py-2 text-right">
                      {fmtNum(row.metrics?.nll, 3)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      ) : null}

      <div className="grid gap-4 lg:grid-cols-2">
        {trainingLog ? (
          <section
            aria-label="Training loss curve"
            className="flex flex-col gap-3 border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-4"
          >
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h2 className="text-sm font-semibold text-[var(--ink-primary)]">
                Training Loss Curve
              </h2>
              <span className="font-mono-code text-[11px] text-[var(--ink-muted)]">
                seed={trainingLog.seed ?? "—"} · {provenanceBadgeLabel(trainingLog.provenance)}
              </span>
            </div>
            {lossData.length > 0 ? (
              <div className="h-[200px] w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={lossData}>
                    <CartesianGrid stroke="var(--border-hairline)" strokeDasharray="3 3" />
                    <XAxis dataKey="epoch" tick={{ fontSize: 11, fill: "var(--ink-muted)" }} />
                    <YAxis tick={{ fontSize: 11, fill: "var(--ink-muted)" }} />
                    <Tooltip />
                    <Line type="monotone" dataKey="trainLoss" name="Train loss" stroke="var(--ink-primary)" strokeWidth={2} />
                    <Line type="monotone" dataKey="valLoss" name="Val loss" stroke="var(--ink-muted)" strokeWidth={1.5} strokeDasharray="4 4" />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            ) : (
              <p className="text-xs text-[var(--ink-muted)]">No training epochs reported.</p>
            )}
          </section>
        ) : null}

        {augmentation ? (
          <section
            aria-label="Augmentation summary"
            className="flex flex-col gap-3 border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-4"
          >
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h2 className="text-sm font-semibold text-[var(--ink-primary)]">
                Noise Augmentation ({augmentation.applied_to ?? "train_fold_only"})
              </h2>
              <span className="font-mono-code text-[11px] text-[var(--ink-muted)]">
                realized={fmtPct(augmentation.rate?.realized)} · rows=
                {augmentation.counts?.rows_augmented ?? augmentation.total_rows_augmented ?? "—"}
              </span>
            </div>
            <p className="text-xs text-[var(--ink-secondary)]">
              Excluded splits: {(augmentation.never_on ?? ["val", "test", "oos"]).join(", ")}. Labels unchanged.
            </p>
            <div className="flex flex-col gap-2">
              {(augmentation.examples ?? []).slice(0, 3).map((ex, i) => (
                <div
                  key={`${ex.intent}-${i}`}
                  className="rounded-[2px] border border-[var(--border-hairline)] bg-[var(--bg-canvas)] p-2.5 text-xs"
                >
                  <div className="mb-1 flex items-center justify-between font-mono-code text-[10px] text-[var(--ink-muted)]">
                    <span>{ex.method}</span>
                    <span>{ex.intent}</span>
                  </div>
                  <div className="text-[var(--ink-secondary)]">Before: {ex.before}</div>
                  <div className="text-[var(--ink-primary)]">After: {ex.after}</div>
                </div>
              ))}
            </div>
          </section>
        ) : null}
      </div>
    </div>
  );
}
