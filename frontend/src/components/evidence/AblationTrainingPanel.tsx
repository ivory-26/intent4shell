import { useEffect, useMemo, useState } from "react";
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
  const seriesOptions = useMemo(() => {
    const map = new Map<string, { key: string; rung: number; fold: number; label: string }>();
    for (const e of trainingLog?.entries ?? []) {
      const fold = e.fold ?? 0;
      const key = `${e.rung}:${fold}`;
      if (!map.has(key)) {
        map.set(key, { key, rung: e.rung, fold, label: `Rung ${e.rung} · Fold ${fold}` });
      }
    }
    return [...map.values()].sort((a, b) => b.rung - a.rung || a.fold - b.fold);
  }, [trainingLog]);

  const [selectedSeries, setSelectedSeries] = useState<string>("");
  useEffect(() => {
    if (seriesOptions.length > 0 && !seriesOptions.some((o) => o.key === selectedSeries)) {
      setSelectedSeries(seriesOptions[0].key);
    }
  }, [seriesOptions, selectedSeries]);

  const activeSeries =
    seriesOptions.find((o) => o.key === selectedSeries) ?? seriesOptions[0] ?? null;

  const lossData = useMemo(() => {
    if (!trainingLog?.entries || !activeSeries) return [];
    return trainingLog.entries
      .filter((e) => e.rung === activeSeries.rung && (e.fold ?? 0) === activeSeries.fold)
      .sort((a, b) => a.epoch - b.epoch)
      .map((e) => ({
        epoch: `E${e.epoch}`,
        trainLoss: e.train_loss ?? null,
        valLoss: e.val_loss ?? null,
      }));
  }, [trainingLog, activeSeries]);

  const runSummaryRows = useMemo(() => {
    if (!trainingLog) return [];
    const runs = trainingLog.runs ?? [];
    if (runs.length > 0) {
      return runs.map((run, idx) => {
        const entry = trainingLog.entries.find(
          (e) => e.rung === run.rung && (run.fold == null || e.fold === run.fold),
        );
        return {
          key: `${run.rung}-${run.fold ?? idx}`,
          rung: run.rung,
          configPath: run.config_path ?? "—",
          gpu: run.gpu ?? entry?.gpu ?? "—",
          seed: run.seed ?? trainingLog.seed ?? null,
          lr: entry?.lr ?? null,
          epochs: run.epochs_completed ?? null,
          epochTimeS: entry?.epoch_time_s ?? null,
        };
      });
    }
    // Derive deterministic per-run rows from entries when the optional runs array is omitted.
    const grouped = new Map<
      string,
      {
        key: string;
        rung: number;
        fold: number;
        gpu: string;
        seed: number | null;
        lr: number | null;
        epochs: number;
        epochTimeS: number | null;
      }
    >();
    for (const e of trainingLog.entries ?? []) {
      const fold = e.fold ?? 0;
      const key = `${e.rung}:${fold}`;
      const existing = grouped.get(key);
      if (!existing) {
        grouped.set(key, {
          key,
          rung: e.rung,
          fold,
          gpu: e.gpu ?? "—",
          seed: e.seed ?? trainingLog.seed ?? null,
          lr: e.lr ?? null,
          epochs: e.epoch,
          epochTimeS: e.epoch_time_s ?? null,
        });
      } else {
        existing.epochs = Math.max(existing.epochs, e.epoch);
        if (existing.gpu === "—" && e.gpu) existing.gpu = e.gpu;
        if (existing.seed == null && e.seed != null) existing.seed = e.seed;
        if (existing.lr == null && e.lr != null) existing.lr = e.lr;
        if (existing.epochTimeS == null && e.epoch_time_s != null) {
          existing.epochTimeS = e.epoch_time_s;
        }
      }
    }
    return [...grouped.values()]
      .sort((a, b) => b.rung - a.rung || a.fold - b.fold)
      .map((row) => ({
        key: row.key,
        rung: row.rung,
        configPath: "—",
        gpu: row.gpu,
        seed: row.seed,
        lr: row.lr,
        epochs: row.epochs,
        epochTimeS: row.epochTimeS,
      }));
  }, [trainingLog]);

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
              <div className="flex flex-wrap items-center gap-2">
                {seriesOptions.length > 0 ? (
                  <label className="flex items-center gap-1.5 text-[11px] text-[var(--ink-secondary)]">
                    <span>Series</span>
                    <select
                      aria-label="Training rung and fold"
                      value={activeSeries?.key ?? ""}
                      onChange={(e) => setSelectedSeries(e.target.value)}
                      className="min-h-[44px] cursor-pointer rounded-[2px] border border-[var(--border-control)] bg-[var(--bg-canvas)] px-2 font-mono-code text-[11px] text-[var(--ink-primary)]"
                    >
                      {seriesOptions.map((opt) => (
                        <option key={opt.key} value={opt.key}>
                          {opt.label}
                        </option>
                      ))}
                    </select>
                  </label>
                ) : null}
                <span className="font-mono-code text-[11px] text-[var(--ink-muted)]">
                  seed={trainingLog.seed ?? "—"} · {provenanceBadgeLabel(trainingLog.provenance)}
                </span>
              </div>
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
            {(trainingLog.runs?.length ?? 0) > 0 || (trainingLog.entries?.length ?? 0) > 0 ? (
              <div className="overflow-x-auto border-t border-[var(--border-hairline)] pt-3">
                <table className="w-full min-w-[520px] border-collapse text-left text-[11px]">
                  <thead>
                    <tr className="border-b border-[var(--border-hairline)] text-[var(--ink-muted)]">
                      <th className="py-1 pr-2">Rung</th>
                      <th className="py-1 px-2">Config</th>
                      <th className="py-1 px-2">GPU</th>
                      <th className="py-1 px-2 text-right">Seed</th>
                      <th className="py-1 px-2 text-right">LR</th>
                      <th className="py-1 px-2 text-right">Epochs</th>
                      <th className="py-1 pl-2 text-right">Epoch s</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[var(--border-hairline)] font-mono-code tabular-nums">
                    {runSummaryRows.map((row) => (
                      <tr key={row.key}>
                        <td className="py-1 pr-2">R{row.rung}</td>
                        <td className="max-w-[160px] truncate py-1 px-2 text-[var(--ink-primary)]">
                          {row.configPath}
                        </td>
                        <td className="max-w-[140px] truncate py-1 px-2">{row.gpu}</td>
                        <td className="py-1 px-2 text-right">{row.seed ?? "—"}</td>
                        <td className="py-1 px-2 text-right">
                          {row.lr != null ? row.lr.toExponential(1) : "—"}
                        </td>
                        <td className="py-1 px-2 text-right">{row.epochs ?? "—"}</td>
                        <td className="py-1 pl-2 text-right">
                          {row.epochTimeS != null ? row.epochTimeS.toFixed(1) : "—"}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            ) : null}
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
            <div className="flex max-h-[420px] flex-col gap-2 overflow-y-auto pr-1">
              {(augmentation.examples ?? []).map((ex, i) => (
                <div
                  key={`${ex.intent}-${i}`}
                  data-testid="augmentation-example"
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
