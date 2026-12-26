import { useCallback, useEffect, useState } from "react";
import { AlertCircle, FileCheck2 } from "lucide-react";
import { AblationTrainingPanel } from "@/components/evidence/AblationTrainingPanel";
import { CalibrationOodPanel } from "@/components/evidence/CalibrationOodPanel";
import { ErrorGalleryPanel } from "@/components/evidence/ErrorGalleryPanel";
import { PolicyWorkbenchPanel } from "@/components/evidence/PolicyWorkbenchPanel";
import { ScaleWorkbenchPanel } from "@/components/evidence/ScaleWorkbenchPanel";
import { ScorecardPanel } from "@/components/evidence/ScorecardPanel";
import { EmptyState } from "@/components/States";
import {
  ApiError,
  getApiBaseUrl,
  getApiMode,
  getEventInputSummary,
  getLabelMap,
  getPolicy,
  getQueueMap,
  getReport,
  type EventInputSummary,
} from "@/lib/api";
import { fmtIsoDate, fmtNum, fmtPct, provenanceBadgeLabel } from "@/lib/evidenceMath";
import type {
  AblationTableReport,
  AugmentationReport,
  ErrorTaxonomyReport,
  EvalSummaryReport,
  K6SummaryReport,
  TrainingLogReport,
} from "@/lib/evidenceTypes";
import {
  adaptValidationLogitsRecord,
  type LabelMapData,
  type QueueMapData,
  type SweepRecord,
  type ValidationLogitsRecord,
} from "@/lib/policyMath";
import type { PolicyConfig } from "@/lib/types";

interface LoadedReports {
  evalSummary: EvalSummaryReport | null;
  ablation: AblationTableReport | null;
  trainingLog: TrainingLogReport | null;
  augmentation: AugmentationReport | null;
  errorTaxonomy: ErrorTaxonomyReport | null;
  k6: K6SummaryReport | null;
  eventSummary: EventInputSummary | null;
  policy: PolicyConfig | null;
  labelMap: LabelMapData | null;
  queueMap: QueueMapData | null;
  sweepRecords: SweepRecord[];
}

const EMPTY_REPORTS: LoadedReports = {
  evalSummary: null,
  ablation: null,
  trainingLog: null,
  augmentation: null,
  errorTaxonomy: null,
  k6: null,
  eventSummary: null,
  policy: null,
  labelMap: null,
  queueMap: null,
  sweepRecords: [],
};

async function safeFetch<T>(
  promise: Promise<T>,
  onError: (msg: string) => void,
): Promise<T | null> {
  try {
    return await promise;
  } catch (err) {
    if (err instanceof DOMException && err.name === "AbortError") throw err;
    if (err instanceof ApiError && (err.status === 404 || err.code === "MISSING_MOCK_CONTRACT")) {
      return null;
    }
    onError(err instanceof Error ? err.message : "Failed to load report.");
    return null;
  }
}

export function EvidenceWorkspace() {
  const apiMode = getApiMode();
  const [reports, setReports] = useState<LoadedReports>(EMPTY_REPORTS);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const loadAll = useCallback(async (signal?: AbortSignal) => {
    setLoading(true);
    setError(null);
    const fetchErrors: string[] = [];
    const recordError = (msg: string) => {
      if (!fetchErrors.includes(msg)) fetchErrors.push(msg);
    };
    try {
      const [
        evalSummary,
        ablation,
        trainingLog,
        augmentation,
        errorTaxonomy,
        k6,
        eventSummary,
        policyRes,
        labelMap,
        queueMap,
        logitsReport,
      ] = await Promise.all([
        safeFetch(getReport<EvalSummaryReport>("eval_summary", { signal }), recordError),
        safeFetch(getReport<AblationTableReport>("ablation_table", { signal }), recordError),
        safeFetch(getReport<TrainingLogReport>("training_log", { signal }), recordError),
        safeFetch(getReport<AugmentationReport>("augmentation_report", { signal }), recordError),
        safeFetch(getReport<ErrorTaxonomyReport>("error_taxonomy", { signal }), recordError),
        safeFetch(getReport<K6SummaryReport>("k6_summary", { signal }), recordError),
        safeFetch(getEventInputSummary({ signal }), recordError),
        safeFetch(getPolicy("tuned", { signal }), recordError),
        safeFetch(getLabelMap({ signal }), recordError),
        safeFetch(getQueueMap({ signal }), recordError),
        safeFetch(
          getReport<{ records?: ValidationLogitsRecord[] }>("validation_logits", {
            signal,
          }),
          recordError,
        ),
      ]);

      if (fetchErrors.length > 0) {
        setError(fetchErrors[0]);
      }

      const rawRecords = logitsReport?.records ?? [];
      // Strictly allowlist validation rows so sealed "test" (or unknown) splits never feed tuning sweeps.
      const valRecords = rawRecords.filter((rec) => rec.split === "val");
      const sweepRecords = valRecords.map((rec) =>
        adaptValidationLogitsRecord(rec, "tuned"),
      );

      setReports({
        evalSummary,
        ablation,
        trainingLog,
        augmentation,
        errorTaxonomy,
        k6,
        eventSummary,
        policy: policyRes?.policy ?? null,
        labelMap,
        queueMap,
        sweepRecords,
      });
    } catch (err) {
      if (err instanceof DOMException && err.name === "AbortError") return;
      setError(err instanceof Error ? err.message : "Failed to load evidence reports.");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    void loadAll(controller.signal);
    return () => controller.abort();
  }, [loadAll]);

  const hasAnyReport = Boolean(
    reports.evalSummary ||
      reports.ablation ||
      reports.trainingLog ||
      reports.augmentation ||
      reports.errorTaxonomy ||
      reports.k6 ||
      reports.eventSummary ||
      reports.policy,
  );

  const primaryProvenance = provenanceBadgeLabel(
    reports.evalSummary?.provenance ??
      reports.k6?.provenance ??
      reports.eventSummary?.provenance ??
      (apiMode === "mock" ? "illustrative" : null),
  );

  return (
    <div className="flex flex-col gap-5">
      <header className="flex flex-wrap items-end justify-between gap-3">
        <div className="flex flex-col gap-1">
          <h1 className="text-xl font-semibold tracking-tight text-[var(--ink-primary)]">
            Evidence & Scale
          </h1>
          <p className="text-sm text-[var(--ink-secondary)]">
            Evaluation reports, calibration curves, Policy Workbench, failure gallery, and CPU capacity projections.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2 font-mono-code text-[11px]">
          <span className="rounded-[2px] border border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-2.5 py-1 text-[var(--ink-secondary)]">
            {primaryProvenance}
          </span>
          {reports.evalSummary?.generated_at ? (
            <span className="text-[var(--ink-muted)]">
              generated={fmtIsoDate(reports.evalSummary.generated_at)}
            </span>
          ) : null}
        </div>
      </header>

      {error ? (
        <div
          role="alert"
          className="flex items-center justify-between gap-3 border border-[var(--verdict-escalate-border)] bg-[var(--verdict-escalate-bg)] px-4 py-3 text-xs text-[var(--verdict-escalate-fg)]"
        >
          <span className="flex items-center gap-2">
            <AlertCircle className="h-4 w-4 shrink-0" aria-hidden="true" />
            {error}
          </span>
          <button
            type="button"
            onClick={() => void loadAll()}
            className="min-h-[44px] cursor-pointer rounded-[2px] border border-[var(--verdict-escalate-border)] bg-[var(--bg-surface)] px-3 text-xs font-medium text-[var(--ink-primary)]"
          >
            Retry
          </button>
        </div>
      ) : null}

      {loading ? (
        <div
          role="status"
          aria-live="polite"
          className="border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-6 text-xs text-[var(--ink-secondary)]"
        >
          Loading evaluation and benchmark reports…
        </div>
      ) : !hasAnyReport ? (
        <EmptyState
          title="No evidence reports available"
          description="No /v1/reports/* JSON artifacts could be loaded. Sync mock contracts or verify backend report generation."
        />
      ) : (
        <div className="flex flex-col gap-5">
          {reports.eventSummary ? (
            <aside
              aria-label="Event-day evidence summary"
              className="flex flex-wrap items-center justify-between gap-2 border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-4 py-3 text-xs"
            >
              <span className="flex items-center gap-2 text-[var(--ink-primary)]">
                <FileCheck2 className="h-4 w-4 shrink-0" aria-hidden="true" />
                <span>
                  Event-day input ({reports.eventSummary.file_name ?? reports.eventSummary.source}) ·
                  evaluation-only, never trained on
                </span>
              </span>
              <span className="font-mono-code text-[11px] tabular-nums text-[var(--ink-secondary)]">
                N={reports.eventSummary.n} · received={fmtIsoDate(reports.eventSummary.received_at)} ·
                Top-1 {fmtPct(reports.eventSummary.scored?.accuracy_top1)} ·
                Macro-F1 {fmtNum(reports.eventSummary.scored?.macro_f1, 3)} ·
                ECE {fmtNum(reports.eventSummary.scored?.ece15, 4)}
              </span>
            </aside>
          ) : null}

          {reports.evalSummary ? (
            <>
              <CalibrationOodPanel report={reports.evalSummary} />
              <ScorecardPanel report={reports.evalSummary} />
            </>
          ) : null}

          <AblationTrainingPanel
            ablation={reports.ablation}
            trainingLog={reports.trainingLog}
            augmentation={reports.augmentation}
          />

          {reports.policy ? (
            <PolicyWorkbenchPanel
              basePolicy={reports.policy}
              evalSummary={reports.evalSummary}
              records={reports.sweepRecords}
              sweepSplit="val"
              labelMap={reports.labelMap}
              queueMap={reports.queueMap}
              onPolicyReset={(fresh) =>
                setReports((prev) => ({ ...prev, policy: fresh }))
              }
            />
          ) : null}

          <ScaleWorkbenchPanel
            k6={reports.k6}
            defaultReviewRate={reports.eventSummary?.review_rate ?? null}
            defaultCostPerMsg={
              reports.evalSummary?.cost?.expected_cost_per_message?.tuned?.value ??
              reports.evalSummary?.headline?.expected_cost_per_message ??
              null
            }
          />

          {reports.errorTaxonomy ? (
            <ErrorGalleryPanel taxonomy={reports.errorTaxonomy} />
          ) : null}

          <details className="border border-[var(--border-hairline)] bg-[var(--bg-surface)] p-4 text-xs">
            <summary className="cursor-pointer font-medium text-[var(--ink-primary)]">
              Inspect Raw Report JSON &amp; Links
            </summary>
            <div className="mt-3 flex flex-wrap gap-2 font-mono-code text-[11px]">
              {(
                [
                  "eval_summary",
                  "ablation_table",
                  "training_log",
                  "augmentation_report",
                  "error_taxonomy",
                  "k6_summary",
                  "event_input_summary",
                ] as const
              ).map((name) => {
                const href =
                  apiMode === "mock"
                    ? `/contracts/${name}.mock.json`
                    : `${getApiBaseUrl()}/v1/reports/${name}`;
                return (
                  <a
                    key={name}
                    href={href}
                    target="_blank"
                    rel="noreferrer"
                    className="rounded-[2px] border border-[var(--border-hairline)] bg-[var(--bg-canvas)] px-2 py-1 text-[var(--ink-primary)] underline-offset-2 hover:underline"
                  >
                    {name}
                  </a>
                );
              })}
            </div>
            <pre className="mt-3 max-h-[360px] overflow-auto rounded-[2px] border border-[var(--border-hairline)] bg-[var(--bg-canvas)] p-3 font-mono-code text-[11px] text-[var(--ink-secondary)]">
              {JSON.stringify(
                {
                  eval_summary: reports.evalSummary,
                  ablation_table: reports.ablation,
                  training_log: reports.trainingLog,
                  augmentation_report: reports.augmentation,
                  error_taxonomy: reports.errorTaxonomy,
                  k6_summary: reports.k6,
                  event_input_summary: reports.eventSummary,
                },
                null,
                2,
              )}
            </pre>
          </details>
        </div>
      )}
    </div>
  );
}

export default EvidenceWorkspace;
