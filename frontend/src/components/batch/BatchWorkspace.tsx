import { useEffect, useMemo, useRef, useState } from "react";
import { AlertCircle, FileCheck2 } from "lucide-react";
import { BatchLedgerTable } from "@/components/batch/BatchLedgerTable";
import { BatchSummaryRibbon } from "@/components/batch/BatchSummaryRibbon";
import { BatchUploadPanel } from "@/components/batch/BatchUploadPanel";
import { EmptyState } from "@/components/States";
import {
  ApiError,
  getApiMode,
  getEventInputSummary,
  getLabelMap,
  routeBatch,
  type EventInputSummary,
} from "@/lib/api";
import {
  DEFAULT_CHUNK_SIZE,
  parseBatchInput,
} from "@/lib/batchCsv";
import { buildSampleCsv, triggerFileDownload } from "@/lib/batchExport";
import {
  chunkBatchItems,
  mergeBatchResponses,
  SAMPLE_BATCH_ITEMS,
} from "@/lib/mockBatch";
import type { BatchRouteResponse, ModelKey } from "@/lib/types";

function sampleItemsToCsv(): string {
  const lines = ["id,message,intent"];
  for (const item of SAMPLE_BATCH_ITEMS) {
    const escapedText = `"${item.text.replace(/"/g, '""')}"`;
    lines.push(`${item.id},${escapedText},${item.label ?? ""}`);
  }
  return lines.join("\n");
}

export function BatchWorkspace() {
  const apiMode = getApiMode();
  const [inputMode, setInputMode] = useState<"upload" | "paste">("upload");
  const [rawInput, setRawInput] = useState("");
  const [fileName, setFileName] = useState<string | null>(null);
  const [model, setModel] = useState<ModelKey>("tuned");
  const [validLabels, setValidLabels] = useState<Set<string> | undefined>(undefined);

  const [isRunning, setIsRunning] = useState(false);
  const [progress, setProgress] = useState<{ completed: number; total: number } | null>(null);
  const [batchResult, setBatchResult] = useState<BatchRouteResponse | null>(null);
  const [snapshotTextById, setSnapshotTextById] = useState<Map<string, string>>(
    () => new Map(),
  );
  const [executedModel, setExecutedModel] = useState<ModelKey>("tuned");
  const [elapsedMs, setElapsedMs] = useState<number | null>(null);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [announcement, setAnnouncement] = useState("");
  const [eventSummary, setEventSummary] = useState<EventInputSummary | null>(null);

  const abortRef = useRef<AbortController | null>(null);

  useEffect(() => {
    const controller = new AbortController();
    getLabelMap({ signal: controller.signal })
      .then((map) => setValidLabels(new Set(Object.values(map.id2label))))
      .catch(() => {
        // Fallback: server validates labels strictly.
      });
    getEventInputSummary({ signal: controller.signal })
      .then((data) => setEventSummary(data))
      .catch(() => {
        // Event-day card stays hidden when unavailable.
      });
    return () => {
      controller.abort();
      abortRef.current?.abort();
    };
  }, []);

  const parsed = useMemo(
    () => parseBatchInput(rawInput, { fileName: fileName ?? undefined, validLabels }),
    [rawInput, fileName, validLabels],
  );

  const handleLoadSample = () => {
    const csv = sampleItemsToCsv();
    setRawInput(csv);
    setFileName("sample_banking_batch.csv");
    setErrorMessage(null);
    setInputMode("paste");
    setAnnouncement("Sample batch loaded with 8 banking messages.");
  };

  const handleDownloadExampleCsv = () => {
    triggerFileDownload(
      buildSampleCsv(),
      "intentfit_example_batch.csv",
      "text/csv;charset=utf-8",
    );
  };

  const handleCancelBatch = () => {
    abortRef.current?.abort();
    abortRef.current = null;
    setIsRunning(false);
    setProgress(null);
    setAnnouncement("Batch routing cancelled.");
  };

  const handleRunBatch = async () => {
    if (parsed.items.length === 0 || parsed.validationError) return;

    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;

    setIsRunning(true);
    setErrorMessage(null);
    const runItems = parsed.items.slice();
    const runModel = model;
    const runTextMap = new Map<string, string>();
    for (const item of runItems) {
      runTextMap.set(item.id, item.text);
    }
    setProgress({ completed: 0, total: runItems.length });
    const started = performance.now();

    try {
      const chunks = chunkBatchItems(runItems, DEFAULT_CHUNK_SIZE);
      const responses: BatchRouteResponse[] = [];
      let completed = 0;

      for (const chunk of chunks) {
        const res = await routeBatch(
          {
            items: chunk.map((item) => ({
              id: item.id,
              text: item.text,
              ...(item.label ? { label: item.label } : {}),
            })),
            model: runModel,
          },
          { signal: controller.signal },
        );
        responses.push(res);
        completed += chunk.length;
        setProgress({ completed, total: runItems.length });
      }

      const merged = mergeBatchResponses(responses, runModel);
      const totalElapsed = performance.now() - started;
      setSnapshotTextById(runTextMap);
      setExecutedModel(runModel);
      setBatchResult(merged);
      setElapsedMs(totalElapsed);
      setAnnouncement(
        `Batch complete: ${merged.summary.n} processed, ${merged.summary.actions.AUTO_ROUTE} auto-routed, ${merged.summary.actions.AGENT_ASSIST} agent-assist, ${merged.summary.actions.HUMAN_ESCALATE} human-escalate.`,
      );
    } catch (err) {
      if (err instanceof DOMException && err.name === "AbortError") {
        return;
      }
      if (err instanceof ApiError) {
        if (err.status === 429) {
          setErrorMessage(
            "Rate limit reached (429). Wait a moment and retry the batch.",
          );
        } else if (err.isOffline) {
          setErrorMessage(
            "Unable to reach the routing API. Verify server connectivity and retry.",
          );
        } else {
          setErrorMessage(`${err.code}: ${err.message}`);
        }
      } else {
        setErrorMessage("Unexpected error while routing batch.");
      }
      setAnnouncement("Batch routing failed.");
    } finally {
      if (abortRef.current === controller) {
        abortRef.current = null;
        setIsRunning(false);
      }
    }
  };

  return (
    <div className="flex flex-col gap-5">
      <header className="flex flex-wrap items-end justify-between gap-3">
        <div className="flex flex-col gap-1">
          <h1 className="text-xl font-semibold tracking-tight text-[var(--ink-primary)]">
            Batch Routing Ledger
          </h1>
          <p className="text-sm text-[var(--ink-secondary)]">
            Upload CSV/TSV/JSON or paste messages to route in contract-bounded chunks with formula-safe export.
          </p>
        </div>
        {apiMode === "mock" ? (
          <span className="rounded-[2px] border border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-2.5 py-1 font-mono-code text-[11px] text-[var(--ink-secondary)]">
            illustrative mock mode
          </span>
        ) : null}
      </header>

      <div aria-live="polite" className="sr-only">
        {announcement}
      </div>

      {eventSummary ? (
        <aside
          aria-label="Event-day input summary"
          className="flex flex-col gap-2 border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-4 py-3 text-xs"
        >
          <div className="flex flex-wrap items-start justify-between gap-3">
            <div className="flex items-start gap-2.5">
              <FileCheck2 className="mt-0.5 h-4 w-4 shrink-0 text-[var(--ink-primary)]" aria-hidden="true" />
              <div className="flex flex-col gap-0.5">
                <span className="font-medium text-[var(--ink-primary)]">
                  Event-day evaluation summary ({eventSummary.file_name ?? eventSummary.source})
                </span>
                <span className="text-[11px] text-[var(--ink-secondary)]">
                  evaluation-only, never trained on
                </span>
                <span className="font-mono-code text-[11px] text-[var(--ink-secondary)]">
                  N={eventSummary.n} · provenance={eventSummary.provenance} · used_for_training=
                  {String(eventSummary.used_for_training)}
                  {eventSummary.file_sha256
                    ? ` · sha256=${eventSummary.file_sha256.slice(0, 8)}`
                    : ""}
                  {eventSummary.received_at
                    ? (() => {
                        const dt = new Date(eventSummary.received_at);
                        return ` · received=${Number.isNaN(dt.getTime()) ? eventSummary.received_at : `${dt.toISOString().replace("T", " ").slice(0, 16)}Z`}`;
                      })()
                    : ""}
                </span>
              </div>
            </div>
            {eventSummary.scored ? (
              <div className="flex flex-wrap items-center gap-3 font-mono-code text-[11px] tabular-nums text-[var(--ink-secondary)]">
                <span>
                  Top-1{" "}
                  {eventSummary.scored.accuracy_top1 != null
                    ? `${(eventSummary.scored.accuracy_top1 * 100).toFixed(1)}%`
                    : "—"}
                </span>
                <span>
                  Macro-F1{" "}
                  {eventSummary.scored.macro_f1 != null
                    ? eventSummary.scored.macro_f1.toFixed(3)
                    : "—"}
                </span>
                <span>
                  ECE{" "}
                  {eventSummary.scored.ece15 != null
                    ? eventSummary.scored.ece15.toFixed(4)
                    : "—"}
                </span>
              </div>
            ) : null}
          </div>
          <div className="flex flex-wrap items-center gap-x-4 gap-y-1 border-t border-[var(--border-hairline)] pt-2 font-mono-code text-[11px] tabular-nums text-[var(--ink-secondary)]">
            <span>
              AUTO={eventSummary.actions.AUTO_ROUTE} · ASSIST={eventSummary.actions.AGENT_ASSIST} · ESCALATE={eventSummary.actions.HUMAN_ESCALATE}
            </span>
            {typeof eventSummary.review_rate === "number" ? (
              <span>review_rate={(eventSummary.review_rate * 100).toFixed(1)}%</span>
            ) : null}
            {eventSummary.confidence_quantiles ? (
              <span>
                p50={eventSummary.confidence_quantiles.p50?.toFixed(2) ?? "—"} · p90=
                {eventSummary.confidence_quantiles.p90?.toFixed(2) ?? "—"} · p95=
                {eventSummary.confidence_quantiles.p95?.toFixed(2) ?? "—"} · p99=
                {eventSummary.confidence_quantiles.p99?.toFixed(2) ?? "—"}
              </span>
            ) : null}
          </div>
        </aside>
      ) : null}

      <BatchUploadPanel
        rawInput={rawInput}
        fileName={fileName}
        inputMode={inputMode}
        model={model}
        parsed={parsed}
        isRunning={isRunning}
        progress={progress}
        onInputModeChange={setInputMode}
        onRawInputChange={(value, nextFileName) => {
          setRawInput(value);
          setFileName(nextFileName ?? null);
          setErrorMessage(null);
        }}
        onModelChange={setModel}
        onLoadSample={handleLoadSample}
        onDownloadExampleCsv={handleDownloadExampleCsv}
        onRunBatch={() => void handleRunBatch()}
        onCancelBatch={handleCancelBatch}
      />

      {errorMessage ? (
        <div
          role="alert"
          className="flex items-start justify-between gap-3 border border-[var(--verdict-escalate-border)] bg-[var(--verdict-escalate-bg)] px-4 py-3 text-xs text-[var(--verdict-escalate-fg)]"
        >
          <div className="flex items-start gap-2">
            <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />
            <span>{errorMessage}</span>
          </div>
          <button
            type="button"
            onClick={() => void handleRunBatch()}
            className="min-h-[44px] shrink-0 cursor-pointer rounded-[2px] border border-[var(--verdict-escalate-border)] bg-[var(--bg-surface)] px-3 text-xs font-medium text-[var(--ink-primary)]"
          >
            Retry
          </button>
        </div>
      ) : null}

      {batchResult ? (
        <div className="flex flex-col gap-4">
          <BatchSummaryRibbon summary={batchResult.summary} elapsedMs={elapsedMs} />
          <BatchLedgerTable
            results={batchResult.results}
            textById={snapshotTextById}
            summary={batchResult.summary}
            model={executedModel}
          />
        </div>
      ) : !isRunning ? (
        <EmptyState
          title="No batch results yet"
          description="Upload a CSV/TSV/JSON file, paste messages, or click Load Sample Batch and Run Batch to inspect routing verdicts and export formula-safe predictions."
        />
      ) : null}
    </div>
  );
}
