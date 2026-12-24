import { useRef, useState } from "react";
import {
  AlertCircle,
  Download,
  FileSpreadsheet,
  Play,
  ShieldAlert,
  Square,
  Upload,
} from "lucide-react";
import {
  DEFAULT_CHUNK_SIZE,
  MAX_BATCH_ITEMS,
  MAX_CSV_BYTES,
  MAX_UI_BATCH_ROWS,
  type ParsedBatchResult,
} from "@/lib/batchCsv";
import type { ModelKey } from "@/lib/types";
import { cn } from "@/lib/utils";

export interface BatchUploadPanelProps {
  rawInput: string;
  fileName: string | null;
  inputMode: "upload" | "paste";
  model: ModelKey;
  parsed: ParsedBatchResult;
  isRunning: boolean;
  progress: { completed: number; total: number } | null;
  onInputModeChange: (mode: "upload" | "paste") => void;
  onRawInputChange: (value: string, fileName?: string | null) => void;
  onModelChange: (model: ModelKey) => void;
  onLoadSample: () => void;
  onDownloadExampleCsv: () => void;
  onRunBatch: () => void;
  onCancelBatch: () => void;
}

export function BatchUploadPanel({
  rawInput,
  fileName,
  inputMode,
  model,
  parsed,
  isRunning,
  progress,
  onInputModeChange,
  onRawInputChange,
  onModelChange,
  onLoadSample,
  onDownloadExampleCsv,
  onRunBatch,
  onCancelBatch,
}: BatchUploadPanelProps) {
  const fileInputRef = useRef<HTMLInputElement>(null);
  const [dragActive, setDragActive] = useState(false);
  const [fileError, setFileError] = useState<string | null>(null);

  const readFile = async (file: File) => {
    if (file.size > MAX_CSV_BYTES) {
      const sizeMb = (file.size / 1_048_576).toFixed(2);
      const limitMb = (MAX_CSV_BYTES / 1_048_576).toFixed(0);
      setFileError(
        `File "${file.name}" (${sizeMb} MB) exceeds ${limitMb} MB limit. Split the file or reduce rows.`,
      );
      onRawInputChange("", null);
      return;
    }
    setFileError(null);
    const buffer = await file.arrayBuffer();
    let text: string;
    try {
      text = new TextDecoder("utf-8", { fatal: true }).decode(buffer);
    } catch {
      text = new TextDecoder("windows-1252").decode(buffer);
    }
    onRawInputChange(text, file.name);
  };

  const handleDrop = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setDragActive(false);
    const file = e.dataTransfer.files?.[0];
    if (file) void readFile(file);
  };

  const canRun = !isRunning && parsed.items.length > 0 && !parsed.validationError;
  const pct =
    progress && progress.total > 0
      ? Math.min(1, progress.completed / progress.total)
      : 0;

  return (
    <section
      aria-label="Batch intake"
      className="border border-[var(--border-hairline)] bg-[var(--bg-surface)]"
    >
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--border-hairline)] px-4 py-3">
        <div className="flex items-center gap-1" role="group" aria-label="Input mode">
          <button
            type="button"
            onClick={() => onInputModeChange("upload")}
            aria-pressed={inputMode === "upload"}
            className={cn(
              "min-h-[44px] cursor-pointer rounded-[2px] border px-3 text-xs font-medium",
              inputMode === "upload"
                ? "border-[var(--ink-primary)] bg-[var(--ink-primary)] text-[var(--ink-inverse)]"
                : "border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]",
            )}
          >
            Upload File
          </button>
          <button
            type="button"
            onClick={() => onInputModeChange("paste")}
            aria-pressed={inputMode === "paste"}
            className={cn(
              "min-h-[44px] cursor-pointer rounded-[2px] border px-3 text-xs font-medium",
              inputMode === "paste"
                ? "border-[var(--ink-primary)] bg-[var(--ink-primary)] text-[var(--ink-inverse)]"
                : "border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]",
            )}
          >
            Paste Rows
          </button>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <div className="flex items-center gap-1" role="group" aria-label="Model selection">
            {(
              [
                { key: "tuned", label: "Tuned (calibrated, T fit on OOF)" },
                { key: "baseline", label: "Vanilla fine-tune (Rung 0, raw softmax)" },
              ] as const
            ).map(({ key, label }) => (
              <button
                key={key}
                type="button"
                aria-pressed={model === key}
                onClick={() => onModelChange(key)}
                className={cn(
                  "min-h-[44px] cursor-pointer rounded-[2px] border px-3 text-xs font-medium",
                  model === key
                    ? "border-[var(--ink-primary)] bg-[var(--bg-subtle)] text-[var(--ink-primary)]"
                    : "border-[var(--border-hairline)] bg-[var(--bg-surface)] text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]",
                )}
              >
                {label}
              </button>
            ))}
          </div>

          <button
            type="button"
            onClick={onDownloadExampleCsv}
            className="inline-flex min-h-[44px] cursor-pointer items-center gap-1.5 rounded-[2px] border border-[var(--border-hairline)] bg-[var(--bg-surface)] px-3 text-xs font-medium text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]"
          >
            <Download className="h-3.5 w-3.5" aria-hidden="true" />
            Example CSV
          </button>

          <button
            type="button"
            onClick={() => {
              setFileError(null);
              onLoadSample();
            }}
            className="inline-flex min-h-[44px] cursor-pointer items-center gap-1.5 rounded-[2px] border border-[var(--border-control)] bg-[var(--bg-surface)] px-3 text-xs font-medium text-[var(--ink-primary)] hover:bg-[var(--bg-subtle)]"
          >
            <FileSpreadsheet className="h-3.5 w-3.5" aria-hidden="true" />
            Load Sample Batch
          </button>
        </div>
      </div>

      <div className="flex flex-col gap-3 p-4">
        {inputMode === "upload" ? (
          <div
            onDragOver={(e) => {
              e.preventDefault();
              setDragActive(true);
            }}
            onDragLeave={() => setDragActive(false)}
            onDrop={handleDrop}
            className={cn(
              "flex flex-col items-center justify-center gap-2 rounded-[2px] border border-dashed px-4 py-6 text-center transition-colors",
              dragActive
                ? "border-[var(--ink-primary)] bg-[var(--bg-subtle)]"
                : "border-[var(--border-control)] bg-[var(--bg-canvas)]",
            )}
          >
            <Upload className="h-5 w-5 text-[var(--ink-secondary)]" aria-hidden="true" />
            <p className="text-sm font-medium text-[var(--ink-primary)]">
              Drop a .csv, .tsv, .json, .jsonl, or .txt file
            </p>
            <p className="text-xs text-[var(--ink-secondary)]">
              Limits: max {MAX_UI_BATCH_ROWS} rows (chunked {DEFAULT_CHUNK_SIZE}/req, API cap{" "}
              {MAX_BATCH_ITEMS}) · max {(MAX_CSV_BYTES / 1_048_576).toFixed(0)} MB · RFC 4180 quotes supported
            </p>
            <input
              ref={fileInputRef}
              type="file"
              accept=".csv,.tsv,.json,.jsonl,.txt,text/csv,text/plain,application/json"
              className="sr-only"
              aria-label="Upload batch file"
              onChange={(e) => {
                const file = e.target.files?.[0];
                if (file) void readFile(file);
                e.target.value = "";
              }}
            />
            <button
              type="button"
              onClick={() => fileInputRef.current?.click()}
              className="mt-1 min-h-[44px] cursor-pointer rounded-[2px] border border-[var(--border-control)] bg-[var(--bg-surface)] px-4 text-xs font-medium text-[var(--ink-primary)] hover:bg-[var(--bg-subtle)]"
            >
              Choose File
            </button>
          </div>
        ) : (
          <div className="flex flex-col gap-1.5">
            <label
              htmlFor="batch-paste-input"
              className="text-xs font-medium text-[var(--ink-secondary)]"
            >
              Paste CSV/TSV with headers, JSON array, JSONL, or one message per line
            </label>
            <textarea
              id="batch-paste-input"
              value={rawInput}
              onChange={(e) => {
                if (fileError) setFileError(null);
                onRawInputChange(e.target.value, null);
              }}
              rows={6}
              placeholder={"id,message,intent\nt1,\"my card was swallowed\",card_swallowed"}
              className="w-full rounded-[2px] border border-[var(--border-control)] bg-[var(--bg-canvas)] p-3 font-mono-code text-xs text-[var(--ink-primary)] placeholder:text-[var(--ink-muted)]"
            />
          </div>
        )}

        <div className="flex flex-wrap items-center gap-2 rounded-[2px] border border-[var(--border-hairline)] bg-[var(--bg-canvas)] px-3 py-2 text-xs text-[var(--ink-secondary)]">
          <ShieldAlert className="h-3.5 w-3.5 shrink-0 text-[var(--ink-primary)]" aria-hidden="true" />
          <span>
            Privacy notice: Do not upload or paste PII, card numbers, passwords, or real customer text. Raw text is never stored or logged.
          </span>
        </div>

        {rawInput.trim().length > 0 ? (
          <div className="flex flex-wrap items-center gap-x-4 gap-y-1 border-t border-[var(--border-hairline)] pt-3 text-xs text-[var(--ink-secondary)]">
            <span>
              Source:{" "}
              <strong className="font-mono-code font-medium text-[var(--ink-primary)]">
                {fileName ?? "pasted input"}
              </strong>
            </span>
            <span>
              Format:{" "}
              <strong className="font-mono-code font-medium uppercase text-[var(--ink-primary)]">
                {parsed.format}
              </strong>
            </span>
            <span>
              Valid rows:{" "}
              <strong className="font-mono-code tabular-nums font-medium text-[var(--ink-primary)]">
                {parsed.items.length}
              </strong>
            </span>
            {parsed.columnMapping.text ? (
              <span>
                Mapped:{" "}
                <span className="font-mono-code text-[var(--ink-primary)]">
                  text={parsed.columnMapping.text}
                  {parsed.columnMapping.id ? `, id=${parsed.columnMapping.id}` : ""}
                  {parsed.columnMapping.label ? `, label=${parsed.columnMapping.label}` : ""}
                </span>
              </span>
            ) : null}
            {parsed.columnMapping.ignoredColumns.length > 0 ? (
              <span>
                Ignored: {parsed.columnMapping.ignoredColumns.length} col(s)
              </span>
            ) : null}
            {parsed.unknownLabelCount > 0 ? (
              <span className="text-[var(--ink-primary)]">
                Unknown labels flagged:{" "}
                <strong className="font-mono-code tabular-nums">
                  {parsed.unknownLabelCount}
                </strong>{" "}
                (scored metrics exclude invalid labels)
              </span>
            ) : null}
          </div>
        ) : null}

        {fileError ? (
          <div
            role="alert"
            className="flex items-start gap-2 rounded-[2px] border border-[var(--verdict-escalate-border)] bg-[var(--verdict-escalate-bg)] px-3 py-2 text-xs text-[var(--verdict-escalate-fg)]"
          >
            <AlertCircle className="mt-0.5 h-3.5 w-3.5 shrink-0" aria-hidden="true" />
            <span>{fileError}</span>
          </div>
        ) : parsed.validationError && rawInput.trim().length > 0 ? (
          <div
            role="alert"
            className="flex items-start gap-2 rounded-[2px] border border-[var(--verdict-escalate-border)] bg-[var(--verdict-escalate-bg)] px-3 py-2 text-xs text-[var(--verdict-escalate-fg)]"
          >
            <AlertCircle className="mt-0.5 h-3.5 w-3.5 shrink-0" aria-hidden="true" />
            <span>{parsed.validationError}</span>
          </div>
        ) : null}

        <div className="flex flex-wrap items-center justify-between gap-3 pt-1">
          <div className="min-w-0 flex-1">
            {isRunning && progress ? (
              <div className="flex flex-col gap-1">
                <div className="flex justify-between text-xs text-[var(--ink-secondary)]">
                  <span>Routing chunks...</span>
                  <span className="font-mono-code tabular-nums">
                    {progress.completed} / {progress.total}
                  </span>
                </div>
                <div className="h-1.5 w-full overflow-hidden bg-[var(--bg-subtle)]">
                  <div
                    className="h-full w-full origin-left bg-[var(--ink-primary)] transition-transform duration-150"
                    style={{ transform: `scaleX(${pct})` }}
                  />
                </div>
              </div>
            ) : null}
          </div>

          <div className="flex items-center gap-2">
            {isRunning ? (
              <button
                type="button"
                onClick={onCancelBatch}
                className="inline-flex min-h-[44px] cursor-pointer items-center gap-1.5 rounded-[2px] border border-[var(--border-control)] bg-[var(--bg-surface)] px-4 text-xs font-medium text-[var(--ink-primary)] hover:bg-[var(--bg-subtle)]"
              >
                <Square className="h-3.5 w-3.5" aria-hidden="true" />
                Cancel
              </button>
            ) : null}
            <button
              type="button"
              onClick={onRunBatch}
              disabled={!canRun}
              className={cn(
                "inline-flex min-h-[44px] items-center gap-1.5 rounded-[2px] border px-5 text-xs font-medium",
                canRun
                  ? "cursor-pointer border-[var(--ink-primary)] bg-[var(--ink-primary)] text-[var(--ink-inverse)] hover:opacity-90"
                  : "cursor-not-allowed border-[var(--border-hairline)] bg-[var(--bg-subtle)] text-[var(--ink-muted)]",
              )}
            >
              <Play className="h-3.5 w-3.5" aria-hidden="true" />
              Run Batch
            </button>
          </div>
        </div>
      </div>
    </section>
  );
}
