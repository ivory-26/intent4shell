/**
 * Contract limits synced from contracts/openapi.yaml x-limits (v1.2.0).
 */
export const MAX_BATCH_ITEMS = 500;
export const MAX_UI_BATCH_ROWS = 5000;
export const MAX_TEXT_LEN = 2000;
export const MAX_CSV_BYTES = 5_242_880;
export const DEFAULT_CHUNK_SIZE = 150;

/** Column aliases matching docs/EVENT_DAY_DATA.md §2. */
export const TEXT_ALIASES = [
  "text",
  "message",
  "customer_message",
  "query",
  "utterance",
  "input",
  "body",
] as const;

export const ID_ALIASES = ["id", "ticket_id", "row_id", "message_id"] as const;

export const LABEL_ALIASES = [
  "label",
  "intent",
  "intent_name",
  "category",
  "label_name",
  "true_intent",
] as const;

export type DetectedBatchFormat = "csv" | "tsv" | "json" | "jsonl" | "lines";

export interface ParsedBatchItem {
  id: string;
  text: string;
  label?: string;
  label_valid?: boolean;
  rowIndex: number;
}

export interface ColumnMappingInfo {
  text: string | null;
  id: string | null;
  label: string | null;
  ignoredColumns: string[];
  headers: string[];
}

export interface BatchRowValidationIssue {
  rowIndex: number;
  id: string;
  code: "EMPTY_TEXT" | "TEXT_TOO_LONG" | "UNKNOWN_LABEL";
  message: string;
}

export interface ParsedBatchResult {
  items: ParsedBatchItem[];
  format: DetectedBatchFormat;
  delimiter: "," | ";" | "\t" | null;
  columnMapping: ColumnMappingInfo;
  rowIssues: BatchRowValidationIssue[];
  unknownLabelCount: number;
  hasLabels: boolean;
  validationError: string | null;
  byteSize: number;
}

const EMPTY_MAPPING: ColumnMappingInfo = {
  text: null,
  id: null,
  label: null,
  ignoredColumns: [],
  headers: [],
};

const stripBom = (s: string) => (s.startsWith("\uFEFF") ? s.slice(1) : s);
const autoRowId = (i: number) => `row_${String(i + 1).padStart(4, "0")}`;

function failResult(
  format: DetectedBatchFormat,
  byteSize: number,
  validationError: string,
  delimiter: "," | ";" | "\t" | null = null,
  columnMapping: ColumnMappingInfo = EMPTY_MAPPING,
): ParsedBatchResult {
  return {
    items: [],
    format,
    delimiter,
    columnMapping,
    rowIssues: [],
    unknownLabelCount: 0,
    hasLabels: false,
    validationError,
    byteSize,
  };
}

/**
 * RFC 4180 CSV/TSV parser supporting quoted fields, escaped quotes (""),
 * embedded newlines inside quotes, and CRLF / LF / CR line endings.
 */
export function parseDelimitedRecords(raw: string, delimiter: string): string[][] {
  const input = stripBom(raw);
  const rows: string[][] = [];
  let row: string[] = [];
  let field = "";
  let inQuotes = false;

  for (let i = 0; i < input.length; i++) {
    const ch = input[i];
    if (inQuotes) {
      if (ch === '"') {
        if (input[i + 1] === '"') {
          field += '"';
          i += 1;
        } else {
          inQuotes = false;
        }
      } else {
        field += ch;
      }
      continue;
    }
    if (ch === '"' && field.length === 0) {
      inQuotes = true;
      continue;
    }
    if (ch === delimiter) {
      row.push(field);
      field = "";
      continue;
    }
    if (ch === "\r" || ch === "\n") {
      if (ch === "\r" && input[i + 1] === "\n") i += 1;
      row.push(field);
      field = "";
      if (row.length > 1 || row[0] !== "") rows.push(row);
      row = [];
      continue;
    }
    field += ch;
  }

  row.push(field);
  if (row.length > 1 || row[0] !== "") rows.push(row);
  return rows;
}

function countOutsideQuotes(line: string, delim: string): number {
  let count = 0;
  let inQuotes = false;
  for (let i = 0; i < line.length; i++) {
    const ch = line[i];
    if (ch === '"') {
      if (inQuotes && line[i + 1] === '"') i += 1;
      else inQuotes = !inQuotes;
    } else if (!inQuotes && ch === delim) {
      count += 1;
    }
  }
  return count;
}

function detectDelimiter(header: string, fileName = ""): "," | ";" | "\t" | null {
  if (fileName.toLowerCase().endsWith(".tsv")) return "\t";
  const tabs = countOutsideQuotes(header, "\t");
  const semis = countOutsideQuotes(header, ";");
  const commas = countOutsideQuotes(header, ",");
  if (tabs > 0 && tabs >= commas && tabs >= semis) return "\t";
  if (semis > commas && semis > 0) return ";";
  return commas > 0 ? "," : null;
}

function matchAlias(headers: string[], aliases: readonly string[]) {
  const hits: { header: string; index: number }[] = [];
  for (let i = 0; i < headers.length; i++) {
    const norm = headers[i].trim().toLowerCase();
    if ((aliases as readonly string[]).includes(norm)) {
      hits.push({ header: headers[i].trim(), index: i });
    }
  }
  return {
    matched: hits[0]?.header ?? null,
    index: hits[0]?.index ?? -1,
    ambiguous: hits.length > 1 ? hits.map((h) => h.header) : [],
  };
}

function finalizeRows(
  items: ParsedBatchItem[],
  rowIssues: BatchRowValidationIssue[],
  format: DetectedBatchFormat,
  delimiter: "," | ";" | "\t" | null,
  columnMapping: ColumnMappingInfo,
  byteSize: number,
  emptyMsg: string,
): ParsedBatchResult {
  const seenIds = new Map<string, number>();
  const dedupedItems = items.map((item) => {
    const count = seenIds.get(item.id) ?? 0;
    seenIds.set(item.id, count + 1);
    if (count === 0) return item;
    return { ...item, id: `${item.id}__${count + 1}` };
  });
  const unknownLabelCount = rowIssues.filter((i) => i.code === "UNKNOWN_LABEL").length;
  const validationError =
    dedupedItems.length > MAX_UI_BATCH_ROWS
      ? `Batch has ${dedupedItems.length} valid rows, exceeding the UI limit of ${MAX_UI_BATCH_ROWS} rows (sent in chunks up to ${MAX_BATCH_ITEMS}/request).`
      : dedupedItems.length === 0
        ? emptyMsg
        : null;
  return {
    items: dedupedItems,
    format,
    delimiter,
    columnMapping,
    rowIssues,
    unknownLabelCount,
    hasLabels: dedupedItems.some((i) => Boolean(i.label)),
    validationError,
    byteSize,
  };
}

function pushValidatedItem(
  id: string,
  text: string,
  label: string | undefined,
  rowIndex: number,
  validLabels: Set<string> | undefined,
  items: ParsedBatchItem[],
  rowIssues: BatchRowValidationIssue[],
): void {
  const trimmedText = text.replace(/\0/g, "").trim();
  const cleanId = id.replace(/\0/g, "").trim() || autoRowId(rowIndex);
  const rawLabel = typeof label === "string" ? label.replace(/\0/g, "").trim() : "";

  if (!trimmedText) {
    rowIssues.push({
      rowIndex,
      id: cleanId,
      code: "EMPTY_TEXT",
      message: `Row ${rowIndex + 1} (${cleanId}) has empty text.`,
    });
    return;
  }
  if (trimmedText.length > MAX_TEXT_LEN) {
    rowIssues.push({
      rowIndex,
      id: cleanId,
      code: "TEXT_TOO_LONG",
      message: `Row ${rowIndex + 1} (${cleanId}) exceeds ${MAX_TEXT_LEN} characters.`,
    });
    return;
  }

  let labelValid: boolean | undefined;
  if (rawLabel) {
    labelValid = validLabels ? validLabels.has(rawLabel) : true;
    if (!labelValid) {
      rowIssues.push({
        rowIndex,
        id: cleanId,
        code: "UNKNOWN_LABEL",
        message: `Unknown label "${rawLabel}" on row ${rowIndex + 1}.`,
      });
    }
  }

  items.push({
    id: cleanId,
    text: trimmedText,
    ...(rawLabel ? { label: rawLabel, label_valid: labelValid } : {}),
    rowIndex,
  });
}

function resolveMapping(headers: string[]) {
  const textMatch = matchAlias(headers, TEXT_ALIASES);
  const idMatch = matchAlias(headers, ID_ALIASES);
  const labelMatch = matchAlias(headers, LABEL_ALIASES);
  const used = new Set([textMatch.index, idMatch.index, labelMatch.index].filter((i) => i >= 0));
  const columnMapping: ColumnMappingInfo = {
    text: textMatch.matched,
    id: idMatch.matched,
    label: labelMatch.matched,
    ignoredColumns: headers.filter((_, idx) => !used.has(idx)),
    headers,
  };
  let error: string | null = null;
  if (textMatch.ambiguous.length > 1) {
    error = `Ambiguous text columns (${textMatch.ambiguous.join(", ")}). Keep exactly one of: ${TEXT_ALIASES.join(", ")}.`;
  } else if (textMatch.index < 0) {
    error = `Missing required text column. Accepted names: ${TEXT_ALIASES.join(", ")}.`;
  }
  return { textMatch, idMatch, labelMatch, columnMapping, error };
}

function parseObjectArray(
  records: unknown[],
  format: DetectedBatchFormat,
  byteSize: number,
  validLabels?: Set<string>,
): ParsedBatchResult {
  const headerSet = new Set<string>();
  for (const rec of records) {
    if (rec && typeof rec === "object" && !Array.isArray(rec)) {
      Object.keys(rec as Record<string, unknown>).forEach((k) => headerSet.add(k));
    }
  }
  const { textMatch, idMatch, labelMatch, columnMapping, error } = resolveMapping([...headerSet]);
  if (error) return failResult(format, byteSize, error, null, columnMapping);

  const items: ParsedBatchItem[] = [];
  const rowIssues: BatchRowValidationIssue[] = [];
  records.forEach((rec, idx) => {
    if (!rec || typeof rec !== "object" || Array.isArray(rec)) return;
    const obj = rec as Record<string, unknown>;
    const textVal = obj[textMatch.matched as string];
    const idVal = idMatch.matched ? obj[idMatch.matched] : undefined;
    const labelVal = labelMatch.matched ? obj[labelMatch.matched] : undefined;
    pushValidatedItem(
      idVal != null ? String(idVal) : autoRowId(idx),
      typeof textVal === "string" ? textVal : String(textVal ?? ""),
      labelVal != null ? String(labelVal) : undefined,
      idx,
      validLabels,
      items,
      rowIssues,
    );
  });
  return finalizeRows(items, rowIssues, format, null, columnMapping, byteSize, "No valid messages found in the input.");
}

/**
 * Parses CSV/TSV (comma or semicolon), JSON array / { items: [...] },
 * JSONL, or plain line-delimited text into validated batch items.
 */
export function parseBatchInput(
  rawInput: string,
  options?: { fileName?: string; validLabels?: Set<string>; maxBytes?: number },
): ParsedBatchResult {
  const cleaned = stripBom(rawInput);
  const byteSize = new TextEncoder().encode(cleaned).length;
  const maxBytes = options?.maxBytes ?? MAX_CSV_BYTES;
  if (byteSize > maxBytes) {
    return failResult(
      "csv",
      byteSize,
      `Input size (${(byteSize / 1_048_576).toFixed(2)} MB) exceeds the contract limit of ${(maxBytes / 1_048_576).toFixed(0)} MB.`,
    );
  }

  const trimmed = cleaned.trim();
  if (!trimmed) {
    return failResult("lines", byteSize, "Provide a CSV/TSV/JSON file or paste at least one message.");
  }

  const lowerName = (options?.fileName ?? "").toLowerCase();

  if (lowerName.endsWith(".json") || trimmed.startsWith("[") || trimmed.startsWith("{")) {
    try {
      const parsed = JSON.parse(trimmed) as unknown;
      if (Array.isArray(parsed)) return parseObjectArray(parsed, "json", byteSize, options?.validLabels);
      if (parsed && typeof parsed === "object" && Array.isArray((parsed as { items?: unknown }).items)) {
        return parseObjectArray((parsed as { items: unknown[] }).items, "json", byteSize, options?.validLabels);
      }
    } catch {
      // Fall through to JSONL
    }

    const lines = trimmed.split(/\r?\n/).filter((l) => l.trim().length > 0);
    if (lines.length > 0 && lines.every((l) => l.trim().startsWith("{"))) {
      try {
        return parseObjectArray(lines.map((l) => JSON.parse(l) as unknown), "jsonl", byteSize, options?.validLabels);
      } catch {
        return failResult("jsonl", byteSize, "Malformed JSON/JSONL input. Check syntax and try again.");
      }
    }
    if (lowerName.endsWith(".json")) {
      return failResult("json", byteSize, "JSON input must be an array of objects or { items: [...] }.");
    }
  }

  const firstLine = trimmed.split(/\r?\n/)[0] ?? "";
  const delimiter = detectDelimiter(firstLine, options?.fileName);
  const isExplicitDelimitedFile =
    lowerName.endsWith(".csv") || lowerName.endsWith(".tsv");

  if (delimiter !== null) {
    const records = parseDelimitedRecords(cleaned, delimiter);
    const format: DetectedBatchFormat = delimiter === "\t" ? "tsv" : "csv";
    if (records.length === 0) return failResult(format, byteSize, "The uploaded table is empty.", delimiter);

    const headers = records[0].map((h) => h.trim());
    const { textMatch, idMatch, labelMatch, columnMapping, error } = resolveMapping(headers);
    const shouldFallBackToLines =
      !isExplicitDelimitedFile &&
      textMatch.index < 0 &&
      textMatch.ambiguous.length <= 1;

    if (!shouldFallBackToLines) {
      if (error) return failResult(format, byteSize, error, delimiter, columnMapping);

      const items: ParsedBatchItem[] = [];
      const rowIssues: BatchRowValidationIssue[] = [];
      for (let r = 1; r < records.length; r++) {
        const row = records[r];
        pushValidatedItem(
          idMatch.index >= 0 ? row[idMatch.index] ?? "" : autoRowId(r - 1),
          row[textMatch.index] ?? "",
          labelMatch.index >= 0 ? row[labelMatch.index] : undefined,
          r - 1,
          options?.validLabels,
          items,
          rowIssues,
        );
      }
      return finalizeRows(
        items,
        rowIssues,
        format,
        delimiter,
        columnMapping,
        byteSize,
        "No valid messages found below the header row.",
      );
    }
  }

  const items: ParsedBatchItem[] = [];
  const rowIssues: BatchRowValidationIssue[] = [];
  cleaned.split(/\r?\n/).forEach((line, idx) => {
    if (!line.trim()) return;
    pushValidatedItem(autoRowId(items.length), line, undefined, idx, options?.validLabels, items, rowIssues);
  });
  return finalizeRows(
    items,
    rowIssues,
    "lines",
    null,
    { text: "line", id: null, label: null, ignoredColumns: [], headers: ["line"] },
    byteSize,
    "No valid messages found.",
  );
}
