import fs from "node:fs";
import path from "node:path";
import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { LazyMotion, domMax } from "motion/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { BatchLedgerTable } from "@/components/batch/BatchLedgerTable";
import { BatchWorkspace } from "@/components/batch/BatchWorkspace";
import { MAX_CSV_BYTES, MAX_UI_BATCH_ROWS, parseBatchInput } from "@/lib/batchCsv";
import { exportPredictionsCsv, sanitizeCsvCell } from "@/lib/batchExport";
import { chunkBatchItems } from "@/lib/mockBatch";
import type { LabelMapData, QueueMapData } from "@/lib/policyMath";
import type {
  BatchRouteResultRow,
  CompareResponse,
  PolicyConfig,
  RouteResponse,
} from "@/lib/types";

const contractsDir = path.resolve(import.meta.dirname, "../../../contracts");
const queueMap = JSON.parse(
  fs.readFileSync(path.join(contractsDir, "queue_map.json"), "utf8"),
) as QueueMapData;
const labelMap = JSON.parse(
  fs.readFileSync(path.join(contractsDir, "label_map.json"), "utf8"),
) as LabelMapData;
const policy = JSON.parse(
  fs.readFileSync(path.join(contractsDir, "routing_policy.json"), "utf8"),
) as PolicyConfig;
const sampleRoute = JSON.parse(
  fs.readFileSync(path.join(contractsDir, "mocks/route_response.sample.json"), "utf8"),
) as RouteResponse;
const sampleCompare = JSON.parse(
  fs.readFileSync(path.join(contractsDir, "mocks/compare_response.sample.json"), "utf8"),
) as CompareResponse;

function mockContractFetch(override?: (url: string, init?: RequestInit) => Response | null | Promise<Response | null>) {
  return vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
    const url = String(input);
    if (override) {
      const custom = await override(url, init);
      if (custom) return custom;
    }
    const jsonRes = (data: unknown, status = 200) =>
      new Response(JSON.stringify(data), {
        status,
        headers: { "Content-Type": "application/json" },
      });
    if (url.includes("queue_map.json")) return jsonRes(queueMap);
    if (url.includes("label_map.json")) return jsonRes(labelMap);
    if (url.includes("routing_policy.json")) return jsonRes(policy);
    if (url.includes("route_response.sample.json")) return jsonRes(sampleRoute);
    if (url.includes("compare_response.sample.json")) return jsonRes(sampleCompare);
    if (url.includes("event_input_summary")) return jsonRes({}, 404);
    return jsonRes({}, 404);
  });
}

function renderBatch() {
  return render(
    <LazyMotion features={domMax} strict>
      <BatchWorkspace />
    </LazyMotion>,
  );
}

describe("Batch CSV/JSON parser & alias mapping", () => {
  it("parses RFC 4180 CSV with BOM, quoted commas, escaped quotes, embedded newlines, and column aliases", () => {
    const csv = `\uFEFFticket_id,customer_message,true_intent,extra_col\r\na1,"card ""swallowed"", at atm\nhelp",card_swallowed,ignored\r\na2,"unknown intent test",not_a_real_label,x`;
    const valid = new Set(Object.values(labelMap.id2label));
    const parsed = parseBatchInput(csv, { fileName: "judge.csv", validLabels: valid });

    expect(parsed.validationError).toBeNull();
    expect(parsed.format).toBe("csv");
    expect(parsed.columnMapping.text).toBe("customer_message");
    expect(parsed.columnMapping.id).toBe("ticket_id");
    expect(parsed.columnMapping.label).toBe("true_intent");
    expect(parsed.columnMapping.ignoredColumns).toEqual(["extra_col"]);
    expect(parsed.items).toHaveLength(2);
    expect(parsed.items[0].text).toBe('card "swallowed", at atm\nhelp');
    expect(parsed.items[0].label_valid).toBe(true);
    expect(parsed.items[1].label_valid).toBe(false);
    expect(parsed.unknownLabelCount).toBe(1);
  });

  it("parses semicolon CSV, TSV, JSON array, and JSONL", () => {
    const semi = parseBatchInput("id;query\n1;transfer delayed\n2;card lost");
    expect(semi.delimiter).toBe(";");
    expect(semi.items).toHaveLength(2);

    const tsv = parseBatchInput("id\tmessage\n1\trefund please", { fileName: "in.tsv" });
    expect(tsv.format).toBe("tsv");
    expect(tsv.items).toHaveLength(1);

    const json = parseBatchInput(JSON.stringify([{ ticket_id: "j1", utterance: "pin blocked" }]));
    expect(json.format).toBe("json");
    expect(json.items[0].id).toBe("j1");

    const jsonl = parseBatchInput('{"message":"one"}\n{"message":"two"}');
    expect(jsonl.format).toBe("jsonl");
    expect(jsonl.items).toHaveLength(2);
  });

  it("falls back to line mode for multi-line paste with commas while rejecting headerless .csv files", () => {
    const pasted = "my card was swallowed, please help\ntransfer delayed, still waiting";
    const parsedPaste = parseBatchInput(pasted);
    expect(parsedPaste.validationError).toBeNull();
    expect(parsedPaste.format).toBe("lines");
    expect(parsedPaste.items).toHaveLength(2);
    expect(parsedPaste.items[0].text).toBe("my card was swallowed, please help");

    const missing = parseBatchInput("id,notes\n1,hello", { fileName: "bad.csv" });
    expect(missing.validationError).toMatch(/Missing required text column/i);

    const thousandRows = ["id,message", ...Array.from({ length: 1000 }, (_, i) => `r${i},msg ${i}`)].join("\n");
    const parsed1k = parseBatchInput(thousandRows, { fileName: "batch_1k.csv" });
    expect(parsed1k.validationError).toBeNull();
    expect(parsed1k.items).toHaveLength(1000);
    expect(chunkBatchItems(parsed1k.items, 150).length).toBe(7);

    const rows = ["message", ...Array.from({ length: MAX_UI_BATCH_ROWS + 1 }, (_, i) => `msg ${i}`)].join("\n");
    const over = parseBatchInput(rows);
    expect(over.validationError).toMatch(/exceeding the UI limit/i);

    const dupIds = parseBatchInput("id,message\nrow_1,first msg\nrow_1,second msg\nrow_1,third msg");
    expect(dupIds.items.map((i) => i.id)).toEqual(["row_1", "row_1__2", "row_1__3"]);
  });

  it("chunks arrays cleanly into bounded slices", () => {
    const items = Array.from({ length: 320 }, (_, i) => i);
    const chunks = chunkBatchItems(items, 150);
    expect(chunks.map((c) => c.length)).toEqual([150, 150, 20]);
  });
});

describe("OWASP CSV formula-injection neutralization", () => {
  it("prefixes triggering cells with single quote, strips NUL, and quotes all fields", () => {
    expect(sanitizeCsvCell("=1+1")).toBe('"\'=1+1"');
    expect(sanitizeCsvCell("+SUM(A1:A2)")).toBe('"\'+SUM(A1:A2)"');
    expect(sanitizeCsvCell("-2+3")).toBe('"\'-2+3"');
    expect(sanitizeCsvCell("@cmd")).toBe('"\'@cmd"');
    expect(sanitizeCsvCell("\t=cmd")).toBe('"\'\t=cmd"');
    expect(sanitizeCsvCell("  =1+1")).toBe('"\'  =1+1"');
    expect(sanitizeCsvCell("abc\0def")).toBe('"abcdef"');
    expect(sanitizeCsvCell('say "hi"')).toBe('"say ""hi"""');

    const csv = exportPredictionsCsv([
      {
        id: "r1",
        text: "=HYPERLINK(\"http://evil\")",
        ok: true,
        prediction: sampleRoute,
      },
    ]);
    expect(csv).toContain('"\'=HYPERLINK(""http://evil"")"');
  });
});

describe("BatchWorkspace flow & error recovery", () => {
  afterEach(() => {
    vi.restoreAllMocks();
    vi.unstubAllEnvs();
  });

  it("loads sample batch, runs mock batch routing, filters by HUMAN_ESCALATE, expands row, and renders KPI summary", async () => {
    vi.stubEnv("VITE_API_MODE", "mock");
    mockContractFetch();

    renderBatch();

    expect(screen.getByRole("heading", { level: 1, name: "Batch Routing Ledger" })).toBeTruthy();

    fireEvent.click(screen.getByRole("button", { name: /load sample batch/i }));
    fireEvent.click(screen.getByRole("button", { name: /run batch/i }));

    await waitFor(() => {
      expect(screen.getByRole("region", { name: /batch routing summary/i })).toBeTruthy();
    });

    expect(screen.getByText("Export Filtered CSV")).toBeTruthy();
    expect(screen.getByText("Export JSON")).toBeTruthy();

    fireEvent.click(screen.getByRole("button", { name: "HUMAN_ESCALATE" }));
    const expandBtn = screen.getAllByRole("button", { name: /expand row/i })[0];
    fireEvent.click(expandBtn);

    expect(screen.getByText("Full Message")).toBeTruthy();
    expect(screen.getByText("Top-3 Probabilities")).toBeTruthy();
  });

  it("handles HTTP 429 rate-limit error gracefully with retry button", async () => {
    vi.stubEnv("VITE_API_MODE", "live");
    mockContractFetch((url) => {
      if (url.includes("/v1/route/batch")) {
        return new Response(
          JSON.stringify({
            error: {
              code: "RATE_LIMITED",
              message: "Too many requests",
              details: {},
              request_id: "req_0123456789abcdef",
            },
          }),
          { status: 429, headers: { "Content-Type": "application/json", "Retry-After": "0" } },
        );
      }
      return null;
    });

    renderBatch();
    fireEvent.click(screen.getByRole("button", { name: /load sample batch/i }));
    fireEvent.click(screen.getByRole("button", { name: /run batch/i }));

    await waitFor(() => {
      expect(screen.getByRole("alert").textContent).toMatch(/429|rate limit/i);
    });
    expect(screen.getByRole("button", { name: /retry/i })).toBeTruthy();
  });

  it("shows empty state, over-5MB file error when input is empty, and event-day provenance banner", async () => {
    vi.stubEnv("VITE_API_MODE", "live");
    mockContractFetch((url) => {
      if (url.includes("event_input_summary")) {
        return new Response(
          JSON.stringify({
            provenance: "measured_event_day_input",
            source: "event_day_input",
            used_for_training: false,
            received_at: "not-a-timestamp",
            file_name: "day2.csv",
            file_sha256: "ffeeddccbbaa99887766554433221100",
            n: 5,
            actions: { AUTO_ROUTE: 3, AGENT_ASSIST: 1, HUMAN_ESCALATE: 1 },
            review_rate: 0.4,
            confidence_quantiles: { p50: 0.84, p90: 0.96, p95: 0.97, p99: 0.99 },
            scored: {
              accuracy_top1: null,
              accuracy_top3: null,
              macro_f1: null,
              weighted_f1: null,
              ece15: null,
            },
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      return null;
    });

    renderBatch();
    expect(screen.getByText("No batch results yet")).toBeTruthy();
    await waitFor(() => {
      expect(screen.getByText("evaluation-only, never trained on")).toBeTruthy();
    });
    expect(screen.getByText(/received=not-a-timestamp/)).toBeTruthy();
    expect(screen.getByText(/Top-1 —/)).toBeTruthy();
    expect(screen.getByText(/Macro-F1 —/)).toBeTruthy();
    expect(screen.getByText(/ECE —/)).toBeTruthy();
    expect(screen.getByText(/review_rate=40.0%/)).toBeTruthy();

    const fileInput = screen.getByLabelText("Upload batch file");
    const bigFile = new File(["x"], "huge.csv", { type: "text/csv" });
    Object.defineProperty(bigFile, "size", { value: MAX_CSV_BYTES + 1024 });
    fireEvent.change(fileInput, { target: { files: [bigFile] } });

    await waitFor(() => {
      expect(screen.getByRole("alert").textContent).toMatch(/exceeds 5 MB limit/i);
    });
  });

  it("splits >150 rows across multiple POST /v1/route/batch requests and shows loading progress", async () => {
    vi.stubEnv("VITE_API_MODE", "live");
    const chunkSizes: number[] = [];
    let releaseFirst!: () => void;
    const firstGate = new Promise<void>((resolve) => {
      releaseFirst = resolve;
    });

    mockContractFetch(async (url, init) => {
      if (url.includes("/v1/route/batch")) {
        const body = JSON.parse(String(init?.body ?? "{}")) as {
          items: { id: string; text: string }[];
        };
        chunkSizes.push(body.items.length);
        if (chunkSizes.length === 1) {
          await firstGate;
        }
        return new Response(
          JSON.stringify({
            results: body.items.map((item) => ({
              id: item.id,
              ok: true,
              prediction: sampleRoute,
            })),
            summary: {
              n: body.items.length,
              ok: body.items.length,
              errors: 0,
              actions: { AUTO_ROUTE: body.items.length, AGENT_ASSIST: 0, HUMAN_ESCALATE: 0 },
              tiers: { HIGH: 0, MEDIUM: body.items.length, LOW: 0 },
              queues: { atm_cash: body.items.length },
              scored: null,
            },
            model: "tuned",
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      return null;
    });

    renderBatch();
    fireEvent.click(screen.getByRole("button", { name: "Paste Rows" }));
    const paste = Array.from({ length: 160 }, (_, i) => `Ticket ${i + 1} inquiry`).join("\n");
    fireEvent.change(screen.getByLabelText(/paste csv\/tsv/i), {
      target: { value: paste },
    });
    fireEvent.click(screen.getByRole("button", { name: /run batch/i }));

    await waitFor(() => {
      expect(screen.getByText("Routing chunks...")).toBeTruthy();
    });
    releaseFirst();

    await waitFor(() => {
      expect(screen.getByRole("region", { name: /batch routing summary/i })).toBeTruthy();
    });
    expect(chunkSizes).toEqual([150, 10]);
  });

  it("snapshots textById and executedModel after run so later edits do not corrupt results", async () => {
    vi.stubEnv("VITE_API_MODE", "mock");
    mockContractFetch();

    renderBatch();
    fireEvent.click(screen.getByRole("button", { name: "Paste Rows" }));
    fireEvent.change(screen.getByLabelText(/paste csv\/tsv/i), {
      target: { value: "id,message\ns1,Original message text" },
    });
    fireEvent.click(screen.getByRole("button", { name: /run batch/i }));

    await waitFor(() => {
      expect(screen.getByText("Original message text")).toBeTruthy();
    });

    fireEvent.change(screen.getByLabelText(/paste csv\/tsv/i), {
      target: { value: "id,message\ns1,Mutated after run" },
    });
    fireEvent.click(screen.getByRole("button", { name: /Vanilla fine-tune \(Rung 0, raw softmax\)/i }));

    expect(screen.getByText("Original message text")).toBeTruthy();
    expect(screen.queryByText("Mutated after run")).toBeNull();
    expect(screen.getByText(/Executed model:/)).toBeTruthy();
    expect(screen.getAllByText("Tuned (calibrated, T fit on OOF)").length).toBeGreaterThanOrEqual(2);
  });

  it("windows a 1,000-row batch so far fewer than 1,000 data rows mount and supports Review Queue toggle", () => {
    const results: BatchRouteResultRow[] = Array.from({ length: 1000 }, (_, i) => {
      const needsReview = i % 10 === 0;
      return {
        id: `row_${i}`,
        ok: true,
        prediction: {
          ...sampleRoute,
          action: needsReview ? "HUMAN_ESCALATE" : "AUTO_ROUTE",
          review_recommendation: needsReview ? "HUMAN_ESCALATE" : "AUTO_ROUTE",
          needs_review: needsReview,
        },
      };
    });
    const textById = new Map(results.map((r) => [r.id, `Message body for ${r.id}`]));

    render(
      <BatchLedgerTable
        results={results}
        textById={textById}
        summary={{
          n: 1000,
          ok: 1000,
          errors: 0,
          actions: { AUTO_ROUTE: 900, AGENT_ASSIST: 0, HUMAN_ESCALATE: 100 },
          tiers: { HIGH: 0, MEDIUM: 1000, LOW: 0 },
          queues: { atm_cash: 1000 },
          scored: null,
        }}
        model="tuned"
      />,
    );

    const mountedRows = screen.getAllByTestId("batch-ledger-row");
    expect(mountedRows.length).toBeLessThan(60);
    expect(screen.getByTestId("virtual-spacer-bottom")).toBeTruthy();

    const reviewBtn = screen.getByRole("button", { name: "Review Queue (100)" });
    fireEvent.click(reviewBtn);
    expect(screen.getByText("100 / 1000 rows")).toBeTruthy();

    // Expanding a row must keep windowing active on 1,000-row batches.
    fireEvent.click(screen.getAllByRole("button", { name: /expand row/i })[0]);
    expect(screen.getAllByTestId("batch-ledger-row").length).toBeLessThan(60);

    // Scroll down then apply search filter: scrollTop resets to 0 and matching rows render.
    const scroller = screen.getByTestId("batch-ledger-scroll");
    Object.defineProperty(scroller, "scrollTop", { value: 2400, writable: true, configurable: true });
    fireEvent.scroll(scroller);
    fireEvent.change(screen.getByLabelText("Search ledger rows"), {
      target: { value: "row_0" },
    });
    expect(scroller.scrollTop).toBe(0);
    expect(screen.getByText("1 / 1000 rows")).toBeTruthy();
    expect(screen.getByText("row_0")).toBeTruthy();
  });

  it("renders tier and queue counts inside BatchSummaryRibbon", async () => {
    vi.stubEnv("VITE_API_MODE", "mock");
    mockContractFetch();

    renderBatch();
    fireEvent.click(screen.getByRole("button", { name: /load sample batch/i }));
    fireEvent.click(screen.getByRole("button", { name: /run batch/i }));

    await waitFor(() => {
      expect(screen.getByRole("region", { name: /batch routing summary/i })).toBeTruthy();
    });

    const tierStrip = screen.getByLabelText("Risk tier counts");
    expect(within(tierStrip).getByText("HIGH")).toBeTruthy();
    expect(within(tierStrip).getByText("MEDIUM")).toBeTruthy();
    expect(within(tierStrip).getByText("LOW")).toBeTruthy();
    expect(screen.getByLabelText("Queue counts")).toBeTruthy();
  });
});
