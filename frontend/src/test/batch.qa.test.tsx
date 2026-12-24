import fs from "node:fs";
import path from "node:path";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { LazyMotion, domMax } from "motion/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { BatchWorkspace } from "@/components/batch/BatchWorkspace";
import { MAX_BATCH_ITEMS, parseBatchInput } from "@/lib/batchCsv";
import { exportPredictionsCsv, sanitizeCsvCell } from "@/lib/batchExport";
import type { LabelMapData, QueueMapData } from "@/lib/policyMath";
import type {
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

function mockContractFetch(override?: (url: string, init?: RequestInit) => Response | Promise<Response> | null) {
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

  it("rejects missing text column and over-limit batch sizes", () => {
    const missing = parseBatchInput("id,notes\n1,hello");
    expect(missing.validationError).toMatch(/Missing required text column/i);

    const rows = ["message", ...Array.from({ length: MAX_BATCH_ITEMS + 1 }, (_, i) => `msg ${i}`)].join("\n");
    const over = parseBatchInput(rows);
    expect(over.validationError).toMatch(/exceeding the contract limit/i);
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
});
