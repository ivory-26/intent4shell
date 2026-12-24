import { execFileSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { describe, expect, it } from "vitest";
import type { ReasonCode, ReportName } from "../lib/types";

const syncScriptPath = path.resolve(
  import.meta.dirname,
  "../../scripts/sync-contracts.mjs",
);

function makeTempWorkspace() {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), "intentfit-sync-test-"));
  const frontendDir = path.join(root, "frontend");
  const scriptsDir = path.join(frontendDir, "scripts");
  fs.mkdirSync(scriptsDir, { recursive: true });
  const localScript = path.join(scriptsDir, "sync-contracts.mjs");
  fs.copyFileSync(syncScriptPath, localScript);
  return { root, frontendDir, localScript };
}

describe("contracts sync and frozen enums", () => {
  it("fails fast when ../contracts does not exist by default", () => {
    const { root, frontendDir, localScript } = makeTempWorkspace();
    try {
      expect(() =>
        execFileSync(process.execPath, [localScript], {
          cwd: frontendDir,
          encoding: "utf8",
          stdio: ["ignore", "pipe", "pipe"],
          env: { ...process.env, ALLOW_MISSING_CONTRACTS: "0" },
        }),
      ).toThrow();
    } finally {
      fs.rmSync(root, { recursive: true, force: true });
    }
  });

  it("warns and exits 0 when ../contracts is missing and ALLOW_MISSING_CONTRACTS=1", () => {
    const { root, frontendDir, localScript } = makeTempWorkspace();
    try {
      const output = execFileSync(process.execPath, [localScript], {
        cwd: frontendDir,
        encoding: "utf8",
        stdio: ["ignore", "pipe", "pipe"],
        env: { ...process.env, ALLOW_MISSING_CONTRACTS: "1" },
      });
      expect(typeof output).toBe("string");
      expect(fs.existsSync(path.join(frontendDir, "public", "contracts"))).toBe(
        true,
      );
    } finally {
      fs.rmSync(root, { recursive: true, force: true });
    }
  });

  it("copies label_map, queue_map, routing_policy*.json, and mocks", () => {
    const { root, frontendDir, localScript } = makeTempWorkspace();
    try {
      const contractsDir = path.join(root, "contracts");
      const mocksDir = path.join(contractsDir, "mocks");
      fs.mkdirSync(mocksDir, { recursive: true });
      fs.writeFileSync(path.join(contractsDir, "label_map.json"), "{}");
      fs.writeFileSync(path.join(contractsDir, "queue_map.json"), "{}");
      fs.writeFileSync(path.join(contractsDir, "routing_policy.json"), "{}");
      fs.writeFileSync(
        path.join(contractsDir, "routing_policy.tuned.json"),
        "{}",
      );
      fs.writeFileSync(path.join(mocksDir, "healthz.sample.json"), "{}");

      execFileSync(process.execPath, [localScript], {
        cwd: frontendDir,
        encoding: "utf8",
      });

      const outDir = path.join(frontendDir, "public", "contracts");
      expect(fs.existsSync(path.join(outDir, "label_map.json"))).toBe(true);
      expect(fs.existsSync(path.join(outDir, "queue_map.json"))).toBe(true);
      expect(fs.existsSync(path.join(outDir, "routing_policy.json"))).toBe(true);
      expect(
        fs.existsSync(path.join(outDir, "routing_policy.tuned.json")),
      ).toBe(true);
      expect(fs.existsSync(path.join(outDir, "healthz.sample.json"))).toBe(true);
    } finally {
      fs.rmSync(root, { recursive: true, force: true });
    }
  });

  it("fails fast when ../contracts exists but required files are missing", () => {
    const { root, frontendDir, localScript } = makeTempWorkspace();
    try {
      fs.mkdirSync(path.join(root, "contracts"), { recursive: true });
      expect(() =>
        execFileSync(process.execPath, [localScript], {
          cwd: frontendDir,
          encoding: "utf8",
          stdio: ["ignore", "pipe", "pipe"],
        }),
      ).toThrow();
    } finally {
      fs.rmSync(root, { recursive: true, force: true });
    }
  });

  it("matches the exact 9 ReasonCode and 9 ReportName values from openapi.yaml", () => {
    const openapiPath = path.resolve(
      import.meta.dirname,
      "../../../contracts/openapi.yaml",
    );
    const yamlText = fs.readFileSync(openapiPath, "utf8");

    const allowlistMatch = yamlText.match(/^x-report-allowlist:\s*\[([^\]]+)\]/m);
    expect(allowlistMatch).toBeTruthy();
    const specReports = allowlistMatch![1]
      .split(",")
      .map((s) => s.trim())
      .sort();

    const reasonMatch = yamlText.match(
      /^\s{4}ReasonCode:\r?\n\s{6}type:\s*string\r?\n\s{6}enum:\s*\[([^\]]+)\]/m,
    );
    expect(reasonMatch).toBeTruthy();
    const specReasons = reasonMatch![1]
      .split(",")
      .map((s) => s.trim())
      .sort();

    const reasonCodes: ReasonCode[] = [
      "AUTO_ROUTE_GATES_PASSED",
      "AGENT_ASSIST_CROSS_QUEUE_CONFLICT",
      "AGENT_ASSIST_LOW_MARGIN",
      "AGENT_ASSIST_HIGH_ENTROPY",
      "AGENT_ASSIST_P1_BELOW_AUTO_FLOOR",
      "HUMAN_ESCALATE_OOS_HIGH_ENERGY",
      "HUMAN_ESCALATE_CROSS_QUEUE_HIGH_RISK",
      "HUMAN_ESCALATE_CROSS_QUEUE_BELOW_ASSIST_FLOOR",
      "HUMAN_ESCALATE_P1_BELOW_ASSIST_FLOOR",
    ];
    const reportNames: ReportName[] = [
      "ablation_table",
      "eval_summary",
      "validation_logits",
      "error_taxonomy",
      "noisy_train_audit",
      "k6_summary",
      "training_log",
      "augmentation_report",
      "event_input_summary",
    ];
    expect(new Set(reasonCodes).size).toBe(9);
    expect(new Set(reportNames).size).toBe(9);
    expect([...reasonCodes].sort()).toEqual(specReasons);
    expect([...reportNames].sort()).toEqual(specReports);
  });
});
