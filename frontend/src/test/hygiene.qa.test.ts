import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";

const frontendDir = path.resolve(import.meta.dirname, "../..");
const srcDir = path.join(frontendDir, "src");

function collectFiles(dir: string, exts: string[]): string[] {
  const results: string[] = [];
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      results.push(...collectFiles(full, exts));
    } else if (exts.some((ext) => entry.name.endsWith(ext))) {
      results.push(full);
    }
  }
  return results;
}

const sourceFiles = collectFiles(srcDir, [".ts", ".tsx", ".css"]).filter(
  (f) => !f.endsWith("hygiene.qa.test.ts"),
);

describe("frontend static hygiene", () => {
  it("contains zero dangerouslySetInnerHTML usages in src/", () => {
    const hits = sourceFiles.filter((file) =>
      fs.readFileSync(file, "utf8").includes("dangerouslySetInnerHTML"),
    );
    expect(hits).toEqual([]);
  });

  it("contains zero baseUrl entries in tsconfig*.json", () => {
    const tsconfigs = fs
      .readdirSync(frontendDir)
      .filter((f) => /^tsconfig.*\.json$/.test(f));
    expect(tsconfigs.length).toBeGreaterThan(0);
    for (const file of tsconfigs) {
      const text = fs.readFileSync(path.join(frontendDir, file), "utf8");
      expect(text).not.toMatch(/"baseUrl"\s*:/);
    }
  });

  it("contains zero emojis in src/", () => {
    const emojiPattern = /\p{Extended_Pictographic}/u;
    const hits = sourceFiles.filter((file) =>
      emojiPattern.test(fs.readFileSync(file, "utf8")),
    );
    expect(hits).toEqual([]);
  });

  it("contains zero hardcoded evaluation numbers in placeholder App shell", () => {
    const appText = fs.readFileSync(path.join(srcDir, "App.tsx"), "utf8");
    expect(appText).not.toMatch(/\b\d{2}\.\d+%/);
    expect(appText).not.toMatch(/\b0\.\d{3,}\b/);
  });

  it("uses LazyMotion-strict m.* instead of direct motion.* imports in src/", () => {
    const hits = sourceFiles.filter((file) => {
      if (file.endsWith("features.ts")) return false;
      const text = fs.readFileSync(file, "utf8");
      return /import\s*\{[^}]*\bmotion\b[^}]*\}\s*from\s*["']motion\/react["']/.test(
        text,
      );
    });
    expect(hits).toEqual([]);
  });

  it("contains zero inline executable script tags in index.html", () => {
    const html = fs.readFileSync(path.join(frontendDir, "index.html"), "utf8");
    const scriptTags = [...html.matchAll(/<script\b([^>]*)>/gi)];
    for (const match of scriptTags) {
      const attrs = match[1];
      const isExternal = /\bsrc\s*=/i.test(attrs);
      const isJsonLd = /type\s*=\s*["']application\/ld\+json["']/i.test(attrs);
      expect(isExternal || isJsonLd).toBe(true);
    }
  });
});
