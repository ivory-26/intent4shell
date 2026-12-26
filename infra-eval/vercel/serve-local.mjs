#!/usr/bin/env node
// serve-local.mjs — zero-dependency static server that APPROXIMATES the subset of
// Vercel routing used by frontend/vercel.json:
//   1. existing file in the output dir -> serve it;
//   2. otherwise the first matching rewrite (destination is a file path);
//   3. otherwise 404.
// Every header rule whose source matches the ORIGINAL request path applies, in
// config order, later rules overriding earlier ones for the same key.
//
// LOCAL VERIFICATION AID ONLY — not Vercel. Edge caching, redirects, cleanUrls,
// trailingSlash, filesystem-priority quirks and path-to-regexp source syntax are
// not emulated. `source` strings are treated as JavaScript regexes anchored to the
// full path (the repo's vercel.json is written that way).
//
// Usage:
//   node infra-eval/vercel/serve-local.mjs [--dir frontend/dist]
//        [--config frontend/vercel.json] [--port 4173] [--host 127.0.0.1]

import fs from "node:fs";
import http from "node:http";
import path from "node:path";

const USAGE = `Usage: node infra-eval/vercel/serve-local.mjs [options]

Approximate Vercel static-file routing for local verification (NOT Vercel).

Options:
  --dir <path>     Static output directory (default: frontend/dist)
  --config <path>  vercel.json to emulate (default: frontend/vercel.json)
  --port <port>    Port to listen on (default: 4173; 0 picks a free port)
  --host <host>    Host/interface to bind (default: 127.0.0.1)
  -h, --help       Show this help

Relative paths are resolved against the current working directory.`;

const CONTENT_TYPES = new Map(Object.entries({
  ".html": "text/html; charset=utf-8", ".htm": "text/html; charset=utf-8",
  ".js": "text/javascript; charset=utf-8", ".mjs": "text/javascript; charset=utf-8",
  ".css": "text/css; charset=utf-8", ".json": "application/json; charset=utf-8",
  ".svg": "image/svg+xml", ".woff2": "font/woff2", ".woff": "font/woff",
  ".txt": "text/plain; charset=utf-8", ".xml": "application/xml; charset=utf-8",
  ".ico": "image/x-icon", ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
  ".webp": "image/webp", ".map": "application/json; charset=utf-8", ".wasm": "application/wasm",
}));

function fail(message) { console.error(`serve-local: ${message}`); process.exit(2); }

function parseArgs(argv) {
  const opts = { dir: "frontend/dist", config: "frontend/vercel.json", port: 4173, host: "127.0.0.1" };
  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i];
    if (arg === "-h" || arg === "--help") {
      console.log(USAGE);
      process.exit(0);
    }
    if (!["--dir", "--config", "--port", "--host"].includes(arg)) fail(`unknown option: ${arg}\n\n${USAGE}`);
    if (i + 1 >= argv.length) fail(`missing value for ${arg}`);
    i += 1;
    opts[arg.slice(2)] = argv[i];
  }
  const port = Number(opts.port);
  if (!Number.isInteger(port) || port < 0 || port > 65535) fail(`invalid --port: ${opts.port}`);
  opts.port = port;
  return opts;
}

function compileSource(source, where) {
  if (typeof source !== "string" || source.length === 0) fail(`${where}: source must be a non-empty string`);
  const pattern = `${source.startsWith("^") ? "" : "^"}${source}${source.endsWith("$") ? "" : "$"}`;
  try {
    return new RegExp(pattern);
  } catch (err) {
    fail(`${where}: invalid regex source ${JSON.stringify(source)}: ${err.message}`);
  }
}

function loadConfig(configPath) {
  let raw;
  try {
    raw = fs.readFileSync(configPath, "utf8");
  } catch (err) {
    fail(`cannot read config ${configPath}: ${err.message}`);
  }
  let cfg;
  try {
    cfg = JSON.parse(raw);
  } catch (err) {
    fail(`invalid JSON in ${configPath}: ${err.message}`);
  }
  if (!cfg || typeof cfg !== "object" || Array.isArray(cfg)) fail(`${configPath}: expected a JSON object`);
  const list = (value) => (Array.isArray(value) ? value : []);
  const rewrites = list(cfg.rewrites).map((rule, i) => {
    if (!rule || typeof rule.source !== "string" || typeof rule.destination !== "string") {
      fail(`${configPath}: rewrites[${i}] needs string source and destination`);
    }
    return { regex: compileSource(rule.source, `${configPath}: rewrites[${i}]`), destination: rule.destination };
  });
  const headers = list(cfg.headers).map((rule, i) => {
    if (!rule || typeof rule.source !== "string") fail(`${configPath}: headers[${i}] needs a string source`);
    const entries = list(rule.headers).map((h, j) => {
      if (!h || typeof h.key !== "string" || typeof h.value !== "string") {
        fail(`${configPath}: headers[${i}].headers[${j}] needs string key and value`);
      }
      return { key: h.key, value: h.value };
    });
    return { regex: compileSource(rule.source, `${configPath}: headers[${i}]`), entries };
  });
  return { rewrites, headers };
}

const contentTypeFor = (filePath) =>
  CONTENT_TYPES.get(path.extname(filePath).toLowerCase()) ?? "application/octet-stream";

function decodePath(rawPath) {
  try { return decodeURIComponent(rawPath); } catch { return null; }
}

// Safe path segments, or null for traversal-like/unsafe paths.
function safeSegments(urlPath) {
  if (urlPath.includes("\0")) return null;
  const parts = urlPath.replace(/\\/g, "/").split("/");
  if (parts.some((part) => part === ".." || (process.platform === "win32" && part.includes(":")))) return null;
  return parts.filter((part) => part !== "" && part !== ".");
}

// Resolve a target inside the output dir (directories fall back to index.html) and
// confirm its real path stays inside the real output dir (symlink containment).
function resolveFile(realRoot, target) {
  try {
    let filePath = target;
    let stat = fs.statSync(filePath);
    if (stat.isDirectory()) {
      filePath = path.join(filePath, "index.html");
      stat = fs.statSync(filePath);
    }
    if (!stat.isFile()) return null;
    const real = fs.realpathSync(filePath);
    const prefix = realRoot.endsWith(path.sep) ? realRoot : realRoot + path.sep;
    if (real !== realRoot && !real.startsWith(prefix)) return null;
    return { filePath, size: stat.size };
  } catch {
    return null;
  }
}

function applyHeaders(res, pathname, headerRules) {
  const applied = new Map();
  for (const rule of headerRules) {
    if (!rule.regex.test(pathname)) continue;
    for (const { key, value } of rule.entries) applied.set(key.toLowerCase(), { key, value });
  }
  for (const { key, value } of applied.values()) res.setHeader(key, value);
}

function sendText(req, res, status, body) {
  const buf = Buffer.from(body, "utf8");
  res.statusCode = status;
  res.setHeader("Content-Type", "text/plain; charset=utf-8");
  res.setHeader("Content-Length", String(buf.length));
  if (req.method === "HEAD") { res.end(); return; }
  res.end(buf);
}

function serveFile(req, res, pathname, file, headerRules) {
  applyHeaders(res, pathname, headerRules);
  res.statusCode = 200;
  res.setHeader("Content-Type", contentTypeFor(file.filePath));
  res.setHeader("Content-Length", String(file.size));
  if (req.method === "HEAD") { res.end(); return; }
  const stream = fs.createReadStream(file.filePath);
  stream.on("error", () => {
    if (!res.headersSent) {
      res.statusCode = 500;
      res.setHeader("Content-Type", "text/plain; charset=utf-8");
    }
    res.end();
  });
  stream.pipe(res);
}

function createHandler({ root, realRoot, rewrites, headers }) {
  return (req, res) => {
    const method = req.method ?? "GET";
    if (method !== "GET" && method !== "HEAD") {
      res.setHeader("Allow", "GET, HEAD");
      applyHeaders(res, "/", headers);
      sendText(req, res, 405, "Method Not Allowed\n");
      return;
    }
    const rawUrl = req.url ?? "/";
    const queryIndex = rawUrl.indexOf("?");
    let rawPath = queryIndex === -1 ? rawUrl : rawUrl.slice(0, queryIndex);
    if (/^[a-z][a-z0-9+.-]*:\/\//i.test(rawPath)) {
      try { rawPath = new URL(rawPath).pathname; } catch { /* keep rawPath */ }
    }
    const pathname = decodePath(rawPath);
    const segments = pathname === null ? null : safeSegments(pathname);
    if (segments === null) {
      applyHeaders(res, rawPath, headers);
      sendText(req, res, 400, "Bad Request\n");
      return;
    }
    // 1. Existing file in the output dir.
    const direct = resolveFile(realRoot, path.resolve(root, ...segments));
    if (direct) { serveFile(req, res, pathname, direct, headers); return; }
    // 2. First matching rewrite -> destination file in the output dir.
    for (const rule of rewrites) {
      const match = rule.regex.exec(pathname);
      if (!match) continue;
      const destination = rule.destination.replace(/\$(\d+)/g, (_, n) => match[Number(n)] ?? "");
      const destSegments = safeSegments(destination.split("?")[0]);
      if (destSegments !== null) {
        const rewritten = resolveFile(realRoot, path.resolve(root, ...destSegments));
        if (rewritten) { serveFile(req, res, pathname, rewritten, headers); return; }
      }
      break;
    }
    // 3. Not found (no implicit SPA fallback).
    applyHeaders(res, pathname, headers);
    sendText(req, res, 404, "Not Found\n");
  };
}

const opts = parseArgs(process.argv.slice(2));
const root = path.resolve(process.cwd(), opts.dir);
const configPath = path.resolve(process.cwd(), opts.config);
let rootStat;
try {
  rootStat = fs.statSync(root);
} catch {
  fail(`serve directory not found: ${root}`);
}
if (!rootStat.isDirectory()) fail(`--dir is not a directory: ${root}`);
const realRoot = fs.realpathSync(root);
const config = loadConfig(configPath);

const server = http.createServer(createHandler({ root, realRoot, rewrites: config.rewrites, headers: config.headers }));
server.on("error", (err) => {
  console.error(`serve-local: server error: ${err.message}`);
  process.exit(1);
});
server.listen(opts.port, opts.host, () => {
  const address = server.address();
  const port = address && typeof address === "object" ? address.port : opts.port;
  const hostForUrl = opts.host.includes(":") ? `[${opts.host}]` : opts.host;
  console.log("serve-local: APPROXIMATE Vercel emulation for local verification only (not Vercel)");
  console.log(`serve-local: dir=${root}`);
  console.log(`serve-local: config=${configPath}`);
  console.log(`serve-local: listening on http://${hostForUrl}:${port}`);
});
