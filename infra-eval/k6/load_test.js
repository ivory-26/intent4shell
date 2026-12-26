// infra-eval/k6/load_test.js
//
// Purpose: closed-loop HTTP load generator for the IntentFit / intent4shell
// routing API (docs/EVALUATION.md section 10). Runs a warm-up followed by
// 1x / 10x / 50x constant-VU stages against POST /v1/route or
// POST /v1/route/batch and writes the raw summary JSON consumed by
// merge_k6.py. VUs loop without sleep(), so each stage measures closed-loop
// throughput per VU, not a target arrival rate.
//
// Usage (from the repository root; k6 v2.x):
//   k6 run -e BASE_URL=http://127.0.0.1:8000 infra-eval/k6/load_test.js
//   k6 run -e BASE_URL=http://127.0.0.1:8000 -e QUICK=1 infra-eval/k6/load_test.js
//   k6 run -e BASE_URL=http://127.0.0.1:8000 -e ENDPOINT=batch -e BATCH_SIZE=16 \
//     -e SUMMARY_PATH=artifacts/reports/k6_raw/run/k6_raw_summary.json \
//     infra-eval/k6/load_test.js
//   k6 inspect -e QUICK=1 infra-eval/k6/load_test.js   # show resolved options
//
// Outputs: raw JSON ("intent4shell-k6-raw/1") at SUMMARY_PATH (default
// k6_raw_summary.json) plus a short stdout table; keep raw outputs under
// artifacts/reports/ (gitignored), never in git. Exit 0 = thresholds passed,
// 99 = a threshold failed (the summary is still written).
//
// Environment (all optional): BASE_URL=http://127.0.0.1:8000, ENDPOINT=route|batch,
// BATCH_SIZE=16 (1..500), MODEL=tuned, QUICK=1 (quick profile), SUMMARY_PATH,
// RUN_LABEL, WARMUP_DURATION=10s (quick 5s), WARMUP_VUS=2, STAGE_1X_DURATION=30s
// (quick 10s), STAGE_10X_DURATION=60s (quick 10s), STAGE_50X_DURATION=60s
// (quick 10s), STAGE_1X_VUS=2, STAGE_10X_VUS=20, STAGE_50X_VUS=100,
// STAGE_GAP=3s, REQUEST_TIMEOUT=10s, P95_MS=250. Durations accept "<int>s" or
// "<int>m" only; invalid values throw in the init context before any request.

import http from 'k6/http';
import { check } from 'k6';
import { Counter, Rate } from 'k6/metrics';
import exec from 'k6/execution';

const SCRIPT_VERSION = 'k6-load-1.0.0';
const RAW_FORMAT = 'intent4shell-k6-raw/1';
const STAGE_LABELS = ['1x', '10x', '50x'];
const ALL_LABELS = ['warmup'].concat(STAGE_LABELS);
const KNOWN_STATUS_CODES = ['200', '400', '404', '413', '422', '429', '500', '502', '503', '504'];
const STATUS_KEYS = KNOWN_STATUS_CODES.concat(['0', 'other']);
const SUMMARY_TREND_STATS = ['avg', 'min', 'med', 'max', 'p(50)', 'p(90)', 'p(95)', 'p(99)'];
const SCENARIO_TO_LABEL = { warmup: 'warmup', stage_1x: '1x', stage_10x: '10x', stage_50x: '50x' };

// --- Init context: read and validate the environment, build the plan -------
function fail(message) {
  throw new Error(`load_test.js: ${message}`);
}

function envString(name, fallback) {
  const raw = __ENV[name];
  return raw === undefined || raw === '' ? fallback : String(raw);
}

// Durations accept "<int>s" or "<int>m" only; returns whole seconds.
function parseDurationSeconds(raw, name, minSeconds) {
  const match = /^(\d+)([sm])$/.exec(String(raw).trim());
  if (!match) fail(`${name} must look like "<int>s" or "<int>m" (for example 30s or 1m); got "${raw}"`);
  const seconds = parseInt(match[1], 10) * (match[2] === 'm' ? 60 : 1);
  if (!isFinite(seconds) || seconds < minSeconds) fail(`${name} must be at least ${minSeconds}s; got "${raw}"`);
  return seconds;
}

function parsePositiveInt(raw, name) {
  const text = String(raw).trim();
  if (!/^\d+$/.test(text) || parseInt(text, 10) < 1) fail(`${name} must be an integer >= 1; got "${raw}"`);
  return parseInt(text, 10);
}

function parseBoundedInt(raw, name, min, max) {
  const text = String(raw).trim();
  if (!/^\d+$/.test(text)) fail(`${name} must be an integer; got "${raw}"`);
  const value = parseInt(text, 10);
  if (value < min || value > max) fail(`${name} must be between ${min} and ${max}; got ${value}`);
  return value;
}

function parseQuick(raw) {
  if (raw === undefined || raw === '' || raw === '0') return false;
  if (raw === '1') return true;
  fail(`QUICK must be "1" or "0" (leave unset for a full run); got "${raw}"`);
}

function parseP95Ms(raw) {
  const text = String(raw).trim();
  if (!/^\d+(\.\d+)?$/.test(text) || !(Number(text) > 0)) fail(`P95_MS must be a positive number; got "${raw}"`);
  return Number(text);
}

const BASE_URL = envString('BASE_URL', 'http://127.0.0.1:8000').trim().replace(/\/+$/, '');
if (!/^https?:\/\/\S+$/.test(BASE_URL)) fail(`BASE_URL must be an http:// or https:// URL; got "${__ENV.BASE_URL}"`);
const ENDPOINT = envString('ENDPOINT', 'route').trim();
if (ENDPOINT !== 'route' && ENDPOINT !== 'batch') fail(`ENDPOINT must be "route" or "batch"; got "${ENDPOINT}"`);
const BATCH_SIZE = parseBoundedInt(envString('BATCH_SIZE', '16'), 'BATCH_SIZE', 1, 500);
const MODEL = envString('MODEL', 'tuned').trim();
if (MODEL !== 'tuned' && MODEL !== 'baseline') fail(`MODEL must be tuned or baseline (got "${MODEL}")`);
const QUICK = parseQuick(__ENV.QUICK);
const SUMMARY_PATH = envString('SUMMARY_PATH', 'k6_raw_summary.json');
const RUN_LABEL = __ENV.RUN_LABEL === undefined ? '' : String(__ENV.RUN_LABEL);
const GAP_S = parseDurationSeconds(envString('STAGE_GAP', '3s'), 'STAGE_GAP', 0);
const WARMUP_S = parseDurationSeconds(envString('WARMUP_DURATION', QUICK ? '5s' : '10s'), 'WARMUP_DURATION', 1);
const STAGE_1X_S = parseDurationSeconds(envString('STAGE_1X_DURATION', QUICK ? '10s' : '30s'), 'STAGE_1X_DURATION', 1);
const STAGE_10X_S = parseDurationSeconds(envString('STAGE_10X_DURATION', QUICK ? '10s' : '60s'), 'STAGE_10X_DURATION', 1);
const STAGE_50X_S = parseDurationSeconds(envString('STAGE_50X_DURATION', QUICK ? '10s' : '60s'), 'STAGE_50X_DURATION', 1);
const REQUEST_TIMEOUT = `${parseDurationSeconds(envString('REQUEST_TIMEOUT', '10s'), 'REQUEST_TIMEOUT', 1)}s`;
const P95_MS_TEXT = String(parseP95Ms(envString('P95_MS', '250')));
const WARMUP_VUS = parsePositiveInt(envString('WARMUP_VUS', '2'), 'WARMUP_VUS');
const STAGE_1X_VUS = parsePositiveInt(envString('STAGE_1X_VUS', '2'), 'STAGE_1X_VUS');
const STAGE_10X_VUS = parsePositiveInt(envString('STAGE_10X_VUS', '20'), 'STAGE_10X_VUS');
const STAGE_50X_VUS = parsePositiveInt(envString('STAGE_50X_VUS', '100'), 'STAGE_50X_VUS');

// Sequential plan: each start is the previous start + duration + gap. The
// same gap is used as gracefulStop, so a stage's in-flight requests finish
// (or are cut) before the next stage starts.
const STAGE_1X_START_S = WARMUP_S + GAP_S;
const STAGE_10X_START_S = STAGE_1X_START_S + STAGE_1X_S + GAP_S;
const STAGE_50X_START_S = STAGE_10X_START_S + STAGE_10X_S + GAP_S;
const STAGES = [
  { label: '1x', scenario: 'stage_1x', vus: STAGE_1X_VUS, durationS: STAGE_1X_S, startS: STAGE_1X_START_S },
  { label: '10x', scenario: 'stage_10x', vus: STAGE_10X_VUS, durationS: STAGE_10X_S, startS: STAGE_10X_START_S },
  { label: '50x', scenario: 'stage_50x', vus: STAGE_50X_VUS, durationS: STAGE_50X_S, startS: STAGE_50X_START_S },
];

// --- Custom per-stage metrics ---------------------------------------------
// The stage label is part of each metric name, so stages stay separate in
// handleSummary() without tag filters.
const routeErrorRates = {};
const statusCounters = {};
ALL_LABELS.forEach(function (label) {
  routeErrorRates[label] = new Rate(`route_error_${label}`);
  statusCounters[label] = {};
  STATUS_KEYS.forEach(function (key) {
    statusCounters[label][key] = new Counter(`status_${label}_${key}`);
  });
});

// --- Scenarios, thresholds and k6 options ----------------------------------
function makeScenario(label, vus, durationS, startS) {
  return {
    executor: 'constant-vus',
    exec: 'loadIteration',
    vus,
    duration: `${durationS}s`,
    startTime: `${startS}s`,
    gracefulStop: `${GAP_S}s`,
    tags: { stage: label },
  };
}

const SCENARIOS = { warmup: makeScenario('warmup', WARMUP_VUS, WARMUP_S, 0) };
STAGES.forEach(function (stage) {
  SCENARIOS[stage.scenario] = makeScenario(stage.label, stage.vus, stage.durationS, stage.startS);
});

// Global error budgets plus the per-stage p95 SLO. The always-true thresholds
// make k6 expose the tagged sub-metrics in handleSummary(); warm-up is
// informational only and excluded from stage statistics.
const THRESHOLDS = { http_req_failed: ['rate<0.01'], checks: ['rate>0.99'] };
STAGES.forEach(function (stage) {
  THRESHOLDS[`http_req_duration{stage:${stage.label}}`] = [`p(95)<${P95_MS_TEXT}`];
  THRESHOLDS[`http_reqs{stage:${stage.label}}`] = ['count>=0'];
  THRESHOLDS[`http_req_failed{stage:${stage.label}}`] = ['rate>=0'];
});
THRESHOLDS['http_req_duration{stage:warmup}'] = ['p(95)>=0'];
THRESHOLDS['http_reqs{stage:warmup}'] = ['count>=0'];
THRESHOLDS['http_req_failed{stage:warmup}'] = ['rate>=0'];

export const options = {
  discardResponseBodies: false,
  noConnectionReuse: false,
  summaryTrendStats: SUMMARY_TREND_STATS,
  scenarios: SCENARIOS,
  thresholds: THRESHOLDS,
};

// --- Payloads ---------------------------------------------------------------
// Handwritten synthetic load-test inputs authored for this script. They are
// NOT BANKING77 data, NOT customer text, and are never used for training,
// calibration or evaluation; they only give the API realistic short
// banking-support utterances to score during load tests.
const SYNTHETIC_PAYLOADS = [
  'I want to check why my card payment was declined',
  'My transfer to a friend has not arrived yet',
  'Please help me reset the PIN on my debit card',
  'Why was I charged a fee for withdrawing cash abroad',
  'I need to update the address on my account',
  'Can you tell me my current account balance',
  'My new bank card has still not arrived in the post',
  'How do I set up a direct debit for my rent',
  'I forgot my online banking password and cannot log in',
  'Someone used my card without my permission',
  'Why is my account showing a pending transaction',
  'I would like to open a savings account today',
  'Please cancel the standing order I set up last week',
  'My card was swallowed by the cash machine',
  'How long does an international transfer usually take',
  'I need a statement for my mortgage application',
  'The mobile app crashes every time I try to pay',
  'Can I increase the daily spending limit on my card',
  'I was charged twice for the same purchase',
  'What exchange rate did you use for my payment',
  'How do I close my account and move my balance',
  'My salary has not been credited to my account',
  'Can you freeze my card while I look for it',
  'Why can I not top up my prepaid card',
];

// Deterministic rotation by VU and iteration so every request is reproducible.
function pickPayload(offset) {
  return SYNTHETIC_PAYLOADS[(__VU * 7 + __ITER + offset) % SYNTHETIC_PAYLOADS.length];
}

// --- Request execution (one exec function for every scenario) --------------
function classifyStatus(status) {
  if (typeof status !== 'number' || status === 0) return '0';
  const code = String(status);
  return KNOWN_STATUS_CODES.indexOf(code) === -1 ? 'other' : code;
}

function parseJsonBody(res) {
  if (!res || typeof res.body !== 'string' || res.body.length === 0) return null;
  try { return JSON.parse(res.body); } catch (err) { return null; }
}

function isPlainObject(value) {
  return value !== null && typeof value === 'object' && !Array.isArray(value);
}

function responseBodyOk(parsed) {
  if (ENDPOINT === 'route') {
    return isPlainObject(parsed) && typeof parsed.predicted_intent === 'string' && parsed.predicted_intent.length > 0;
  }
  if (!isPlainObject(parsed)) return false;
  const list = Array.isArray(parsed.results) ? parsed.results : Array.isArray(parsed.items) ? parsed.items : null;
  return list !== null && list.length === BATCH_SIZE;
}

function buildRequest(label) {
  const params = {
    headers: { 'Content-Type': 'application/json' },
    timeout: REQUEST_TIMEOUT,
    tags: { stage: label, endpoint: ENDPOINT },
  };
  if (ENDPOINT === 'route') {
    return { url: `${BASE_URL}/v1/route`, body: JSON.stringify({ text: pickPayload(0), model: MODEL }), params };
  }
  const items = [];
  for (let i = 0; i < BATCH_SIZE; i += 1) items.push({ id: `synthetic-${i}`, text: pickPayload(i) });
  return { url: `${BASE_URL}/v1/route/batch`, body: JSON.stringify({ items, model: MODEL }), params };
}

export function loadIteration() {
  const label = SCENARIO_TO_LABEL[exec.scenario.name];
  if (!label) fail(`unknown scenario "${exec.scenario.name}"`);
  const req = buildRequest(label);
  const res = http.post(req.url, req.body, req.params);
  const status = res && typeof res.status === 'number' ? res.status : 0;
  const bodyOk = responseBodyOk(parseJsonBody(res));

  // A non-200 status or an invalid body both count as an error.
  check(res, {
    'status is 200': (r) => r.status === 200,
    'response body is valid': () => bodyOk,
  });
  statusCounters[label][classifyStatus(status)].add(1);
  // Closed-loop: no sleep() between iterations, so RPS is throughput per VU.
  routeErrorRates[label].add(status !== 200 || !bodyOk);
}

// --- handleSummary: raw JSON at SUMMARY_PATH and a short stdout table -------
function metricValues(data, name) {
  const metric = data && data.metrics ? data.metrics[name] : null;
  return metric && metric.values ? metric.values : null;
}

function numericValue(values, key) {
  if (!values || typeof values !== 'object') return null;
  const value = values[key];
  return typeof value === 'number' && isFinite(value) ? value : null;
}

function buildStatusCounts(data, label) {
  const counts = {};
  STATUS_KEYS.forEach(function (key) {
    const count = numericValue(metricValues(data, `status_${label}_${key}`), 'count');
    // Zero entries are omitted except "200", which is always present.
    if (key === '200' || (count !== null && count > 0)) counts[key] = count === null ? 0 : count;
  });
  return counts;
}

function buildStageSummary(data, label) {
  const duration = metricValues(data, `http_req_duration{stage:${label}}`);
  const p50 = numericValue(duration, 'p(50)');
  const requests = numericValue(metricValues(data, `http_reqs{stage:${label}}`), 'count');
  return {
    http_req_duration_ms: {
      avg: numericValue(duration, 'avg'),
      min: numericValue(duration, 'min'),
      med: numericValue(duration, 'med'),
      max: numericValue(duration, 'max'),
      p50: p50 === null ? numericValue(duration, 'med') : p50,
      p90: numericValue(duration, 'p(90)'),
      p95: numericValue(duration, 'p(95)'),
      p99: numericValue(duration, 'p(99)'),
    },
    requests: requests === null ? 0 : requests,
    http_req_failed_rate: numericValue(metricValues(data, `http_req_failed{stage:${label}}`), 'rate'),
    error_rate: numericValue(metricValues(data, `route_error_${label}`), 'rate'),
    status_counts: buildStatusCounts(data, label),
  };
}

function collectThresholdsFailed(data) {
  const metrics = data && data.metrics ? data.metrics : {};
  return Object.keys(metrics).sort().filter(function (name) {
    const thresholds = metrics[name] && metrics[name].thresholds;
    if (!thresholds || typeof thresholds !== 'object') return false;
    return Object.keys(thresholds).some(function (expr) {
      return thresholds[expr] && thresholds[expr].ok === false;
    });
  });
}

function buildRawSummary(data) {
  const metrics = data && data.metrics ? data.metrics : {};
  const stages = {};
  STAGE_LABELS.forEach(function (label) { stages[label] = buildStageSummary(data, label); });
  return {
    format: RAW_FORMAT,
    script_version: SCRIPT_VERSION,
    run_label: RUN_LABEL,
    endpoint: ENDPOINT,
    batch_size: ENDPOINT === 'batch' ? BATCH_SIZE : null,
    model: MODEL,
    base_url: BASE_URL,
    quick: QUICK,
    plan: {
      gap_s: GAP_S,
      warmup: { vus: WARMUP_VUS, duration_s: WARMUP_S, start_offset_s: 0 },
      stages: STAGES.map(function (stage) {
        return { label: stage.label, vus: stage.vus, duration_s: stage.durationS, start_offset_s: stage.startS };
      }),
    },
    stages,
    warmup: buildStageSummary(data, 'warmup'),
    thresholds_failed: collectThresholdsFailed(data),
    test_run_duration_ms: numericValue(data && data.state, 'testRunDurationMs'),
    k6_metrics: metrics,
  };
}

function formatCell(value, digits) {
  return typeof value === 'number' && isFinite(value) ? value.toFixed(digits) : 'n/a';
}

function buildStdoutText(raw) {
  const header = ['stage', 'vus', 'reqs', 'p50_ms', 'p95_ms', 'p99_ms', 'err%'];
  const rows = [];
  function addRow(label, vus, summary) {
    const dur = summary.http_req_duration_ms;
    const errPct = summary.error_rate === null ? null : summary.error_rate * 100;
    rows.push([label, String(vus), String(summary.requests), formatCell(dur.p50, 2),
      formatCell(dur.p95, 2), formatCell(dur.p99, 2), formatCell(errPct, 2)]);
  }
  addRow('warmup', raw.plan.warmup.vus, raw.warmup);
  raw.plan.stages.forEach(function (stage) { addRow(stage.label, stage.vus, raw.stages[stage.label]); });
  const widths = header.map(function (title, i) {
    return rows.reduce(function (widest, row) { return Math.max(widest, row[i].length); }, title.length);
  });
  function formatRow(cells) {
    return cells.map(function (cell, i) { return i === 0 ? cell.padEnd(widths[i]) : cell.padStart(widths[i]); }).join('  ');
  }
  const lines = [
    `intent4shell k6 load test (${raw.script_version})`,
    `endpoint=${raw.endpoint} model=${raw.model} quick=${raw.quick} base_url=${raw.base_url}`,
  ];
  if (raw.run_label !== '') lines.push(`run_label=${raw.run_label}`);
  lines.push(formatRow(header));
  rows.forEach(function (row) { lines.push(formatRow(row)); });
  lines.push(raw.thresholds_failed.length === 0
    ? 'thresholds: all passed'
    : `thresholds failed: ${raw.thresholds_failed.join(', ')}`);
  return `${lines.join('\n')}\n`;
}

export function handleSummary(data) {
  const raw = buildRawSummary(data);
  return {
    [SUMMARY_PATH]: `${JSON.stringify(raw, null, 2)}\n`,
    stdout: buildStdoutText(raw),
  };
}
