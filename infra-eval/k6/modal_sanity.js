// infra-eval/k6/modal_sanity.js
//
// Purpose: minimal Modal sanity load check for the IntentFit / intent4shell
// routing API (docs/EVALUATION.md section 10). Runs ONE warm phase at a fixed
// constant-arrival-rate against POST /v1/route and writes a raw summary JSON
// consumed by run_modal_sanity.sh. It never runs the 1x/10x/50x VU stages,
// never calls feedback endpoints, and never exceeds 100 req/s so the run stays
// safely below Modal's default ~200 req/s per-function cap.
//
// Usage (from the repository root; k6 v2.x):
//   k6 inspect -e BASE_URL=https://<modal-url> infra-eval/k6/modal_sanity.js
//   k6 run -e BASE_URL=https://<modal-url> infra-eval/k6/modal_sanity.js
//   infra-eval/k6/run_modal_sanity.sh --base-url https://<modal-url> ...
// The base URL is passed at runtime only; never commit a deployment URL.
//
// Environment:
//   BASE_URL          Required. Target base URL; trailing slashes stripped.
//                     Must start with https:// (http:// only with ALLOW_HTTP=1).
//   ALLOW_HTTP        "1" permits an http:// BASE_URL (local mock smoke only).
//   RATE              Target arrival rate in req/s (integer, default 20,
//                     allowed 1..100). Values outside 1..100 throw in the init
//                     context before any request: the project ceiling is
//                     100 req/s, below Modal's default ~200 req/s cap.
//   DURATION          Warm phase duration, "<int>s" or "<int>m" (default 60s,
//                     max 5m = 300s).
//   MAX_VUS           Max VUs for the arrival-rate executor (default 50, hard
//                     cap 50). PRE_VUS defaults to min(10, MAX_VUS).
//   PRE_VUS           Pre-allocated VUs (default min(10, MAX_VUS)).
//   MODEL             Routed model, "tuned" (default) or "baseline".
//   REQUEST_TIMEOUT   Per-request timeout, "<int>s" or "<int>m" (default 30s).
//   SUMMARY_PATH      Raw JSON output path (default modal_sanity_raw.json).
//   RECORD_HOST       "1" records the base URL in the raw summary; default is
//                     "redacted" so raw dumps never leak the deployment URL.
//
// Outputs: raw JSON ("intent4shell-modal-sanity-raw/1") at SUMMARY_PATH and a
// short stdout table. Keep raw outputs under artifacts/reports/ (gitignored),
// never in git. k6 exit 0 = thresholds passed, 99 = a threshold failed (the
// summary is still written; run_modal_sanity.sh records status
// "thresholds_failed").
//
// Thresholds: http_req_failed rate<0.01 (primary gate); dropped_iterations
// count<1 and http_req_duration p(95)<1000 are informational checks recorded
// in thresholds_failed (a breach gives exit 99, which the runner accepts).

import http from 'k6/http';
import { check } from 'k6';
import { Counter, Rate } from 'k6/metrics';
import exec from 'k6/execution';

const SCRIPT_VERSION = 'modal-sanity-1.0.0';
const RAW_FORMAT = 'intent4shell-modal-sanity-raw/1';
const MIN_RATE = 1;
const MAX_RATE = 100;
const MODAL_DEFAULT_CAP_RATE = 200;
const HARD_MAX_VUS = 50;
const MAX_DURATION_S = 300;
const TREND_STATS = ['avg', 'min', 'med', 'max', 'p(50)', 'p(90)', 'p(95)', 'p(99)'];
const STATUS_KEYS = ['200', '400', '404', '413', '422', '429', '500', '502', '503', '504', '0', 'other'];

// Handwritten synthetic banking-support phrases for load generation only.
// They are NOT taken from BANKING77, are NOT customer text, and are never
// used for training, calibration or evaluation.
const PHRASES = [
  'My card was declined at the corner shop this morning.',
  'I can see a charge on my statement that I do not recognize.',
  'How do I temporarily lock my card while I look for it?',
  'My wallet top-up has not shown up in my balance yet.',
  'Can I choose a new PIN for my replacement card?',
  'The cash machine kept my card after I entered my PIN.',
  'I think I was billed twice for the same coffee order.',
  'Please update the mailing address on my account.',
  'My transfer to a friend is still marked as pending.',
  'I need a new card sent before I travel next week.',
  'Why was there an extra fee on my last cash withdrawal?',
  'My refund was approved last week but the money never arrived.',
];

// --- Init context: read and validate the environment ------------------------
function fail(message) {
  throw new Error(`modal_sanity.js: ${message}`);
}

function envString(name, fallback) {
  const raw = __ENV[name];
  return raw === undefined || raw === '' ? fallback : String(raw);
}

function parseRate(raw) {
  const text = String(raw).trim();
  if (!/^\d+$/.test(text)) {
    fail(
      `RATE must be an integer from ${MIN_RATE} to ${MAX_RATE}; got "${raw}" ` +
        `(project Modal-sanity ceiling ${MAX_RATE} req/s, below Modal's default ` +
        `~${MODAL_DEFAULT_CAP_RATE} req/s per-function cap)`,
    );
  }
  const value = parseInt(text, 10);
  if (value < MIN_RATE) {
    fail(
      `RATE must be at least ${MIN_RATE} req/s; got ${value} ` +
        `(project Modal-sanity ceiling ${MAX_RATE} req/s, below Modal's default ` +
        `~${MODAL_DEFAULT_CAP_RATE} req/s per-function cap)`,
    );
  }
  if (value > MAX_RATE) {
    fail(
      `RATE=${value} exceeds the project Modal-sanity ceiling of ${MAX_RATE} req/s, ` +
        `kept below Modal's default ~${MODAL_DEFAULT_CAP_RATE} req/s per-function cap; ` +
        'never run 50x against Modal',
    );
  }
  return value;
}

// Durations accept "<int>s" or "<int>m" only; returns whole seconds.
function parseDurationSeconds(raw, name, minSeconds, maxSeconds) {
  const text = String(raw).trim();
  const match = /^(\d+)([sm])$/.exec(text);
  if (!match) fail(`${name} must look like "<int>s" or "<int>m"; got "${raw}"`);
  const seconds = parseInt(match[1], 10) * (match[2] === 'm' ? 60 : 1);
  if (!isFinite(seconds) || seconds < minSeconds) {
    fail(`${name} must be at least ${minSeconds}s; got "${raw}"`);
  }
  if (maxSeconds !== undefined && seconds > maxSeconds) {
    fail(`${name} must be at most ${maxSeconds}s (5m); got "${raw}"`);
  }
  return seconds;
}

function parseBoundedInt(raw, name, min, max) {
  const text = String(raw).trim();
  if (!/^\d+$/.test(text)) fail(`${name} must be an integer between ${min} and ${max}; got "${raw}"`);
  const value = parseInt(text, 10);
  if (value < min || value > max) {
    fail(`${name} must be between ${min} and ${max}; got ${raw}`);
  }
  return value;
}

const ALLOW_HTTP = envString('ALLOW_HTTP', '0').trim() === '1';
const RECORD_HOST = envString('RECORD_HOST', '0').trim() === '1';

const BASE_URL_RAW = __ENV.BASE_URL;
if (BASE_URL_RAW === undefined || String(BASE_URL_RAW).trim() === '') {
  fail('BASE_URL is required (pass the Modal deployment URL at runtime; never commit it)');
}
const BASE_URL = String(BASE_URL_RAW).trim().replace(/\/+$/, '');
if (/\s/.test(BASE_URL)) fail('BASE_URL must not contain whitespace');
if (!/^https:\/\/\S+$/.test(BASE_URL)) {
  if (ALLOW_HTTP && /^http:\/\/\S+$/.test(BASE_URL)) {
    // Allowed for a local mock only (run_modal_sanity.sh --allow-http).
  } else {
    fail('BASE_URL must start with https:// (http:// is only allowed when ALLOW_HTTP=1)');
  }
}
const BASE_URL_HOST = BASE_URL.slice(BASE_URL.indexOf('://') + 3).split('/')[0];
if (BASE_URL_HOST.length === 0) fail('BASE_URL must include a host');

const RATE = parseRate(envString('RATE', '20'));
const DURATION_S = parseDurationSeconds(envString('DURATION', '60s'), 'DURATION', 1, MAX_DURATION_S);
const MAX_VUS = parseBoundedInt(envString('MAX_VUS', String(HARD_MAX_VUS)), 'MAX_VUS', 1, HARD_MAX_VUS);
const PRE_VUS = parseBoundedInt(
  envString('PRE_VUS', String(Math.min(10, MAX_VUS))),
  'PRE_VUS',
  1,
  MAX_VUS,
);
const MODEL = envString('MODEL', 'tuned').trim();
if (MODEL !== 'tuned' && MODEL !== 'baseline') {
  fail(`MODEL must be "tuned" or "baseline"; got "${MODEL}"`);
}
const REQUEST_TIMEOUT_S = parseDurationSeconds(envString('REQUEST_TIMEOUT', '30s'), 'REQUEST_TIMEOUT', 1);
const REQUEST_TIMEOUT = `${REQUEST_TIMEOUT_S}s`;
const SUMMARY_PATH = envString('SUMMARY_PATH', 'modal_sanity_raw.json');
const ROUTE_URL = `${BASE_URL}/v1/route`;

// --- Custom metrics ---------------------------------------------------------
const routeError = new Rate('route_error');
const statusCounters = {};
STATUS_KEYS.forEach(function (key) {
  statusCounters[key] = new Counter(`status_${key}`);
});

// --- Scenario, thresholds and k6 options ------------------------------------
export const options = {
  summaryTrendStats: TREND_STATS,
  scenarios: {
    warm: {
      executor: 'constant-arrival-rate',
      rate: RATE,
      timeUnit: '1s',
      duration: `${DURATION_S}s`,
      preAllocatedVUs: PRE_VUS,
      maxVUs: MAX_VUS,
      tags: { phase: 'warm' },
    },
  },
  thresholds: {
    http_req_failed: ['rate<0.01'],
    dropped_iterations: ['count<1'],
    http_req_duration: ['p(95)<1000'],
  },
};

function isValidRouteBody(res) {
  if (res.status !== 200) return false;
  let body;
  try {
    body = res.json();
  } catch (err) {
    return false;
  }
  return (
    body !== null &&
    typeof body === 'object' &&
    typeof body.predicted_intent === 'string' &&
    body.predicted_intent.length > 0
  );
}

export default function () {
  const index = (exec.vu.idInTest + exec.scenario.iterationInTest) % PHRASES.length;
  const payload = JSON.stringify({ text: PHRASES[index], model: MODEL });
  const res = http.post(ROUTE_URL, payload, {
    headers: { 'Content-Type': 'application/json' },
    tags: { phase: 'warm' },
    timeout: REQUEST_TIMEOUT,
  });
  const bodyOk = isValidRouteBody(res);
  check(res, {
    'status is 200': (r) => r.status === 200,
    'predicted_intent is a string': () => bodyOk,
  });
  routeError.add(!(res.status === 200 && bodyOk));
  const key = String(res.status);
  if (Object.prototype.hasOwnProperty.call(statusCounters, key)) {
    statusCounters[key].add(1);
  } else {
    statusCounters.other.add(1);
  }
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

function buildDurationStats(data) {
  const values = metricValues(data, 'http_req_duration');
  return {
    avg: numericValue(values, 'avg'),
    min: numericValue(values, 'min'),
    med: numericValue(values, 'med'),
    max: numericValue(values, 'max'),
    p50: numericValue(values, 'p(50)'),
    p90: numericValue(values, 'p(90)'),
    p95: numericValue(values, 'p(95)'),
    p99: numericValue(values, 'p(99)'),
  };
}

function buildStatusCounts(data) {
  const counts = {};
  STATUS_KEYS.forEach(function (key) {
    const count = numericValue(metricValues(data, `status_${key}`), 'count');
    // Zero entries are omitted except "200", which is always present.
    if (key === '200' || (count !== null && count > 0)) counts[key] = count === null ? 0 : count;
  });
  return counts;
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
  const rawRequests = numericValue(metricValues(data, 'http_reqs'), 'count');
  const requests = rawRequests === null ? 0 : rawRequests;
  return {
    format: RAW_FORMAT,
    script_version: SCRIPT_VERSION,
    base_url: RECORD_HOST ? BASE_URL : 'redacted',
    rate: RATE,
    duration_s: DURATION_S,
    max_vus: MAX_VUS,
    warm: {
      http_req_duration_ms: buildDurationStats(data),
      requests,
      achieved_rps: requests / DURATION_S,
      http_req_failed_rate: numericValue(metricValues(data, 'http_req_failed'), 'rate'),
      error_rate: numericValue(metricValues(data, 'route_error'), 'rate'),
      dropped_iterations: numericValue(metricValues(data, 'dropped_iterations'), 'count'),
      status_counts: buildStatusCounts(data),
    },
    thresholds_failed: collectThresholdsFailed(data),
    test_run_duration_ms: numericValue(data && data.state, 'testRunDurationMs'),
    k6_metrics: metrics,
  };
}

function formatCell(value, digits) {
  return typeof value === 'number' && isFinite(value) ? value.toFixed(digits) : 'n/a';
}

function buildStdoutText(raw) {
  const warm = raw.warm;
  const dur = warm.http_req_duration_ms;
  const statuses = Object.keys(warm.status_counts).map(function (key) {
    return `${key}=${warm.status_counts[key]}`;
  }).join(' ');
  const rows = [
    ['target', raw.base_url],
    ['plan', `rate=${raw.rate} req/s duration_s=${raw.duration_s} max_vus=${raw.max_vus}`],
    ['requests', String(warm.requests)],
    ['achieved_rps', formatCell(warm.achieved_rps, 3)],
    ['http_req_failed_rate', formatCell(warm.http_req_failed_rate, 4)],
    ['error_rate', formatCell(warm.error_rate, 4)],
    ['dropped_iterations', warm.dropped_iterations === null ? 'n/a' : String(warm.dropped_iterations)],
    ['avg_ms', formatCell(dur.avg, 2)],
    ['p50_ms', formatCell(dur.p50, 2)],
    ['p90_ms', formatCell(dur.p90, 2)],
    ['p95_ms', formatCell(dur.p95, 2)],
    ['p99_ms', formatCell(dur.p99, 2)],
    ['max_ms', formatCell(dur.max, 2)],
    ['status_counts', statuses],
    ['test_run_duration_ms', formatCell(raw.test_run_duration_ms, 1)],
    ['thresholds_failed', raw.thresholds_failed.length === 0 ? '(none)' : raw.thresholds_failed.join(', ')],
  ];
  const width = rows.reduce(function (widest, row) {
    return Math.max(widest, row[0].length);
  }, 0);
  const lines = [`intent4shell modal sanity warm phase (${raw.script_version}; synthetic phrases, POST /v1/route)`];
  rows.forEach(function (row) {
    lines.push(`  ${row[0].padEnd(width)}  ${row[1]}`);
  });
  return `${lines.join('\n')}\n`;
}

export function handleSummary(data) {
  const raw = buildRawSummary(data);
  return {
    [SUMMARY_PATH]: `${JSON.stringify(raw, null, 2)}\n`,
    stdout: buildStdoutText(raw),
  };
}
