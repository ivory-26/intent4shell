#!/usr/bin/env bash
# infra-eval/preflight.sh - pre-delivery checks for IntentFit / intent4shell (Issue #20).
# Prints "PASS|FAIL|SKIP <name> - <detail>" per check, then a final summary line.
# Exit codes: 0 no FAIL, 1 at least one FAIL, 2 usage error. Executable bit is set in git.
# HTTP checks shell out to curl (env CURL/CURL_TIMEOUT); JSON uses the Python stdlib.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if REPO_ROOT_W="$(cd -- "$SCRIPT_DIR/.." && pwd -W 2>/dev/null)"; then
  REPO_ROOT="$REPO_ROOT_W"
else
  REPO_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd)"
fi

usage() {
  echo "usage: infra-eval/preflight.sh [--target local|modal] [--base-url URL] [--origin ORIGIN]"
  echo "                                 [--skip-artifacts] [--allow-stub] [--allow-missing-k6]"
  echo "                                 [--allow-missing-addendum]"
  echo "                                 [--out FILE] [-h]"
  echo "  --target local|modal  local default; modal requires --base-url/MODAL_URL and"
  echo "                        --origin/VERCEL_ORIGIN (usage error exit 2 when missing)"
  echo "  --skip-artifacts      skip the local artifact manifest check"
  echo "  --allow-stub          accept a stub-runtime backend (local development only)"
  echo "  --allow-missing-k6    modal: downgrade a missing k6_summary report from FAIL to SKIP"
  echo "                        (use before k6 benchmarks are published); local always SKIPs"
  echo "                        an absent k6_summary"
  echo "  --allow-missing-addendum  also SKIP (not FAIL) a missing eval_summary: use between"
  echo "                        the v1.0-freeze deploy and the reports addendum upload (#25)"
  echo "  --out FILE            also write the full report to FILE"
  echo "  env overrides: PYTHON, CURL (curl), CURL_TIMEOUT (20), PREFLIGHT_WARMUP_RETRIES (6)"
}
die_usage() { echo "preflight: $1" >&2; usage >&2; exit 2; }

TARGET="local" BASE_URL="" ORIGIN="" SKIP_ARTIFACTS=0 ALLOW_STUB=0 ALLOW_MISSING_K6=0 OUT_FILE=""
# ALLOW_MISSING_K6: 0 = none, 1 = k6_summary may be absent, 2 = k6_summary and eval_summary.
while [ $# -gt 0 ]; do
  case "$1" in
    --target) [ $# -ge 2 ] || die_usage "--target requires a value"; TARGET="$2"; shift 2 ;;
    --target=*) TARGET="${1#*=}"; shift ;;
    --base-url) [ $# -ge 2 ] || die_usage "--base-url requires a value"; BASE_URL="$2"; shift 2 ;;
    --base-url=*) BASE_URL="${1#*=}"; shift ;;
    --origin) [ $# -ge 2 ] || die_usage "--origin requires a value"; ORIGIN="$2"; shift 2 ;;
    --origin=*) ORIGIN="${1#*=}"; shift ;;
    --skip-artifacts) SKIP_ARTIFACTS=1; shift ;;
    --allow-stub) ALLOW_STUB=1; shift ;;
    --allow-missing-k6) [ "$ALLOW_MISSING_K6" = 2 ] || ALLOW_MISSING_K6=1; shift ;;
    --allow-missing-addendum) ALLOW_MISSING_K6=2; shift ;;
    --out) [ $# -ge 2 ] || die_usage "--out requires a value"; OUT_FILE="$2"; shift 2 ;;
    --out=*) OUT_FILE="${1#*=}"; shift ;;
    -h|--help) usage; exit 0 ;;
    *) die_usage "unknown argument: $1" ;;
  esac
done

case "$TARGET" in local|modal) ;; *) die_usage "invalid --target: $TARGET (expected local or modal)" ;; esac
if [ "$TARGET" = "modal" ]; then
  BASE_URL="${BASE_URL:-${MODAL_URL:-}}"
  [ -n "$BASE_URL" ] || die_usage "--target modal requires --base-url or MODAL_URL"
  ORIGIN="${ORIGIN:-${VERCEL_ORIGIN:-}}"
  [ -n "$ORIGIN" ] || die_usage "--target modal requires --origin or VERCEL_ORIGIN (exact frontend origin for the CORS check)"
else
  BASE_URL="${BASE_URL:-http://127.0.0.1:8000}"
  ORIGIN="${ORIGIN:-http://localhost:3000}"
fi
while [ "${BASE_URL%/}" != "$BASE_URL" ]; do BASE_URL="${BASE_URL%/}"; done

CURL_BIN="${CURL:-curl}" CURL_TIMEOUT="${CURL_TIMEOUT:-20}" WARMUP_RETRIES="${PREFLIGHT_WARMUP_RETRIES:-6}"
case "$CURL_TIMEOUT" in ''|*[!0-9]*) die_usage "CURL_TIMEOUT must be a positive integer" ;; esac
if [ "$CURL_TIMEOUT" -le 0 ]; then die_usage "CURL_TIMEOUT must be a positive integer"; fi
case "$WARMUP_RETRIES" in
  ''|*[!0-9]*) die_usage "PREFLIGHT_WARMUP_RETRIES must be a non-negative integer" ;;
esac
if [ -z "${PYTHON:-}" ]; then
  if command -v python3 >/dev/null 2>&1; then PYTHON=python3
  elif command -v python >/dev/null 2>&1; then PYTHON=python
  else echo "preflight: python interpreter not found (set PYTHON=...)" >&2; exit 2; fi
fi
if ! "$PYTHON" -c 'import sys' >/dev/null 2>&1; then
  echo "preflight: python interpreter is not runnable: $PYTHON" >&2
  exit 2
fi

exec "$PYTHON" - "$REPO_ROOT" "$TARGET" "$BASE_URL" "$ORIGIN" "$SKIP_ARTIFACTS" \
  "$ALLOW_STUB" "$ALLOW_MISSING_K6" "$OUT_FILE" "$CURL_BIN" "$CURL_TIMEOUT" "$WARMUP_RETRIES" <<'PY'
"""Preflight checks for IntentFit / intent4shell (Issue #20), driven by preflight.sh."""
from __future__ import annotations
import ast, json, re, subprocess, sys, time
from pathlib import Path
from typing import Any

RID_RE = re.compile(r"^req_[0-9a-f]{16}$")
ACTIONS = {"AUTO_ROUTE", "AGENT_ASSIST", "HUMAN_ESCALATE"}
SCORED = ("accuracy_top1", "accuracy_top3", "macro_f1", "weighted_f1", "ece15")
OUT_HANDLE: Any = None
PASSED = FAILED = SKIPPED = 0

def emit(line: str) -> None:
    print(line, flush=True)
    if OUT_HANDLE is not None:
        OUT_HANDLE.write(line + "\n")
        OUT_HANDLE.flush()

def record(name: str, verdict: str, detail: str) -> None:
    global PASSED, FAILED, SKIPPED
    detail = (" ".join(str(detail).split()) or "(no detail)")[:400]
    if verdict == "PASS":
        PASSED += 1
    elif verdict == "SKIP":
        SKIPPED += 1
    else:
        verdict, FAILED = "FAIL", FAILED + 1
    emit(f"{verdict} {name} - {detail}")

def fail(name: str, reason: str, http: HttpClient | None = None) -> None:
    record(name, "FAIL", f"{reason} (request_id={http.rid})" if http is not None else reason)

def need(problems: list[str], condition: object, message: str) -> None:
    if not condition:
        problems.append(message)

def unit(value: Any) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool) and 0.0 <= float(value) <= 1.0:
        return float(value)
    return None

def parse_headers(raw: str) -> tuple[str, dict[str, str]]:
    status, headers = "", {}
    for line in raw.splitlines():
        if line.startswith("HTTP/"):
            parts = line.split()
            status, headers = (parts[1] if len(parts) > 1 else ""), {}
        elif ":" in line:
            name, value = line.split(":", 1)
            headers[name.strip().lower()] = value.strip()
    return status, headers

def is_2xx(status: str) -> bool:
    return len(status) == 3 and status.isdigit() and 200 <= int(status) < 300

class HttpClient:
    """Thin curl wrapper keeping the per-request id, status, response headers, and body."""
    def __init__(self, base_url: str, curl_bin: str, timeout: str) -> None:
        self.base_url, self.curl_bin, self.timeout = base_url, curl_bin, timeout
        self.seq, self.epoch = 0, int(time.time())
        self.status, self.rc, self.rid, self.head, self.body = "000", 0, "", "", ""

    def _next_rid(self) -> str:
        self.seq += 1
        # Backend REQUEST_ID_PATTERN is ^req_[0-9a-f]{16}$ (backend/app/telemetry.py): encode
        # the preflight-<epoch>-<n> marker as req_<epoch hex><seq hex> so it is accepted.
        return f"req_{self.epoch:08x}{self.seq:08x}"

    def _retry_after(self) -> int:
        for line in self.head.splitlines():
            key, _, value = line.partition(":")
            if key.strip().lower() == "retry-after" and value.strip().isdigit():
                return max(1, min(int(value.strip()), 30))
        return 1

    def request(self, method: str, path: str, *, json_body: str | None = None,
                csv_body: str | None = None, origin: str | None = None,
                preflight: bool = False, rate_limited: bool = False) -> None:
        if rate_limited:
            time.sleep(0.15)
        attempt = 1
        while True:
            rid = self._next_rid()
            args = [self.curl_bin, "-sS", "--max-time", self.timeout, "-D", "-", "-w", "\n%{http_code}",
                    "-X", method, "-H", "Expect:", "-H", f"X-Request-ID: {rid}"]
            if preflight:
                args += ["-H", f"Origin: {origin}", "-H", "Access-Control-Request-Method: POST",
                         "-H", "Access-Control-Request-Headers: content-type"]
            payload: str | None = None
            if json_body is not None:
                args += ["-H", "Content-Type: application/json", "--data-binary", "@-"]
                payload = json_body
            elif csv_body is not None:
                args += ["-F", "file=@-;filename=batch.csv;type=text/csv"]
                payload = csv_body
            args.append(self.base_url + path)
            try:
                proc = subprocess.run(args, input=payload.encode() if payload else None,
                                      capture_output=True, timeout=float(self.timeout) + 15.0)
                raw, rc = proc.stdout.decode("utf-8", errors="replace"), proc.returncode
            except (OSError, subprocess.TimeoutExpired):
                raw, rc = "", 1
            head, sep, rest = raw.partition("\r\n\r\n")
            if not sep:
                head, sep, rest = raw.partition("\n\n")
            body, _, code = rest.rpartition("\n")
            status = code.strip()
            self.status = status if len(status) == 3 and status.isdigit() else "000"
            self.rc, self.rid, self.head, self.body = rc, rid, head, body
            if self.status == "429" and attempt == 1:
                time.sleep(self._retry_after())
                attempt = 2
                continue
            return

    def body_json(self) -> tuple[Any, str | None]:
        try:
            return json.loads(self.body), None
        except ValueError as exc:
            return None, f"invalid JSON ({type(exc).__name__})"

def request_ok(http: HttpClient, name: str, method: str, path: str, expected: str = "200",
               **kwargs: Any) -> bool:
    http.request(method, path, **kwargs)
    if http.status != expected:
        fail(name, f"{method} {path} status={http.status} expected {expected}", http)
        return False
    return True

def route_problems(obj: Any, tag: str = "") -> list[str]:
    pre = f"{tag}: " if tag else ""
    if not isinstance(obj, dict):
        return [f"{pre}not a JSON object"]
    p: list[str] = []
    need(p, isinstance(obj.get("predicted_intent"), str) and bool(obj["predicted_intent"]),
         f"{pre}predicted_intent missing")
    need(p, unit(obj.get("confidence")) is not None, f"{pre}confidence not in [0,1]")
    need(p, obj.get("review_recommendation") in ACTIONS, f"{pre}review_recommendation missing/invalid")
    need(p, isinstance(obj.get("needs_review"), bool), f"{pre}needs_review not bool")
    rid = obj.get("request_id")
    need(p, isinstance(rid, str) and bool(RID_RE.match(rid)), f"{pre}request_id missing/invalid")
    return p

def check_import_scan(root: Path) -> None:
    app_dir = root / "backend" / "app"
    if not app_dir.is_dir():
        fail("import-scan", f"backend/app directory not found: {app_dir}")
        return
    forbidden, violations = {"modal", "torch", "transformers"}, []
    files = sorted(app_dir.rglob("*.py"))
    for path in files:
        rel = path.relative_to(app_dir).as_posix()
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        except SyntaxError as exc:
            violations.append(f"backend/app/{rel}:{exc.lineno}: syntax error")
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                violations += [f"backend/app/{rel}:{node.lineno}: import {a.name}" for a in node.names
                               if a.name.split(".")[0] in forbidden]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                if node.module.split(".")[0] in forbidden:
                    violations.append(f"backend/app/{rel}:{node.lineno}: from {node.module} import ...")
    if violations:
        fail("import-scan", "forbidden imports: " + "; ".join(violations[:10]))
    else:
        record("import-scan", "PASS", f"no modal/torch/transformers imports in {len(files)} backend/app files")

def check_manifest(root: Path, skip: bool) -> None:
    if skip:
        record("manifest", "SKIP", "--skip-artifacts")
        return
    if not (root / "infra-eval" / "deploy" / "verify_artifacts.py").is_file():
        fail("manifest", "helper infra-eval/deploy/verify_artifacts.py not found")
        return
    try:
        proc = subprocess.run(
            [sys.executable, "infra-eval/deploy/verify_artifacts.py", "--root", "artifacts", "--layout"],
            cwd=str(root), capture_output=True, text=True, timeout=120.0)
        rc, out = proc.returncode, proc.stdout + proc.stderr
    except (OSError, subprocess.TimeoutExpired):
        rc, out = 1, "verify_artifacts.py failed to run"
    last = next((line for line in reversed(out.splitlines()) if line.strip()), "")
    if rc == 0:
        record("manifest", "PASS", last or "artifacts layout and manifest verified")
    elif rc == 2:
        fail("manifest", f"manifest missing or unavailable: {last or 'exit 2'}")
    else:
        fail("manifest", f"artifact verification failed (exit {rc}): {last or 'no output'}")

def check_healthz(http: HttpClient, root: Path, target: str, allow_stub: bool, retries: int) -> str:
    attempts, attempt = retries + 1, 1
    while True:
        http.request("GET", "/healthz")
        if http.status == "200" or attempt >= attempts:
            break
        time.sleep(min(attempt, 4))
        attempt += 1
    if http.status != "200":
        rc_note = f" curl_exit={http.rc}" if http.rc else ""
        fail("healthz", f"GET /healthz status={http.status}{rc_note} attempts={attempt}", http)
        return ""
    data, err = http.body_json()
    if err or not isinstance(data, dict):
        fail("healthz", err or "healthz response is not a JSON object", http); return ""
    fb, mode = str(data.get("feedback_storage") or "-"), data.get("runtime_mode")
    prec, sha = data.get("active_precision"), data.get("artifact_sha256")
    p: list[str] = []
    need(p, data.get("status") == "ok", f"status={data.get('status')!r} (expected 'ok')")
    need(p, data.get("contract_version") == "1.1.0",
         f"contract_version={data.get('contract_version')!r} (expected '1.1.0')")
    stub = mode == "stub" or prec == "stub"
    need(p, not stub or allow_stub, "stub runtime detected; pass --allow-stub only for local dev")
    note = ""
    manifest = root / "artifacts" / "MANIFEST.sha256"
    if target == "local" and manifest.is_file() and isinstance(sha, str) and sha:
        try:
            pairs = [ln.split("  ", 1) for ln in manifest.read_text(encoding="utf-8").splitlines()]
            shas = {x[0].strip() for x in pairs if len(x) == 2 and x[1].endswith(".onnx")}
        except OSError:
            shas = set()
        if shas:
            need(p, sha in shas, "artifact_sha256 does not match artifacts/MANIFEST.sha256 ONNX entries")
            note = " manifest_onnx=match" if sha in shas else ""
    detail = (f"runtime_mode={mode} active_precision={prec} commit_sha={data.get('commit_sha')} "
              f"artifact_sha256={sha or 'none'} feedback_storage={fb}"
              + (" stub_allowed" if stub and allow_stub else ""))
    if p:
        fail("healthz", f"{'; '.join(p)} [{detail}]", http)
    else:
        record("healthz", "PASS", detail + note)
    return fb

def check_readyz(http: HttpClient) -> None:
    if not request_ok(http, "readyz", "GET", "/readyz"): return
    data, err = http.body_json()
    if err or not isinstance(data, dict) or data.get("status") != "ready":
        fail("readyz", err or f"status={data.get('status') if isinstance(data, dict) else None!r} (expected 'ready')", http)
    else:
        record("readyz", "PASS", "status=ready")

def check_route(http: HttpClient, route_json: str) -> None:
    if not request_ok(http, "route", "POST", "/v1/route", json_body=route_json, rate_limited=True): return
    data, err = http.body_json()
    problems = [err or "invalid JSON"] if err else route_problems(data)
    if problems: fail("route", "; ".join(problems), http); return
    record("route", "PASS",
           f"predicted_intent={data['predicted_intent']} confidence={float(data['confidence']):.4f} "
           f"review_recommendation={data['review_recommendation']} "
           f"needs_review={str(data['needs_review']).lower()} request_id={data['request_id']}")

def check_compare(http: HttpClient, compare_json: str) -> None:
    if not request_ok(http, "compare", "POST", "/v1/compare", json_body=compare_json, rate_limited=True): return
    data, err = http.body_json()
    p: list[str] = [err] if err else ([] if isinstance(data, dict) else ["compare response is not a JSON object"])
    if not p:
        for key in ("baseline", "tuned"):
            if key in data: p.extend(route_problems(data[key], key))
            else: p.append(f"missing {key}")
        need(p, isinstance(data.get("delta_flags"), list), "delta_flags missing/not a list")
    if p: fail("compare", "; ".join(p), http); return
    base, tuned = data["baseline"], data["tuned"]
    record("compare", "PASS",
           f"baseline={base['predicted_intent']}/{base['review_recommendation']} "
           f"tuned={tuned['predicted_intent']}/{tuned['review_recommendation']} "
           f"delta_flags={len(data['delta_flags'])}")

def batch_problems(data: Any, err: str | None, ids: list[str], labeled: bool) -> list[str]:
    if err: return [err]
    if not isinstance(data, dict): return ["batch response is not a JSON object"]
    raw_results, raw_summary = data.get("results"), data.get("summary")
    p: list[str] = []
    need(p, isinstance(raw_results, list), "results missing/not a list")
    need(p, isinstance(raw_summary, dict), "summary missing/not an object")
    results = raw_results if isinstance(raw_results, list) else []
    summary = raw_summary if isinstance(raw_summary, dict) else {}
    n = len(ids)
    got_ids = [r.get("id") if isinstance(r, dict) else None for r in results]
    need(p, len(results) == n, f"results count {len(results)} != {n}")
    need(p, got_ids == ids, f"result ids {got_ids} != {ids}")
    need(p, summary.get("n") == n, f"summary.n={summary.get('n')!r} != {n}")
    need(p, summary.get("ok") == n, f"summary.ok={summary.get('ok')!r} != {n}")
    need(p, summary.get("errors") == 0, f"summary.errors={summary.get('errors')!r} != 0")
    need(p, all(isinstance(r, dict) and r.get("ok") is True for r in results), "result item not ok")
    scored = summary.get("scored")
    if labeled:
        need(p, all(isinstance(r, dict) and r.get("label_valid") is True for r in results),
             "labeled result label_valid not true")
        need(p, isinstance(scored, dict), "summary.scored missing on labeled batch")
        if isinstance(scored, dict):
            for field in SCORED:
                need(p, unit(scored.get(field)) is not None, f"summary.scored.{field} missing/out of range")
    else:
        need(p, scored is None, "summary.scored present on unlabeled batch")
    return p

def batch_detail(data: dict[str, Any], labeled: bool) -> str:
    summary = data["summary"]
    if not labeled:
        return f"n={summary['n']} ok={summary['ok']} scored=absent"
    scored = summary["scored"]
    return (f"n={summary['n']} ok={summary['ok']} accuracy_top1={unit(scored['accuracy_top1']):.4f} "
            f"macro_f1={unit(scored['macro_f1']):.4f}")

def check_batch(http: HttpClient, kind: str, ids: list[str], csv_unlabeled: str, csv_labeled: str,
                batch_json: str) -> None:
    name, labeled = f"batch-{kind}", kind == "labeled"
    csv_body = csv_labeled if labeled else csv_unlabeled
    if not request_ok(http, name, "POST", "/v1/route/batch", csv_body=csv_body, rate_limited=True): return
    data, err = http.body_json()
    problems = batch_problems(data, err, ids, labeled)
    if problems: fail(name, f"csv: {'; '.join(problems)}", http); return
    summary = f"csv {batch_detail(data, labeled)}"
    if not labeled:
        if not request_ok(http, name, "POST", "/v1/route/batch", json_body=batch_json, rate_limited=True): return
        data, err = http.body_json()
        problems = batch_problems(data, err, ["j1", "j2"], False)
        if problems: fail(name, f"json: {'; '.join(problems)}", http); return
        summary += f"; json {batch_detail(data, False)}"
    record(name, "PASS", summary)

def stats_total(http: HttpClient) -> int | None:
    data, err = http.body_json()
    total = data.get("total_feedback") if isinstance(data, dict) else None
    if err or not isinstance(total, int) or isinstance(total, bool) or total < 0: return None
    return total

def check_feedback(http: HttpClient, target: str, fb_storage: str, route_json: str) -> None:
    if fb_storage == "disabled":
        if target == "modal": fail("feedback-roundtrip", "feedback storage is disabled on the deployed backend")
        else: record("feedback-roundtrip", "SKIP", "feedback_storage=disabled")
        return
    if not request_ok(http, "feedback-roundtrip", "GET", "/v1/feedback/stats"): return
    before = stats_total(http)
    if before is None: fail("feedback-roundtrip", "GET /v1/feedback/stats invalid stats JSON", http); return
    if not request_ok(http, "feedback-roundtrip", "POST", "/v1/route", json_body=route_json, rate_limited=True): return
    data, err = http.body_json()
    route_issues = [err or "invalid JSON"] if err else route_problems(data)
    pred_rid = data.get("request_id") if isinstance(data, dict) else None
    if route_issues or not isinstance(pred_rid, str) or not RID_RE.match(pred_rid):
        fail("feedback-roundtrip", f"route response invalid: {'; '.join(route_issues) or 'request_id'}", http); return
    http.request("POST", "/v1/feedback",
                 json_body=json.dumps({"request_id": pred_rid, "feedback_type": "confirm"}), rate_limited=True)
    if not is_2xx(http.status): fail("feedback-roundtrip", f"POST /v1/feedback status={http.status}", http); return
    data, err = http.body_json()
    p: list[str] = [err or "feedback response is not a JSON object"] if (err or not isinstance(data, dict)) else []
    if not p:
        need(p, data.get("persisted") is True, f"persisted={data.get('persisted')!r} (expected true)")
        need(p, data.get("feedback_type") == "confirm", f"feedback_type={data.get('feedback_type')!r}")
        need(p, data.get("request_id") == pred_rid, "request_id mismatch")
        need(p, isinstance(data.get("feedback_id"), str) and bool(data.get("feedback_id")), "feedback_id missing")
    if p: fail("feedback-roundtrip", f"POST /v1/feedback: {'; '.join(p)}", http); return
    if not request_ok(http, "feedback-roundtrip", "GET", "/v1/feedback/stats"): return
    after = stats_total(http)
    if after is None: fail("feedback-roundtrip", "GET /v1/feedback/stats after invalid stats JSON", http); return
    if after != before + 1:
        fail("feedback-roundtrip", f"total_feedback before={before} after={after} expected={before + 1}", http); return
    record("feedback-roundtrip", "PASS", f"total_feedback {before}->{after}; request_id={pred_rid}")

def check_policy(http: HttpClient) -> None:
    if not request_ok(http, "policy", "GET", "/v1/policy?model=tuned"): return
    data, err = http.body_json()
    if err or not isinstance(data, dict): fail("policy", err or "policy response is not a JSON object", http); return
    p: list[str] = []
    need(p, data.get("model") in ("tuned", "baseline"), f"model={data.get('model')!r}")
    need(p, isinstance(data.get("policy_overridden"), bool), "policy_overridden not bool")
    need(p, isinstance(data.get("policy"), dict), "policy object missing")
    need(p, isinstance(data.get("base_version"), str) and bool(data.get("base_version")), "base_version missing")
    if p: fail("policy", "; ".join(p), http); return
    record("policy", "PASS",
           f"model={data['model']} base_version={data['base_version']} overlay_version={data.get('overlay_version')} "
           f"policy_overridden={str(data['policy_overridden']).lower()}")

def fetch_report(http: HttpClient, name: str) -> tuple[str, str]:
    http.request("GET", f"/v1/reports/{name}")
    if http.status == "404": return "missing", ""
    if http.status != "200": return "error", f"GET /v1/reports/{name} status={http.status} (request_id={http.rid})"
    data, err = http.body_json()
    if err or not isinstance(data, dict):
        return "error", f"{name}: {err or 'report JSON is not an object'} (request_id={http.rid})"
    return "ok", f"json keys={len(data)}"

def check_reports(http: HttpClient, target: str, allow_stub: bool,
                  allow_missing_k6: bool, allow_missing_eval: bool = False) -> None:
    if not request_ok(http, "reports", "GET", "/v1/reports/nope", expected="404"): return
    if not request_ok(http, "reports", "GET", "/v1/reports/..%2F..%2Fetc%2Fpasswd", expected="404"): return
    eval_state, eval_detail = fetch_report(http, "eval_summary")
    if eval_state == "error": fail("reports", eval_detail); return
    if eval_state == "missing" and not (allow_stub or allow_missing_eval):
        fail("reports", "eval_summary missing status=404 (it ships in the reports addendum; "
                        "pass --allow-missing-addendum before it is uploaded)", http); return
    eval_why = "--allow-stub" if allow_stub else "--allow-missing-addendum"
    k6_state, k6_detail = fetch_report(http, "k6_summary")
    if k6_state == "error": fail("reports", k6_detail); return
    if eval_state == "missing" and k6_state == "missing":
        record("reports", "SKIP", f"eval_summary and k6_summary absent (allowed with {eval_why})")
    elif eval_state == "missing":
        record("reports", "SKIP", f"eval_summary absent (allowed with {eval_why}); k6_summary {k6_detail}")
    elif k6_state == "missing":
        if target == "modal" and not allow_missing_k6:
            fail("reports", "k6_summary missing status=404 (required for --target modal; "
                            "publish benchmarks or pass --allow-missing-k6)", http)
        elif target == "modal":
            record("reports", "SKIP", f"k6_summary absent (allowed by --allow-missing-k6); "
                                      f"eval_summary {eval_detail}")
        else:
            record("reports", "SKIP", f"k6_summary absent (not required for --target local); "
                                      f"eval_summary {eval_detail}")
    else:
        record("reports", "PASS", f"eval_summary {eval_detail}; k6_summary {k6_detail}")

def check_metrics(http: HttpClient) -> None:
    if not request_ok(http, "metrics", "GET", "/metrics"): return
    if not re.search(r"^# HELP ", http.body, re.M):
        fail("metrics", "GET /metrics body has no '# HELP' line", http)
    elif not re.search(r"intentfit_(http_requests_total|service_ready|http_request_duration_seconds|"
                       r"routing_actions_total|feedback_events_total)", http.body):
        fail("metrics", "known intentfit metric family missing from /metrics", http)
    else:
        record("metrics", "PASS", "prometheus exposition with # HELP and intentfit metric families")

def check_docs(http: HttpClient) -> None:
    if not request_ok(http, "docs", "GET", "/docs"): return
    if not http.body.strip(): fail("docs", "GET /docs returned an empty body", http)
    else: record("docs", "PASS", "GET /docs 200")

def check_cors(http: HttpClient, origin: str) -> None:
    if not origin: fail("cors", "set --origin to the exact Vercel origin"); return
    http.request("OPTIONS", "/v1/route", origin=origin, preflight=True)
    status, headers = parse_headers(http.head)
    acao = headers.get("access-control-allow-origin")
    p: list[str] = []
    need(p, is_2xx(status), f"OPTIONS status={status or 'unknown'} (expected 2xx)")
    need(p, acao is not None, "access-control-allow-origin missing")
    need(p, acao is None or acao == origin, f"access-control-allow-origin={acao!r} != origin {origin!r}")
    if p: fail("cors", f"allowed origin: {'; '.join(p)}", http); return
    evil = "https://evil.example"
    http.request("OPTIONS", "/v1/route", origin=evil, preflight=True)
    _, headers = parse_headers(http.head)
    evil_acao = headers.get("access-control-allow-origin")
    if evil_acao is not None and (evil_acao == evil or evil_acao == "*"):
        fail("cors", f"disallowed origin: echoed in access-control-allow-origin ({evil_acao})", http)
    else:
        record("cors", "PASS", f"origin {origin} allowed exactly; {evil} not echoed")

def check_headers(http: HttpClient) -> None:
    http.request("GET", "/healthz")
    status, headers = parse_headers(http.head)
    p: list[str] = []
    need(p, is_2xx(status), f"status={status or 'unknown'} (expected 2xx)")
    for header, expected in (("x-request-id", None), ("x-content-type-options", "nosniff"),
                             ("x-frame-options", "DENY"), ("referrer-policy", None),
                             ("content-security-policy", None)):
        value = headers.get(header, "")
        if expected is not None: need(p, value.lower() == expected.lower(), f"{header} != {expected}")
        else: need(p, bool(value), f"{header} missing")
    if p: fail("headers", "; ".join(p), http)
    else:
        record("headers", "PASS", "X-Request-ID, X-Content-Type-Options=nosniff, X-Frame-Options=DENY, "
                                   "Referrer-Policy, Content-Security-Policy present")

def check_error_envelope(http: HttpClient, canary: str) -> None:
    http.request("POST", "/v1/route", json_body=json.dumps({"text": (canary + "x" * 2001)[:2001]}),
                 rate_limited=True)
    if not (len(http.status) == 3 and http.status.startswith("4")):
        fail("error-envelope", f"POST /v1/route overlong status={http.status} expected 4xx", http); return
    data, err = http.body_json()
    body = data.get("error") if isinstance(data, dict) else None
    if err or not isinstance(body, dict):
        fail("error-envelope", f"status={http.status} body is not a JSON error envelope "
                               f"({err or 'missing error object'})", http); return
    p: list[str] = []
    need(p, isinstance(body.get("code"), str) and bool(body.get("code")), "error.code missing/invalid")
    need(p, isinstance(body.get("message"), str) and bool(body.get("message")), "error.message missing/invalid")
    need(p, isinstance(body.get("details"), dict), "error.details missing/not an object")
    need(p, isinstance(body.get("request_id"), str) and bool(body.get("request_id")), "error.request_id missing/invalid")
    need(p, canary not in http.body, "input text echoed in error body")
    if p: fail("error-envelope", f"status={http.status} {'; '.join(p)}", http)
    else: record("error-envelope", "PASS", f"status={http.status} code={body['code']}; input not echoed")

def main(argv: list[str]) -> int:
    global OUT_HANDLE
    root_arg, target, base_url, origin, skip_arg, stub_arg, missing_k6_arg, out_file, curl_bin, curl_timeout, warmup = argv
    root = Path(root_arg)
    if out_file:
        try:
            OUT_HANDLE = open(out_file, "w", encoding="utf-8")
        except OSError:
            print(f"preflight: cannot write --out file: {out_file}", file=sys.stderr)
            return 2
    check_import_scan(root)
    check_manifest(root, skip_arg == "1")
    http = HttpClient(base_url, curl_bin, curl_timeout)
    fb_storage = check_healthz(http, root, target, stub_arg == "1", int(warmup))
    check_readyz(http)
    route_json = json.dumps({"text": "my card was swallowed by an ATM"})
    check_route(http, route_json)
    check_compare(http, json.dumps({"text": "Where is my refund?"}))
    csv_unlabeled = "id,text\nr1,my card was swallowed by an ATM\nr2,card not working\n"
    csv_labeled = ("id,text,label\nr1,my card was swallowed by an ATM,card_swallowed\n"
                   "r2,card not working,card_not_working\n")
    batch_json = json.dumps({"items": [{"id": "j1", "text": "card not working"},
                                       {"id": "j2", "text": "Where is my refund?"}]})
    check_batch(http, "unlabeled", ["r1", "r2"], csv_unlabeled, csv_labeled, batch_json)
    check_batch(http, "labeled", ["r1", "r2"], csv_unlabeled, csv_labeled, batch_json)
    check_feedback(http, target, fb_storage, route_json)
    check_policy(http)
    check_reports(http, target, stub_arg == "1", missing_k6_arg in ("1", "2"),
                  missing_k6_arg == "2")
    check_metrics(http)
    check_docs(http)
    check_cors(http, origin)
    check_headers(http)
    check_error_envelope(http, "PF_ECHO_CANARY_7f3a")
    if FAILED > 0:
        emit(f"PREFLIGHT: FAIL ({FAILED} fail, {PASSED} pass, {SKIPPED} skip)")
        code = 1
    else:
        emit(f"PREFLIGHT: PASS ({PASSED} pass, {SKIPPED} skip)")
        code = 0
    if OUT_HANDLE is not None:
        OUT_HANDLE.close()
    return code

if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
PY
