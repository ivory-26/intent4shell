#!/usr/bin/env python3
"""Merge a k6 benchmark run directory into a contract-valid k6_summary.json.

Usage (stdlib only, Python 3.11+; exit 0 ok, 1 data/validation error, 2 usage error):
    python infra-eval/k6/merge_k6.py --run-dir RUN_DIR [--out PATH] [--allow-missing-rss] [--schema PATH]
    python infra-eval/k6/merge_k6.py --check FILE [--schema PATH]
--run-dir and --check are mutually exclusive and one is required; --out defaults to RUN_DIR/k6_summary.json
and --schema to contracts/schemas/k6_summary.schema.json.

Inputs (RUN_DIR, issue #21 interface 2): run_meta.json ("intent4shell-k6-run/1") and per mode
<mode>/{mode_meta.json, k6_raw_summary.json ("intent4shell-k6-raw/1"), healthz.json, rss_samples.csv
(epoch_ms,vmrss_kb,vmhwm_kb, ~1 s sampling)}. Output is validated with
scripts/contracts_checks/common.validate() before an atomic write (temp file + os.replace; indent 2,
LF, trailing newline, UTF-8); stdout gets a per-mode table, stderr errors. --check validates only and
prints "ok" or the schema errors.

Mapping: modes run in run_meta["modes"] order; missing/invalid mode_meta, status "failed" or a missing
or invalid raw summary skips a mode (reason in environment_notes); "thresholds_failed"/"cloud_failed"
are kept and noted; zero usable modes -> exit 1. Gates per mode: healthz feedback_storage ==
"disabled" and otel_enabled == false, else exit 1; runtime = active_precision. Stage fields:
p50/p90/p95/p99_ms rounded 2 dp; rps = requests/duration_s rounded 3 dp; error_rate and
http_req_failed (raw http_req_failed_rate) rounded 6 dp, values above 1 rejected as corrupted; status_counts ints;
peak_rss_mb = max(vmrss_kb)/1024 rounded 1 dp over samples with k6_start_epoch_ms +
start_offset_s*1000 <= epoch_ms <= k6_start_epoch_ms + (start_offset_s + duration_s + gap_s)*1000.
Missing, null or negative stats exit 1. --allow-missing-rss writes 0 for an empty window, forces
provenance "illustrative" and says so in the notes.

Provenance: run_meta["provenance"]; quick/stub/external/--allow-missing-rss zero-fills force
"illustrative". split.name = local_compose_benchmark | local_stub_smoke (stub) | external_target
(external); role "benchmark"; n = stage results; seed 0. config_sha256 = sha256 of canonical JSON
(sort_keys, separators (",", ":")) of {"plan", "endpoint", "batch_size", "modes_env",
"script_versions", "quick", "stub"} over kept modes, with script_versions = {"k6_load": raw
script_version, "runner": runner_version, "merge": "merge-k6-1.0.0"}. config.script_version =
"<raw>+merge-k6-1.0.0". No capacity block is emitted.
"""
from __future__ import annotations

import argparse, hashlib, json, math, os, re, sys, tempfile
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))
from contracts_checks.common import validate  # noqa: E402

MERGE_VERSION = "merge-k6-1.0.0"
SCHEMA_VERSION = CONTRACT_VERSION = "1.1.0"
DEFAULT_SCHEMA = REPO_ROOT / "contracts" / "schemas" / "k6_summary.schema.json"
RUN_FORMAT, RAW_FORMAT = "intent4shell-k6-run/1", "intent4shell-k6-raw/1"
ALLOWED_MODES = ("pytorch_fp32", "onnx_int8", "onnx_int8_microbatch")
STAGE_LABELS, KEPT_STATUSES = ("1x", "10x", "50x"), ("ok", "thresholds_failed", "cloud_failed")
PROVENANCES = ("measured", "projected", "illustrative")
GIT_SHA_RE = re.compile(r"[0-9a-f]{7,40}")
RSS_COLUMNS = ("epoch_ms", "vmrss_kb", "vmhwm_kb")
MICROBATCH_NOTE = ("Backend micro-batcher status: the MICRO_BATCH_ENABLED flag is reported by /healthz; "
                   "see docs/EVALUATION.md \u00a710 for whether batching is implemented at this commit.")
STUB_NOTE = "INFERENCE_STUB deterministic stub, not model inference."
PROVENANCE_MEANING = {
    "measured": ("values were measured by the k6 runs recorded in this run directory and are reportable as measured "
                 "results subject to the caveats in these notes"),
    "projected": "values are projections derived from measurements, not direct measurements",
    "illustrative": "values are illustrative only and must not be cited as measured performance"}


class MergeError(Exception):
    """Data, health-gate or validation failure (exit code 1)."""


def _need(cond, message):
    if not cond:
        raise MergeError(message)


def _one_line(text): return " ".join(str(text).split())


def _reject_constant(name): raise ValueError(f"non-standard JSON constant {name!r}")


def _load_json(path):
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        raise MergeError(f"file not found: {path}") from None
    except OSError as exc:
        raise MergeError(f"cannot read {path}: {exc}") from None
    try:
        return json.loads(text, parse_constant=_reject_constant)
    except (json.JSONDecodeError, ValueError) as exc:
        raise MergeError(f"invalid JSON in {path}: {exc}") from None


def _obj(value, where):
    _need(isinstance(value, dict), f"{where}: expected JSON object, got {'null' if value is None else type(value).__name__}")
    return value


def _str(value, where):
    _need(isinstance(value, str) and bool(value.strip()), f"{where}: expected non-empty string, got {value!r}")
    return value


def _bool(obj, key, where):
    _need(isinstance(obj.get(key), bool), f"{where}: {key} missing or not a boolean, got {obj.get(key)!r}")
    return obj[key]


def _num(value, where, *, integer=False, minimum=0.0, exclusive=False):
    kind = "integer" if integer else "number"
    _need(value is not None, f"{where}: missing (null) required {kind}")
    _need(not isinstance(value, bool) and isinstance(value, (int, float)), f"{where}: expected {kind}, got {type(value).__name__}")
    num = float(value)
    _need(math.isfinite(num), f"{where}: non-finite number {value!r}")
    _need(not integer or num.is_integer(), f"{where}: expected integer, got {value!r}")
    _need(num >= 0, f"{where}: negative value {value!r} is not allowed")
    _need(num > minimum if exclusive else num >= minimum, f"{where}: value {value!r} must be {'>' if exclusive else '>='} {minimum}")
    return int(num) if integer else num


def _clean_number(value):
    num = float(value)
    return 0 if num == 0.0 else (int(num) if num.is_integer() else num)


def _round_out(value, ndigits): return _clean_number(round(float(value), ndigits))


def _fmt_number(value):
    if isinstance(value, bool):
        return str(value).lower()
    return str(int(value)) if isinstance(value, float) and value.is_integer() else str(value)


def _human_bytes(num):
    if num == 0:
        return "unlimited"
    value = float(num)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if value < 1024 or unit == "TiB":
            return f"{int(value)} B" if unit == "B" else f"{value:.1f} {unit}"
        value /= 1024
    return f"{num} B"


def _fmt_nano_cpus(value):
    return "0 (no CPU quota)" if value == 0 else f"{_fmt_number(value)} ({_fmt_number(round(value / 1_000_000_000, 3))} CPUs)"


def _fmt_env_value(value): return value if isinstance(value, str) else json.dumps(value, sort_keys=True)


def _clamp_rate(value, where):
    num = _num(value, where)
    _need(num <= 1.0, f"{where}: rate {value!r} is above 1; the raw summary looks corrupted")
    return _round_out(num, 6)


# --- input validation / readers -----------------------------------------------


def _validate_run_meta(run_meta):
    w = "run_meta.json"
    _need(run_meta.get("format") == RUN_FORMAT, f"{w}: format is {run_meta.get('format')!r}, expected {RUN_FORMAT!r}")
    git_sha = run_meta.get("git_sha")
    _need(isinstance(git_sha, str) and GIT_SHA_RE.fullmatch(git_sha) is not None, f"{w}: git_sha must be 7-40 lowercase hex characters, got {git_sha!r}")
    modes = run_meta.get("modes")
    _need(isinstance(modes, list) and bool(modes), f"{w}: modes must be a non-empty list")
    for idx, mode in enumerate(modes):
        _need(isinstance(mode, str) and mode in ALLOWED_MODES, f"{w}: modes[{idx}] {mode!r} is not a supported mode (expected one of {', '.join(ALLOWED_MODES)})")
    _need(len(set(modes)) == len(modes), f"{w}: duplicate mode in modes {modes!r}")
    hw = _obj(run_meta.get("hardware"), f"{w}: hardware")
    ram = _num(hw.get("ram_gb"), f"{w}: hardware.ram_gb")
    _need(ram > 0, f"{w}: hardware.ram_gb must be > 0, got {ram!r}")
    hardware = {"cpu_model": _str(hw.get("cpu_model"), f"{w}: hardware.cpu_model"),
                "cores": _num(hw.get("cores"), f"{w}: hardware.cores", integer=True, minimum=1),
                "ram_gb": _round_out(ram, 1), "os": _str(hw.get("os"), f"{w}: hardware.os")}
    endpoint = run_meta.get("endpoint")
    _need(endpoint in ("route", "batch"), f"{w}: endpoint is {endpoint!r}, expected 'route' or 'batch'")
    batch_size = None
    if endpoint == "batch":
        batch_size = _num(run_meta.get("batch_size"), f"{w}: batch_size (required for endpoint 'batch')", integer=True, minimum=1)
    else:
        raw_bs = run_meta.get("batch_size")  # route has no batch size; raw summary records null
        _need(raw_bs is None or (isinstance(raw_bs, (int, float)) and not isinstance(raw_bs, bool) and float(raw_bs).is_integer()),
              f"{w}: batch_size has invalid value {raw_bs!r}")
    stub, external = _bool(run_meta, "stub", w), _bool(run_meta, "external", w)
    quick, git_dirty = _bool(run_meta, "quick", w), _bool(run_meta, "git_dirty", w)
    prov_raw = run_meta.get("provenance")
    if prov_raw is None:
        _need(stub or external, f"{w}: provenance is missing")
    else:
        _need(prov_raw in PROVENANCES, f"{w}: provenance is {prov_raw!r}, expected one of {', '.join(PROVENANCES)}")
    k6_version, base_url, docker, runner_version = (run_meta.get(k) for k in ("k6_version", "base_url", "docker", "runner_version"))
    return {"git_sha": git_sha, "modes": list(modes), "endpoint": endpoint, "batch_size": batch_size, "stub": stub,
            "external": external, "quick": quick, "git_dirty": git_dirty, "provenance_raw": prov_raw, "hardware": hardware,
            "runner_version": runner_version if isinstance(runner_version, str) else None,
            "k6_version": k6_version if isinstance(k6_version, str) and k6_version.strip() else "unknown",
            "base_url": base_url if isinstance(base_url, str) and base_url.strip() else None,
            "docker": docker if isinstance(docker, dict) else None}


def _read_mode_meta(mode_dir):
    path = mode_dir / "mode_meta.json"
    if not path.is_file():
        return None, "mode_meta.json missing"
    try:
        meta = _load_json(path)
    except MergeError as exc:
        return None, f"mode_meta.json invalid ({exc})"
    return (meta, None) if isinstance(meta, dict) else (None, "mode_meta.json invalid (not a JSON object)")


def _read_raw_summary(mode_dir):
    bad = lambda msg: (None, f"k6 raw summary invalid ({msg})")
    path = mode_dir / "k6_raw_summary.json"
    if not path.is_file():
        return None, "k6 raw summary missing"
    try:
        raw = _load_json(path)
    except MergeError as exc:
        return bad(str(exc))
    if not isinstance(raw, dict):
        return bad("not a JSON object")
    if raw.get("format") != RAW_FORMAT:
        return bad(f"format {raw.get('format')!r}, expected {RAW_FORMAT!r}")
    plan = raw.get("plan")
    if not isinstance(raw.get("script_version"), str) or not raw["script_version"].strip():
        return bad("script_version missing")
    if not isinstance(plan, dict) or not isinstance(plan.get("stages"), list) or not plan["stages"]:
        return bad("plan/plan.stages missing or empty")
    if not isinstance(raw.get("stages"), dict):
        return bad("stages missing")
    tf = raw.get("thresholds_failed")
    if not isinstance(tf, list) or not all(isinstance(item, str) for item in tf):
        return bad("thresholds_failed missing or not a list of strings")
    return raw, None


def _failed_reason(meta):
    code, err = meta.get("k6_exit_code"), meta.get("error")
    detail = ([f"k6 exit code {code}"] if isinstance(code, int) and not isinstance(code, bool) else [])
    detail += [_one_line(err)] if isinstance(err, str) and err.strip() else []
    return "status failed (" + "; ".join(detail) + ")" if detail else "status failed"


def _load_healthz(mode, mode_dir):
    path = mode_dir / "healthz.json"
    _need(path.is_file(), f"{mode}/healthz.json missing")
    try:
        healthz = _load_json(path)
    except MergeError as exc:
        raise MergeError(f"{mode}/healthz.json: {exc}") from None
    _need(isinstance(healthz, dict), f"{mode}/healthz.json: expected a JSON object")
    _need(healthz.get("feedback_storage") == "disabled", f"mode {mode}: health gate failed: healthz feedback_storage is {healthz.get('feedback_storage')!r}, expected 'disabled'")
    _need(healthz.get("otel_enabled") is False, f"mode {mode}: health gate failed: healthz otel_enabled is {healthz.get('otel_enabled')!r}, expected false")
    return healthz


def _read_rss_samples(csv_path):
    """Return (rows, note); rows are (epoch_ms, vmrss_kb, vmhwm_kb) integer tuples."""
    if not csv_path.is_file():
        return [], "rss_samples.csv missing"
    try:
        lines = [line for line in csv_path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    except OSError as exc:
        raise MergeError(f"cannot read {csv_path}: {exc}") from None
    if not lines:
        return [], "rss_samples.csv is empty"
    header = [cell.strip() for cell in lines[0].split(",")]
    missing = [col for col in RSS_COLUMNS if col not in header]
    _need(not missing, f"{csv_path}: rss_samples.csv header missing column(s) {', '.join(missing)} (expected {','.join(RSS_COLUMNS)})")
    cols = [header.index(col) for col in RSS_COLUMNS]
    rows = []
    for line_no, line in enumerate(lines[1:], start=2):
        cells = [cell.strip() for cell in line.split(",")]
        row = []
        for col, i in zip(RSS_COLUMNS, cols):
            text = cells[i] if i < len(cells) else ""
            _need(text != "", f"{csv_path}: line {line_no}: column {col} is empty")
            try:
                val = int(text)
            except ValueError:
                raise MergeError(f"{csv_path}: line {line_no}: column {col} is not an integer: {text!r}") from None
            _need(val >= 0, f"{csv_path}: line {line_no}: column {col} is negative: {val}")
            row.append(val)
        rows.append(tuple(row))
    return (rows, None) if rows else ([], "rss_samples.csv has no data rows")


# --- notes builders -----------------------------------------------------------


def _mode_notes(*, mode, endpoint, batch_size, status, k6_exit_code, runtime_mode, runtime, micro_batching,
                mem_limit, nano_cpus, readyz_wait_s, thresholds_failed, hwm_mb, missing_rss_labels, stub, image, env, model):
    ep_txt = f"endpoint POST /v1/route/batch (batch size {batch_size})" if endpoint == "batch" else "endpoint POST /v1/route (batch size n/a)"
    mem_txt = "container mem limit n/a (not recorded)" if mem_limit is None else f"container mem limit {_human_bytes(mem_limit)} ({mem_limit} bytes)"
    cpu_txt = "nano_cpus n/a (not recorded)" if nano_cpus is None else f"nano_cpus {_fmt_nano_cpus(nano_cpus)}"
    hwm_txt = "VmHWM peak (whole mode) n/a (no rss_samples.csv rows)" if hwm_mb is None else f"VmHWM peak (whole mode) {_fmt_number(hwm_mb)} MB"
    parts = [ep_txt, f"k6 status {status}, exit code {k6_exit_code}",
             f"healthz runtime_mode={runtime_mode}, active_precision={runtime}, micro_batching={str(micro_batching).lower()}",
             f"{mem_txt}, {cpu_txt}", f"readyz_wait_s {_fmt_number(readyz_wait_s)}",
             "thresholds_failed: " + (", ".join(thresholds_failed) if thresholds_failed else "none"), hwm_txt]
    parts += [f"model {_one_line(model)}"] if isinstance(model, str) and model.strip() else []
    parts += [f"image {_one_line(image)}"] if isinstance(image, str) and image.strip() else []
    parts += ["env " + ", ".join(f"{k}={_one_line(_fmt_env_value(env[k]))}" for k in sorted(env))] if env else []
    if missing_rss_labels:
        parts.append("stage " + ", ".join(missing_rss_labels) + " peak_rss_mb set to 0 because no rss_samples.csv rows fell in the "
                     "stage window (--allow-missing-rss; provenance forced to illustrative)")
    text = _one_line("; ".join(parts) + ".")
    return text + (" " + MICROBATCH_NOTE if mode == "onnx_int8_microbatch" else "") + (" " + STUB_NOTE if stub else "")


def _environment_notes(*, provenance, forced_reasons, hardware, docker, k6_version, quick, plan, endpoint,
                       batch_size, model, base_url, git_dirty, skipped, stub, external, used_missing_rss):
    prov = (f"Provenance '{provenance}': {PROVENANCE_MEANING[provenance]}; forced to 'illustrative' because {', '.join(forced_reasons)}."
            if forced_reasons else f"Provenance '{provenance}' (from run_meta.json): {PROVENANCE_MEANING[provenance]}.")
    parts = [prov, f"Hardware: host cpu_model={_one_line(hardware['cpu_model'])}, cores={hardware['cores']}, "
                   f"ram_gb={_fmt_number(hardware['ram_gb'])}, os={_one_line(hardware['os'])}."]
    if isinstance(docker, dict):
        ncpu, mem = docker.get("ncpu"), docker.get("mem_total_bytes")
        bits = [f"ncpu={_fmt_number(ncpu)}" if isinstance(ncpu, (int, float)) and not isinstance(ncpu, bool) else "ncpu=unknown"]
        ok_mem = isinstance(mem, (int, float)) and not isinstance(mem, bool) and math.isfinite(float(mem)) and mem >= 0
        bits.append(f"mem_total={_fmt_number(mem)} bytes ({_human_bytes(int(mem))})" if ok_mem else "mem_total=unknown")
        bits += [f"{k}={_one_line(docker[k])}" for k in ("operating_system", "server_version") if isinstance(docker.get(k), str) and docker[k].strip()]
        parts.append("Docker VM: " + ", ".join(bits) + ".")
    else:
        parts.append("Docker VM: details not recorded in run_meta.json.")
    ep_txt = f"POST /v1/route/batch (batch size {batch_size})" if endpoint == "batch" else "POST /v1/route (batch size n/a)"
    cfg = [f"endpoint {ep_txt}"] + ([f"model {_one_line(model)}"] if isinstance(model, str) and model.strip() else [])
    cfg += [f"base_url {_one_line(base_url)}"] if base_url else []
    parts += [f"k6 version: {_one_line(k6_version)}.", "Configuration: " + ", ".join(cfg) + "."]
    stage_bits = [f"{ps['label']} ({_fmt_number(ps['vus'])} VUs, {_fmt_number(ps['duration_s'])} s)" for ps in plan["stages"]]
    parts.append(f"Schedule: quick={'true (reduced quick smoke schedule)' if quick else 'false (full schedule)'}; stages "
                 + ", ".join(stage_bits) + f"; gap_s={_fmt_number(plan['gap_s'])}; warm-up excluded from percentiles.")
    parts.append("Load model: each stage runs closed-loop VUs with no think time between requests (k6 constant-vus executor), so RPS at each stage is latency-bound by the configured VU count.")
    parts.append("peak_rss_mb = max VmRSS of container PID 1 sampled ~1 s (/proc/1/status VmRSS from rss_samples.csv), divided by 1024 and rounded "
                 "to 1 decimal over each stage window from k6_start_epoch_ms + start_offset_s*1000 through k6_start_epoch_ms + "
                 "(start_offset_s + duration_s + gap_s)*1000 inclusive; mode notes also report the whole-mode VmHWM high-water mark.")
    parts.append("Skipped modes: " + "; ".join(f"{m} ({_one_line(r)})" for m, r in skipped) + "." if skipped else "Skipped modes: none.")
    parts.append("git_dirty=true (uncommitted changes when the run started)." if git_dirty else "git_dirty=false.")
    if stub:
        parts.append("WARNING: stub run: INFERENCE_STUB deterministic stub, not model inference; values are illustrative only and never evidence.")
    if external:
        parts.append(f"WARNING: external target run against{' ' + _one_line(base_url) if base_url else ''}; not the local Docker Compose benchmark and values are illustrative only.")
    if used_missing_rss:
        parts.append("WARNING: --allow-missing-rss was used; windows without RSS samples got peak_rss_mb 0 and provenance was forced to illustrative.")
    return _one_line(" ".join(parts))


# --- merge core ---------------------------------------------------------------


def _build_mode(*, mode, mode_meta, raw, healthz, rss_rows, rss_note, ctx, allow_missing_rss):
    where, mw = f"mode {mode}", f"{mode}/mode_meta.json: "
    status = mode_meta["status"]
    runtime = _str(healthz.get("active_precision"), f"{mode}/healthz.json: active_precision")
    runtime_mode = _str(healthz.get("runtime_mode"), f"{mode}/healthz.json: runtime_mode")
    micro = healthz.get("micro_batching")
    _need(isinstance(micro, bool), f"{mode}/healthz.json: micro_batching is missing or not a boolean ({micro!r})")
    endpoint, batch_size, quick = ctx["endpoint"], ctx["batch_size"], ctx["quick"]
    _need(raw.get("endpoint") == endpoint, f"{where}: k6_raw_summary.json endpoint is {raw.get('endpoint')!r}, run_meta.json endpoint is {endpoint!r}")
    raw_quick = raw.get("quick")
    _need(isinstance(raw_quick, bool) and raw_quick == quick, f"{where}: k6_raw_summary.json quick is {raw_quick!r}, run_meta.json quick is {quick!r}")
    _need("batch_size" in raw and raw.get("batch_size") == batch_size, f"{where}: k6_raw_summary.json batch_size is {raw.get('batch_size')!r}, expected {batch_size!r} from run_meta.json")
    k6_exit_code = _num(mode_meta.get("k6_exit_code"), mw + "k6_exit_code", integer=True)
    k6_start = _num(mode_meta.get("k6_start_epoch_ms"), mw + "k6_start_epoch_ms", integer=True)
    raw_mem, raw_cpus = mode_meta.get("container_mem_limit_bytes"), mode_meta.get("container_nano_cpus")
    mem_limit = None if raw_mem is None else _num(raw_mem, mw + "container_mem_limit_bytes", integer=True)
    nano_cpus = None if raw_cpus is None else _num(raw_cpus, mw + "container_nano_cpus")
    readyz_wait_s = _num(mode_meta.get("readyz_wait_s"), mw + "readyz_wait_s")
    env = mode_meta.get("env")
    _need(isinstance(env, dict), mw + "env missing or not a JSON object")
    plan = raw["plan"]
    gap_s = _num(plan.get("gap_s"), f"{where}: plan.gap_s")
    plan_stages = plan.get("stages")
    _need(isinstance(plan_stages, list) and bool(plan_stages), f"{where}: plan.stages must be a non-empty list")
    raw_stages, stages_out, missing_rss_labels, seen_labels = raw["stages"], [], [], set()
    for idx, pstage in enumerate(plan_stages):
        pstage = _obj(pstage, f"{where}: plan.stages[{idx}]")
        label = pstage.get("label")
        _need(label in STAGE_LABELS, f"{where}: plan.stages[{idx}].label is {label!r}, expected one of {', '.join(STAGE_LABELS)}")
        _need(label not in seen_labels, f"{where}: duplicate stage label {label!r} in plan.stages")
        seen_labels.add(label)
        sw = f"{where}: stage {label} "
        vus = _num(pstage.get("vus"), sw + "plan vus", integer=True, minimum=1)
        duration_s = _num(pstage.get("duration_s"), sw + "plan duration_s", exclusive=True)
        start_offset_s = _num(pstage.get("start_offset_s"), sw + "plan start_offset_s")
        _need(raw_stages.get(label) is not None, f"{where}: k6_raw_summary.json stages.{label} is missing")
        stage = _obj(raw_stages.get(label), f"{where}: stages.{label}")
        dur = _obj(stage.get("http_req_duration_ms"), sw + "http_req_duration_ms")
        pcts = {key: _round_out(_num(dur.get(key), sw + f"http_req_duration_ms.{key}"), 2) for key in ("p50", "p90", "p95", "p99")}
        requests = _num(stage.get("requests"), sw + "requests", integer=True)
        error_rate = _clamp_rate(stage.get("error_rate"), sw + "error_rate")
        http_failed = _clamp_rate(stage.get("http_req_failed_rate"), sw + "http_req_failed_rate")
        status_counts = {}
        for code, count in _obj(stage.get("status_counts"), sw + "status_counts").items():
            _need(isinstance(code, str), sw + f"status_counts key {code!r} is not a string")
            status_counts[code] = _num(count, sw + f"status_counts[{code!r}]", integer=True)
        win_start = k6_start + start_offset_s * 1000
        win_end = k6_start + (start_offset_s + duration_s + gap_s) * 1000
        in_window = [row for row in rss_rows if win_start <= row[0] <= win_end]
        if in_window:
            peak_rss_mb = _round_out(max(row[1] for row in in_window) / 1024.0, 1)
        elif allow_missing_rss:
            peak_rss_mb = 0
            missing_rss_labels.append(label)
        else:
            raise MergeError(f"{where}: no rss_samples.csv rows inside the {label} stage window [{_fmt_number(win_start)}, "
                             f"{_fmt_number(win_end)}] epoch_ms ({rss_note or 'all samples fall outside the window'}); "
                             "pass --allow-missing-rss to write 0 and force illustrative provenance")
        stages_out.append({"label": label, "vus": vus, "duration_s": _clean_number(duration_s), "warmup_excluded": True,
                           "p50_ms": pcts["p50"], "p90_ms": pcts["p90"], "p95_ms": pcts["p95"], "p99_ms": pcts["p99"],
                           "rps": _round_out(requests / duration_s, 3), "requests": requests, "error_rate": error_rate,
                           "http_req_failed": http_failed, "status_counts": status_counts, "peak_rss_mb": peak_rss_mb})
    hwm_mb = _round_out(max(row[2] for row in rss_rows) / 1024.0, 1) if rss_rows else None
    notes = _mode_notes(mode=mode, endpoint=endpoint, batch_size=batch_size, status=status, k6_exit_code=k6_exit_code,
                        runtime_mode=runtime_mode, runtime=runtime, micro_batching=micro, mem_limit=mem_limit, nano_cpus=nano_cpus,
                        readyz_wait_s=readyz_wait_s, thresholds_failed=raw["thresholds_failed"], hwm_mb=hwm_mb, missing_rss_labels=missing_rss_labels,
                        stub=ctx["stub"], image=mode_meta.get("image"), env=env, model=raw.get("model"))
    info = {"env": env, "plan": plan, "script_version": raw["script_version"], "model": raw.get("model"), "missing_rss": bool(missing_rss_labels)}
    return {"mode": mode, "runtime": runtime, "notes": notes, "stages": stages_out}, info


def _merge_run_dir(run_dir, allow_missing_rss):
    _need(run_dir.is_dir(), f"run directory does not exist: {run_dir}")
    meta_path = run_dir / "run_meta.json"
    _need(meta_path.is_file(), f"run_meta.json missing in {run_dir}")
    run_meta = _load_json(meta_path)
    _need(isinstance(run_meta, dict), "run_meta.json: expected a JSON object")
    rm = _validate_run_meta(run_meta)
    kept_modes, kept_info, skipped = [], [], []
    used_missing_rss, plan_ref, script_version_raw = False, None, None
    ctx = {"endpoint": rm["endpoint"], "batch_size": rm["batch_size"], "quick": rm["quick"], "stub": rm["stub"]}
    for mode in rm["modes"]:
        mode_dir = run_dir / mode
        mode_meta, reason = _read_mode_meta(mode_dir)
        if mode_meta is None:
            skipped.append((mode, reason)); continue
        if "mode" in mode_meta and mode_meta.get("mode") != mode:
            raise MergeError(f"{mode}/mode_meta.json: mode field is {mode_meta.get('mode')!r}, expected {mode!r}")
        status = mode_meta.get("status")
        if status == "failed":
            skipped.append((mode, _failed_reason(mode_meta))); continue
        if not isinstance(status, str) or status not in KEPT_STATUSES:
            skipped.append((mode, "mode_meta.json status missing/invalid" if not isinstance(status, str) else f"unsupported status {status!r}")); continue
        raw, reason = _read_raw_summary(mode_dir)
        if raw is None:
            skipped.append((mode, reason)); continue
        healthz = _load_healthz(mode, mode_dir)
        rss_rows, rss_note = _read_rss_samples(mode_dir / "rss_samples.csv")
        result, info = _build_mode(mode=mode, mode_meta=mode_meta, raw=raw, healthz=healthz, rss_rows=rss_rows,
                                   rss_note=rss_note, ctx=ctx, allow_missing_rss=allow_missing_rss)
        if plan_ref is None:
            plan_ref = info["plan"]
        elif info["plan"] != plan_ref:
            raise MergeError(f"mode {mode}: k6 plan differs from the first usable mode; all modes in one run must share the same k6 plan")
        if script_version_raw is None:
            script_version_raw = info["script_version"]
        elif info["script_version"] != script_version_raw:
            raise MergeError(f"mode {mode}: k6 script_version {info['script_version']!r} differs from {script_version_raw!r}")
        used_missing_rss = used_missing_rss or info["missing_rss"]
        kept_modes.append(result); kept_info.append(info)
    if not kept_modes:
        raise MergeError(f"no usable modes in {run_dir}: " + ("; ".join(f"{m}: {_one_line(r)}" for m, r in skipped) or "no modes listed"))
    stub, external = rm["stub"], rm["external"]
    forced_reasons = (["stub run (INFERENCE_STUB)"] if stub else []) + (["external target run"] if external else []) \
        + (["quick smoke schedule (--quick)"] if rm["quick"] else []) \
        + (["--allow-missing-rss was used for a stage window with no RSS samples"] if used_missing_rss else [])
    provenance = "illustrative" if forced_reasons else rm["provenance_raw"]
    if stub:
        split_name, split_source = "local_stub_smoke", "local Docker Compose k6 v2 stub smoke run (INFERENCE_STUB deterministic stub, not model inference; synthetic, not a measurement)"
    elif external:
        split_name, split_source = "external_target", "k6 v2 run against an external target (illustrative; not the local Docker Compose benchmark)"
    else:
        split_name, split_source = "local_compose_benchmark", "local Docker Compose k6 v2 sequential mode runs"
    config_payload = {"plan": plan_ref, "endpoint": rm["endpoint"], "batch_size": rm["batch_size"],
                      "modes_env": {m["mode"]: info["env"] for m, info in zip(kept_modes, kept_info)},
                      "script_versions": {"k6_load": script_version_raw, "runner": rm["runner_version"], "merge": MERGE_VERSION},
                      "quick": rm["quick"], "stub": stub}
    summary = {"schema_version": SCHEMA_VERSION, "contract_version": CONTRACT_VERSION,
               "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
               "git_sha": rm["git_sha"], "split": {"name": split_name, "role": "benchmark", "n": sum(len(m["stages"]) for m in kept_modes), "source": split_source},
               "seed": 0, "provenance": provenance, "hardware": rm["hardware"],
               "config_sha256": hashlib.sha256(json.dumps(config_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest(),
               "config": {"commit_sha": rm["git_sha"], "feedback_storage": "disabled", "obs_off": True, "script_version": f"{script_version_raw}+{MERGE_VERSION}"},
               "modes": kept_modes,
               "environment_notes": _environment_notes(
                   provenance=provenance, forced_reasons=forced_reasons, hardware=rm["hardware"], docker=rm["docker"], k6_version=rm["k6_version"],
                   quick=rm["quick"], plan=plan_ref, endpoint=rm["endpoint"], batch_size=rm["batch_size"], model=kept_info[0]["model"],
                   base_url=rm["base_url"], git_dirty=rm["git_dirty"], skipped=skipped, stub=stub, external=external,
                   used_missing_rss=used_missing_rss)}
    return summary, skipped


# --- output / CLI -------------------------------------------------------------


def _atomic_write_json(path, obj):
    text = json.dumps(obj, indent=2, ensure_ascii=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text); fh.flush(); os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def _print_table(modes, out_path, skipped):
    headers = ("mode", "runtime", "stage", "vus", "dur_s", "p50_ms", "p95_ms", "rps", "err_rate", "rss_mb")
    rows = [(m["mode"], m.get("runtime", ""), st["label"], str(st["vus"]), _fmt_number(st["duration_s"]), _fmt_number(st["p50_ms"]),
             _fmt_number(st["p95_ms"]), _fmt_number(st["rps"]), _fmt_number(st["error_rate"]), _fmt_number(st["peak_rss_mb"]))
            for m in modes for st in m["stages"]]
    widths = [max([len(h)] + [len(r[i]) for r in rows]) for i, h in enumerate(headers)]
    fmt = lambda cells: "  ".join(c.ljust(widths[i]) if i < 3 else c.rjust(widths[i]) for i, c in enumerate(cells)).rstrip()
    print(fmt(headers))
    for row in rows:
        print(fmt(row))
    if skipped:
        print("skipped: " + "; ".join(f"{m}: {_one_line(r)}" for m, r in skipped))
    print(f"wrote {out_path}")


def _load_schema(path):
    schema = _load_json(path)
    _need(isinstance(schema, dict), f"schema {path} is not a JSON object")
    return schema


def _run_check(args):
    schema = _load_schema(Path(args.schema) if args.schema else DEFAULT_SCHEMA)
    path = Path(args.check)
    try:
        doc = _load_json(path)
    except MergeError as exc:
        raise MergeError(f"--check: {exc}") from None
    errors = validate(doc, schema)
    if not errors:
        print("ok"); return 0
    print(f"{path}: {len(errors)} schema error{'s' if len(errors) != 1 else ''}:", file=sys.stderr)
    for err in errors:
        print(f"  - {err}", file=sys.stderr)
    return 1


def _run_merge(args):
    run_dir = Path(args.run_dir)
    schema = _load_schema(Path(args.schema) if args.schema else DEFAULT_SCHEMA)
    summary, skipped = _merge_run_dir(run_dir, allow_missing_rss=bool(args.allow_missing_rss))
    errors = validate(summary, schema)
    if errors:
        raise MergeError(f"merged summary failed schema validation ({len(errors)} error{'s' if len(errors) != 1 else ''}):\n"
                         + "\n".join(f"  - {err}" for err in errors))
    out_path = Path(args.out) if args.out else run_dir / "k6_summary.json"
    try:
        _atomic_write_json(out_path, summary)
    except OSError as exc:
        raise MergeError(f"cannot write {out_path}: {exc}") from None
    _print_table(summary["modes"], out_path, skipped)
    return 0


def build_parser():
    parser = argparse.ArgumentParser(prog="merge_k6.py", description="Merge a k6 run directory into a contract-valid k6_summary.json.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--run-dir", metavar="RUN_DIR", help="run directory written by run_benchmarks.sh")
    group.add_argument("--check", metavar="FILE", help="validate an existing k6_summary JSON file and exit")
    parser.add_argument("--out", metavar="PATH", default=None, help="output path (default: RUN_DIR/k6_summary.json)")
    parser.add_argument("--allow-missing-rss", action="store_true", help="write peak_rss_mb 0 for stage windows without RSS samples (forces illustrative)")
    parser.add_argument("--schema", metavar="PATH", default=None, help="schema path (default: contracts/schemas/k6_summary.schema.json)")
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.check is not None:
            if args.out is not None or args.allow_missing_rss:
                parser.error("--out and --allow-missing-rss cannot be used with --check")
            return _run_check(args)
        return _run_merge(args)
    except MergeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
