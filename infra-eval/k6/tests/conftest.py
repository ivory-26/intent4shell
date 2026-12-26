"""Synthetic k6 run-directory builder for merge_k6 tests.

Every number here is a synthetic test fixture, not a measurement.
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

MODES = ["pytorch_fp32", "onnx_int8", "onnx_int8_microbatch"]
K6_START_MS = 1_766_736_000_000
GIT_SHA = "0123456789abcdef0123456789abcdef01234567"
PLAN = {
    "gap_s": 3,
    "warmup": {"vus": 2, "duration_s": 10, "start_offset_s": 0},
    "stages": [
        {"label": "1x", "vus": 2, "duration_s": 30, "start_offset_s": 13},
        {"label": "10x", "vus": 20, "duration_s": 60, "start_offset_s": 46},
        {"label": "50x", "vus": 100, "duration_s": 60, "start_offset_s": 109},
    ],
}
MODE_ENV = {
    "pytorch_fp32": {"RUNTIME_MODE": "auto", "MICRO_BATCH_ENABLED": "false"},
    "onnx_int8": {"RUNTIME_MODE": "onnx_int8", "MICRO_BATCH_ENABLED": "false"},
    "onnx_int8_microbatch": {"RUNTIME_MODE": "onnx_int8", "MICRO_BATCH_ENABLED": "true"},
}
HEALTHZ = {
    "pytorch_fp32": {"runtime_mode": "auto", "active_precision": "pytorch", "micro_batching": False},
    "onnx_int8": {"runtime_mode": "onnx_int8", "active_precision": "onnx_int8", "micro_batching": False},
    "onnx_int8_microbatch": {"runtime_mode": "onnx_int8", "active_precision": "onnx_int8", "micro_batching": True},
}
# p = raw (p50, p90, p95, p99) ms; peak_kb = synthetic in-window max VmRSS.
STATS = {
    "pytorch_fp32": {
        "1x": {"p": (61.234, 94.567, 110.0, 140.126), "requests": 435, "err": 0.0, "failed": 0.0,
               "sc": {"200": 435}, "peak_kb": 430080},
        "10x": {"p": (165.556, 260.444, 310.256, 420.751), "requests": 3479, "err": 0.0002874, "failed": 0.0002874,
                "sc": {"200": 3478, "502": 1}, "peak_kb": 573031},
        "50x": {"p": (420.0, 690.111, 840.0, 1100.999), "requests": 4571, "err": 0.0, "failed": 0.0,
                "sc": {"200": 4571}, "peak_kb": 720000},
    },
    "onnx_int8": {
        "1x": {"p": (18.126, 29.333, 34.0, 46.667), "requests": 1560, "err": 0.0, "failed": 0.0,
               "sc": {"200": 1560}, "peak_kb": 430080},
        "10x": {"p": (41.0, 68.0, 82.0, 110.0), "requests": 8281, "err": 0.0, "failed": 0.0,
                "sc": {"200": 8281}, "peak_kb": 573031},
        "50x": {"p": (92.5, 165.25, 205.75, 290.5), "requests": 11279, "err": 0.0, "failed": 0.0,
                "sc": {"200": 11279}, "peak_kb": 706560},
    },
    "onnx_int8_microbatch": {
        "1x": {"p": (27.0, 36.0, 41.0, 52.0), "requests": 871, "err": 0.0, "failed": 0.0,
               "sc": {"200": 871}, "peak_kb": 440320},
        "10x": {"p": (34.0, 48.0, 59.0, 80.0), "requests": 10319, "err": 0.0, "failed": 0.0,
                "sc": {"200": 10319}, "peak_kb": 593920},
        "50x": {"p": (46.0, 72.0, 92.0, 135.0), "requests": 14521, "err": 0.0, "failed": 0.0,
                "sc": {"200": 14521}, "peak_kb": 737280},
    },
}
OUTSIDE_VMRSS_KB = 900_000
OUTSIDE_VMHWM_KB = 1_000_000


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8", newline="\n")


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def edit_json(path: Path, mutate):
    obj = read_json(path)
    mutate(obj)
    write_json(path, obj)
    return obj


def make_raw(mode, *, plan=None, script_version="k6-load-1.0.0", endpoint="route", batch_size=None,
             quick=False, thresholds_failed=None):
    plan = plan or PLAN
    stats = STATS[mode]
    stages = {}
    for ps in plan["stages"]:
        label = ps["label"]
        s = stats[label]
        p50, p90, p95, p99 = s["p"]
        stages[label] = {
            "http_req_duration_ms": {"avg": p50, "min": 0, "med": p50, "max": p99,
                                     "p50": p50, "p90": p90, "p95": p95, "p99": p99},
            "requests": s["requests"],
            "http_req_failed_rate": s["failed"],
            "error_rate": s["err"],
            "status_counts": dict(s["sc"]),
        }
    zero = {"avg": 0, "min": 0, "med": 0, "max": 0, "p50": 0, "p90": 0, "p95": 0, "p99": 0}
    return {
        "format": "intent4shell-k6-raw/1", "script_version": script_version, "run_label": mode,
        "endpoint": endpoint, "batch_size": batch_size, "model": "tuned",
        "base_url": "http://127.0.0.1:8000", "quick": quick, "plan": plan, "stages": stages,
        "warmup": {"http_req_duration_ms": dict(zero), "requests": 0, "http_req_failed_rate": 0,
                   "error_rate": 0, "status_counts": {"200": 0}},
        "thresholds_failed": list(thresholds_failed or []),
        "test_run_duration_ms": 1000.0, "k6_metrics": {},
    }


def make_rss_csv(mode, *, plan=None, start_ms=K6_START_MS):
    plan = plan or PLAN
    stages = plan["stages"]
    peak_at = {}
    for ps in stages:
        off = ps["start_offset_s"] + int(min(7, ps["duration_s"] - 1))
        peak_at[off] = STATS[mode][ps["label"]]["peak_kb"]
    first_start = stages[0]["start_offset_s"]
    last_end = max(ps["start_offset_s"] + ps["duration_s"] for ps in stages) + plan["gap_s"]
    outside = {max(0, first_start - 3), first_start - 1, last_end + 3}
    lines = ["epoch_ms,vmrss_kb,vmhwm_kb"]
    for off in range(-2, int(last_end) + 10):
        if off in outside:
            vmrss, vmhwm = OUTSIDE_VMRSS_KB, OUTSIDE_VMHWM_KB
        else:
            vmrss, vmhwm = 307_200, 307_200 + 10_240
            if off in peak_at:
                vmrss = peak_at[off]
                vmhwm = vmrss + 51_200
        lines.append(f"{start_ms + off * 1000},{vmrss},{vmhwm}")
    return "\n".join(lines) + "\n"


def build_run_dir(root: Path, *, stub=False, external=False, provenance=None, quick=False, git_dirty=False,
                  plan=None, git_sha=GIT_SHA, endpoint="route", batch_size=None) -> Path:
    plan = plan or PLAN
    if endpoint == "batch" and batch_size is None:
        batch_size = 16
    meta_batch = batch_size if endpoint == "batch" else None
    if provenance is None:
        provenance = "illustrative" if (stub or external) else "measured"
    run_dir = root / "run"
    run_dir.mkdir(parents=True, exist_ok=True)
    write_json(run_dir / "run_meta.json", {
        "format": "intent4shell-k6-run/1", "runner_version": "run-benchmarks-1.0.0",
        "started_at": "2026-12-26T10:00:00Z", "git_sha": git_sha, "git_dirty": git_dirty,
        "k6_version": "k6 v2.4.0 (commit/abc, go1.24.0, linux/amd64)", "quick": quick,
        "stub": stub, "external": external, "endpoint": endpoint, "batch_size": meta_batch,
        "provenance": provenance, "modes": list(MODES),
        "hardware": {"cpu_model": "Synthetic Test CPU", "cores": 12, "ram_gb": 31.66,
                     "os": "Windows 11 Synthetic (host); Linux containers via Docker Desktop"},
        "docker": {"server_version": "29.9.3", "ncpu": 12, "mem_total_bytes": 8136110080,
                   "operating_system": "Docker Desktop"},
        "base_url": "https://external-target.invalid" if external else "http://127.0.0.1:8000",
    })
    for mode in MODES:
        mdir = run_dir / mode
        mdir.mkdir(parents=True, exist_ok=True)
        hz = HEALTHZ[mode]
        write_json(mdir / "healthz.json", {
            "status": "ok", "runtime_mode": "stub" if stub else hz["runtime_mode"],
            "models_loaded": ["baseline", "tuned"],
            "active_precision": "stub" if stub else hz["active_precision"],
            "base_model": "distilbert/distilbert-base-uncased", "dataset": "PolyAI/banking77",
            "training_rung": 0, "commit_sha": git_sha, "artifact_sha256": "0" * 64,
            "contract_version": "1.2.0",
            "micro_batching": False if stub else hz["micro_batching"],
            "feedback_storage": "disabled", "otel_enabled": False,
        })
        write_json(mdir / "k6_raw_summary.json",
                   make_raw(mode, plan=plan, quick=quick, endpoint=endpoint, batch_size=meta_batch))
        write_json(mdir / "mode_meta.json", {
            "mode": mode, "status": "ok", "k6_exit_code": 0,
            "k6_start_epoch_ms": K6_START_MS, "k6_end_epoch_ms": K6_START_MS + 180_000,
            "compose_files": ["infra-eval/docker-compose.yml", "infra-eval/docker-compose.bench.yml"],
            "env": dict(MODE_ENV[mode]),
            "image": None if external else "intent4shell-backend-bench:local",
            "container_mem_limit_bytes": None if external else 2147483648,
            "container_nano_cpus": None if external else 0,
            "readyz_wait_s": 12.3, "error": None,
        })
        if not external:
            (mdir / "rss_samples.csv").write_text(make_rss_csv(mode, plan=plan), encoding="utf-8", newline="\n")
    return run_dir


@pytest.fixture
def k6():
    return SimpleNamespace(
        MODES=MODES, PLAN=PLAN, MODE_ENV=MODE_ENV, STATS=STATS, K6_START_MS=K6_START_MS, GIT_SHA=GIT_SHA,
        write_json=write_json, read_json=read_json, edit_json=edit_json, make_raw=make_raw,
        make_rss_csv=make_rss_csv, build_run_dir=build_run_dir)
