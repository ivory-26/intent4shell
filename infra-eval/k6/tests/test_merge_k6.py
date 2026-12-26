"""Tests for merge_k6.py using synthetic run directories (no network, no Docker)."""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

TESTS_DIR = Path(__file__).resolve().parent
REPO = TESTS_DIR.parents[2]
MERGE = REPO / "infra-eval" / "k6" / "merge_k6.py"
MOCK = REPO / "contracts" / "mocks" / "k6_summary.mock.json"
SCHEMA = REPO / "contracts" / "schemas" / "k6_summary.schema.json"
FIXTURE = TESTS_DIR / "fixtures" / "k6_raw_summary.mockserver.json"
MICROBATCH_SENTENCE = (
    "Backend micro-batcher status: the MICRO_BATCH_ENABLED flag is reported by /healthz; "
    "see docs/EVALUATION.md \u00a710 for whether batching is implemented at this commit."
)
STUB_SENTENCE = "INFERENCE_STUB deterministic stub, not model inference."


def run_merge(*args):
    return subprocess.run([sys.executable, str(MERGE), *[str(a) for a in args]],
                          capture_output=True, text=True, encoding="utf-8", errors="replace")


def merge_ok(run_dir, *extra):
    res = run_merge("--run-dir", run_dir, *extra)
    assert res.returncode == 0, f"stdout={res.stdout}\nstderr={res.stderr}"
    out_path = run_dir / "k6_summary.json"
    assert out_path.is_file()
    check = run_merge("--check", out_path)
    assert check.returncode == 0 and check.stdout.strip() == "ok", check.stderr
    return res, json.loads(out_path.read_text(encoding="utf-8"))


def mode_of(summary, mode):
    return next(m for m in summary["modes"] if m["mode"] == mode)


def stage_of(summary, mode, label):
    return next(st for st in mode_of(summary, mode)["stages"] if st["label"] == label)


def config_payload(k6, *, endpoint="route", batch_size=None, quick=False, stub=False):
    return {
        "plan": k6.PLAN, "endpoint": endpoint, "batch_size": batch_size,
        "modes_env": {m: k6.MODE_ENV[m] for m in k6.MODES},
        "script_versions": {"k6_load": "k6-load-1.0.0", "runner": "run-benchmarks-1.0.0",
                            "merge": "merge-k6-1.0.0"},
        "quick": quick, "stub": stub,
    }


def sha256_canonical(payload):
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def test_happy_path_schema_valid_and_exact_math(tmp_path, k6):
    run_dir = k6.build_run_dir(tmp_path)
    res, out = merge_ok(run_dir)
    assert "pytorch_fp32" in res.stdout and "onnx_int8_microbatch" in res.stdout and "wrote" in res.stdout
    assert not list(run_dir.glob("*.tmp")) and not list(run_dir.glob(".*.tmp"))
    assert out["schema_version"] == out["contract_version"] == "1.2.0"
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z", out["generated_at"])
    assert out["git_sha"] == k6.GIT_SHA and out["seed"] == 0 and out["provenance"] == "measured"
    assert out["split"]["name"] == "local_compose_benchmark"
    assert out["split"]["role"] == "benchmark" and out["split"]["n"] == 9
    assert set(out["hardware"]) == {"cpu_model", "cores", "ram_gb", "os"}
    assert out["hardware"]["cores"] == 12 and out["hardware"]["ram_gb"] == 31.7
    assert out["config"] == {"commit_sha": k6.GIT_SHA, "feedback_storage": "disabled",
                             "obs_off": True, "script_version": "k6-load-1.0.0+merge-k6-1.0.0"}
    assert out["config_sha256"] == sha256_canonical(config_payload(k6))
    assert "capacity" not in out
    assert [m["mode"] for m in out["modes"]] == k6.MODES
    assert [m["runtime"] for m in out["modes"]] == ["pytorch", "onnx_int8", "onnx_int8"]

    st = stage_of(out, "pytorch_fp32", "1x")
    assert {k: st[k] for k in ("label", "vus", "duration_s", "warmup_excluded", "requests")} == {
        "label": "1x", "vus": 2, "duration_s": 30, "warmup_excluded": True, "requests": 435}
    assert (st["p50_ms"], st["p90_ms"], st["p95_ms"], st["p99_ms"]) == (61.23, 94.57, 110.0, 140.13)
    assert st["rps"] == 14.5 and st["error_rate"] == 0.0 and st["http_req_failed"] == 0.0
    assert st["status_counts"] == {"200": 435} and st["peak_rss_mb"] == 420.0
    st = stage_of(out, "pytorch_fp32", "10x")
    assert (st["p50_ms"], st["p90_ms"], st["p95_ms"], st["p99_ms"]) == (165.56, 260.44, 310.26, 420.75)
    assert st["rps"] == 57.983 and st["error_rate"] == 0.000287 and st["http_req_failed"] == 0.000287
    assert st["status_counts"] == {"200": 3478, "502": 1} and st["peak_rss_mb"] == 559.6
    st = stage_of(out, "pytorch_fp32", "50x")
    assert (st["p50_ms"], st["p90_ms"], st["p95_ms"], st["p99_ms"]) == (420.0, 690.11, 840.0, 1101.0)
    assert st["rps"] == 76.183 and st["peak_rss_mb"] == 703.1
    assert stage_of(out, "onnx_int8", "1x")["rps"] == 52.0
    assert stage_of(out, "onnx_int8", "10x")["rps"] == 138.017
    assert stage_of(out, "onnx_int8", "50x")["rps"] == 187.983
    assert stage_of(out, "onnx_int8", "50x")["peak_rss_mb"] == 690.0
    assert stage_of(out, "onnx_int8_microbatch", "1x")["rps"] == 29.033
    assert stage_of(out, "onnx_int8_microbatch", "10x")["rps"] == 171.983
    assert stage_of(out, "onnx_int8_microbatch", "50x")["rps"] == 242.017
    assert stage_of(out, "onnx_int8_microbatch", "1x")["peak_rss_mb"] == 430.0

    notes = mode_of(out, "pytorch_fp32")["notes"]
    for frag in ("endpoint POST /v1/route (batch size n/a)", "k6 status ok, exit code 0",
                 "healthz runtime_mode=auto, active_precision=pytorch, micro_batching=false",
                 "container mem limit 2.0 GiB (2147483648 bytes)", "nano_cpus 0 (no CPU quota)",
                 "readyz_wait_s 12.3", "thresholds_failed: none", "VmHWM peak (whole mode) 976.6 MB"):
        assert frag in notes, frag
    micro_notes = mode_of(out, "onnx_int8_microbatch")["notes"]
    assert "micro_batching=true" in micro_notes and MICROBATCH_SENTENCE in micro_notes
    assert MICROBATCH_SENTENCE not in notes and MICROBATCH_SENTENCE not in mode_of(out, "onnx_int8")["notes"]
    assert STUB_SENTENCE not in notes

    env = out["environment_notes"]
    assert "\n" not in env
    for frag in ("Provenance 'measured'", "values were measured", "Docker VM: ncpu=12, mem_total=8136110080 bytes (7.6 GiB)",
                 "Hardware: host cpu_model=Synthetic Test CPU, cores=12, ram_gb=31.7", "k6 version: k6 v2.4.0",
                 "quick=false (full schedule)", "1x (2 VUs, 30 s), 10x (20 VUs, 60 s), 50x (100 VUs, 60 s)",
                 "warm-up excluded from percentiles", "closed-loop VUs with no think time", "git_dirty=false",
                 "Skipped modes: none", "peak_rss_mb = max VmRSS of container PID 1 sampled ~1 s"):
        assert frag in env, frag

    data = (run_dir / "k6_summary.json").read_bytes()
    assert b"\r" not in data and data.endswith(b"\n") and not data.endswith(b"\n\n")
    assert "\u00a710".encode("utf-8") in data
    text = data.decode("utf-8")
    assert text == json.dumps(out, indent=2, ensure_ascii=False) + "\n"


def test_skip_failed_mode_and_note(tmp_path, k6):
    run_dir = k6.build_run_dir(tmp_path)
    k6.edit_json(run_dir / "onnx_int8" / "mode_meta.json",
                 lambda m: m.update({"status": "failed", "k6_exit_code": 1, "error": "readiness timeout after 240s"}))
    res, out = merge_ok(run_dir)
    assert [m["mode"] for m in out["modes"]] == ["pytorch_fp32", "onnx_int8_microbatch"]
    assert out["split"]["n"] == 6
    assert "Skipped modes: onnx_int8 (status failed (k6 exit code 1; readiness timeout after 240s))" in out["environment_notes"]
    assert "skipped: onnx_int8" in res.stdout
    # A failed mode that never started k6 has null numeric fields and must still be skipped cleanly.
    run2 = k6.build_run_dir(tmp_path / "b")
    k6.edit_json(run2 / "pytorch_fp32" / "mode_meta.json",
                 lambda m: m.update({"status": "failed", "k6_exit_code": None, "k6_start_epoch_ms": None, "error": None}))
    _, out2 = merge_ok(run2)
    assert "Skipped modes: pytorch_fp32 (status failed)." in out2["environment_notes"]
    assert [m["mode"] for m in out2["modes"]] == ["onnx_int8", "onnx_int8_microbatch"]


def test_skip_missing_raw_and_mode_meta(tmp_path, k6):
    run_dir = k6.build_run_dir(tmp_path)
    (run_dir / "onnx_int8" / "k6_raw_summary.json").unlink()
    _, out = merge_ok(run_dir)
    assert [m["mode"] for m in out["modes"]] == ["pytorch_fp32", "onnx_int8_microbatch"]
    assert "onnx_int8 (k6 raw summary missing)" in out["environment_notes"]
    run2 = k6.build_run_dir(tmp_path / "b")
    (run2 / "onnx_int8_microbatch" / "mode_meta.json").unlink()
    _, out2 = merge_ok(run2)
    assert [m["mode"] for m in out2["modes"]] == ["pytorch_fp32", "onnx_int8"]
    assert "onnx_int8_microbatch (mode_meta.json missing)" in out2["environment_notes"]


def test_all_modes_skipped_exit_1(tmp_path, k6):
    run_dir = k6.build_run_dir(tmp_path)
    (run_dir / "pytorch_fp32" / "k6_raw_summary.json").write_text("{not json", encoding="utf-8", newline="\n")
    (run_dir / "onnx_int8" / "k6_raw_summary.json").unlink()
    k6.edit_json(run_dir / "onnx_int8_microbatch" / "k6_raw_summary.json", lambda r: r.update({"format": "other/1"}))
    res = run_merge("--run-dir", run_dir)
    assert res.returncode == 1
    assert "no usable modes" in res.stderr
    assert "pytorch_fp32" in res.stderr and "onnx_int8" in res.stderr and "onnx_int8_microbatch" in res.stderr
    assert "k6 raw summary invalid" in res.stderr and "k6 raw summary missing" in res.stderr and "other/1" in res.stderr
    assert not (run_dir / "k6_summary.json").exists()


def test_all_modes_failed_exit_1(tmp_path, k6):
    run_dir = k6.build_run_dir(tmp_path)
    for mode in k6.MODES:
        k6.edit_json(run_dir / mode / "mode_meta.json",
                     lambda m: m.update({"status": "failed", "k6_exit_code": 1, "error": "boom"}))
    res = run_merge("--run-dir", run_dir)
    assert res.returncode == 1 and "no usable modes" in res.stderr and "pytorch_fp32" in res.stderr
    assert not (run_dir / "k6_summary.json").exists()


def test_missing_rss_exit_1_and_allow_flag(tmp_path, k6):
    run_dir = k6.build_run_dir(tmp_path)
    (run_dir / "onnx_int8" / "rss_samples.csv").unlink()
    res = run_merge("--run-dir", run_dir)
    assert res.returncode == 1
    assert "onnx_int8" in res.stderr and "rss_samples.csv" in res.stderr and "1x" in res.stderr
    assert not (run_dir / "k6_summary.json").exists()
    _, out = merge_ok(run_dir, "--allow-missing-rss")
    assert out["provenance"] == "illustrative"
    assert all(st["peak_rss_mb"] == 0 for st in mode_of(out, "onnx_int8")["stages"])
    assert stage_of(out, "pytorch_fp32", "1x")["peak_rss_mb"] == 420.0
    notes = mode_of(out, "onnx_int8")["notes"]
    assert "--allow-missing-rss" in notes and "stage 1x, 10x, 50x peak_rss_mb set to 0" in notes
    assert "VmHWM peak (whole mode) n/a" in notes
    env = out["environment_notes"]
    assert "forced to 'illustrative' because --allow-missing-rss" in env
    assert "WARNING: --allow-missing-rss" in env
    # A header-only CSV behaves like no samples.
    run2 = k6.build_run_dir(tmp_path / "b")
    (run2 / "pytorch_fp32" / "rss_samples.csv").write_text("epoch_ms,vmrss_kb,vmhwm_kb\n", encoding="utf-8", newline="\n")
    res2 = run_merge("--run-dir", run2)
    assert res2.returncode == 1 and "rss_samples.csv has no data rows" in res2.stderr
    _, out2 = merge_ok(run2, "--allow-missing-rss")
    assert all(st["peak_rss_mb"] == 0 for st in mode_of(out2, "pytorch_fp32")["stages"])
    assert out2["provenance"] == "illustrative"


def test_rss_window_bounds_are_inclusive(tmp_path, k6):
    s = k6.K6_START_MS
    rows = [(s + 12_999, 700_000, 700_000), (s + 13_000, 400_000, 400_000), (s + 46_000, 600_000, 600_000),
            (s + 109_000, 500_000, 500_000), (s + 172_000, 450_000, 450_000), (s + 172_001, 900_000, 900_000)]
    csv_text = "epoch_ms,vmrss_kb,vmhwm_kb\n" + "".join(f"{e},{r},{h}\n" for e, r, h in rows)
    run_dir = k6.build_run_dir(tmp_path)
    (run_dir / "onnx_int8" / "rss_samples.csv").write_text(csv_text, encoding="utf-8", newline="\n")
    _, out = merge_ok(run_dir)
    assert stage_of(out, "onnx_int8", "1x")["peak_rss_mb"] == 585.9
    assert stage_of(out, "onnx_int8", "10x")["peak_rss_mb"] == 585.9
    assert stage_of(out, "onnx_int8", "50x")["peak_rss_mb"] == 488.3
    assert "VmHWM peak (whole mode) 878.9 MB" in mode_of(out, "onnx_int8")["notes"]
    assert stage_of(out, "pytorch_fp32", "1x")["peak_rss_mb"] == 420.0
    # Samples strictly outside every window do not satisfy a stage.
    run2 = k6.build_run_dir(tmp_path / "b")
    outside_only = f"epoch_ms,vmrss_kb,vmhwm_kb\n{s + 12_999},700000,700000\n{s + 172_001},900000,900000\n"
    (run2 / "pytorch_fp32" / "rss_samples.csv").write_text(outside_only, encoding="utf-8", newline="\n")
    res = run_merge("--run-dir", run2)
    assert res.returncode == 1 and "pytorch_fp32" in res.stderr and "1x stage window" in res.stderr


@pytest.mark.parametrize("case,needle", [
    ("p95_null", "p95"), ("p50_negative", "negative"), ("error_rate_missing", "error_rate"),
    ("error_rate_negative", "negative"), ("requests_negative", "requests"),
    ("status_counts_null", "status_counts"), ("status_counts_negative", "status_counts"),
    ("stage_missing", "stages.50x"), ("duration_zero", "duration_s"),
])
def test_bad_stage_stats_exit_1(tmp_path, k6, case, needle):
    run_dir = k6.build_run_dir(tmp_path)

    def mutate(raw):
        first = raw["stages"]["1x"]
        if case == "p95_null":
            first["http_req_duration_ms"]["p95"] = None
        elif case == "p50_negative":
            raw["stages"]["10x"]["http_req_duration_ms"]["p50"] = -1.0
        elif case == "error_rate_missing":
            del first["error_rate"]
        elif case == "error_rate_negative":
            first["error_rate"] = -0.01
        elif case == "requests_negative":
            first["requests"] = -5
        elif case == "status_counts_null":
            first["status_counts"] = None
        elif case == "status_counts_negative":
            first["status_counts"]["200"] = -1
        elif case == "stage_missing":
            del raw["stages"]["50x"]
        elif case == "duration_zero":
            raw["plan"]["stages"][0]["duration_s"] = 0

    k6.edit_json(run_dir / "pytorch_fp32" / "k6_raw_summary.json", mutate)
    res = run_merge("--run-dir", run_dir)
    assert res.returncode == 1 and needle in res.stderr and "pytorch_fp32" in res.stderr
    assert not (run_dir / "k6_summary.json").exists()


def test_error_rate_above_one_is_rejected(tmp_path, k6):
    run_dir = k6.build_run_dir(tmp_path)
    k6.edit_json(run_dir / "onnx_int8" / "k6_raw_summary.json",
                 lambda raw: raw["stages"]["1x"].__setitem__("http_req_failed_rate", 1.25))
    res = run_merge("--run-dir", str(run_dir))
    assert res.returncode == 1 and "above 1" in res.stderr


def test_quick_run_forces_illustrative(tmp_path, k6):
    run_dir = k6.build_run_dir(tmp_path, provenance="measured", quick=True)
    _, out = merge_ok(run_dir)
    assert out["provenance"] == "illustrative"
    assert "quick smoke schedule (--quick)" in out["environment_notes"]

def test_stub_run_provenance_split_and_notes(tmp_path, k6):
    run_dir = k6.build_run_dir(tmp_path / "a", stub=True)
    _, out = merge_ok(run_dir)
    assert out["provenance"] == "illustrative" and out["split"]["name"] == "local_stub_smoke"
    for mode in out["modes"]:
        assert STUB_SENTENCE in mode["notes"]
        assert "runtime_mode=stub, active_precision=stub" in mode["notes"]
    assert "WARNING: stub run" in out["environment_notes"] and "INFERENCE_STUB" in out["environment_notes"]
    run2 = k6.build_run_dir(tmp_path / "b", stub=True, provenance="measured")
    _, out2 = merge_ok(run2)
    assert out2["provenance"] == "illustrative"
    assert "forced to 'illustrative' because stub run (INFERENCE_STUB)" in out2["environment_notes"]


def test_external_run_forced_illustrative(tmp_path, k6):
    run_dir = k6.build_run_dir(tmp_path, external=True)
    res = run_merge("--run-dir", run_dir)
    assert res.returncode == 1 and "rss_samples.csv missing" in res.stderr
    _, out = merge_ok(run_dir, "--allow-missing-rss")
    assert out["provenance"] == "illustrative" and out["split"]["name"] == "external_target"
    notes = out["modes"][0]["notes"]
    assert "container mem limit n/a (not recorded)" in notes and "nano_cpus n/a (not recorded)" in notes
    env = out["environment_notes"]
    assert "forced to 'illustrative' because external target run" in env
    assert "WARNING: external target run against https://external-target.invalid" in env
    assert "base_url https://external-target.invalid" in env


def test_health_gate_feedback_storage_sqlite_exit_1(tmp_path, k6):
    run_dir = k6.build_run_dir(tmp_path)
    k6.edit_json(run_dir / "onnx_int8" / "healthz.json", lambda h: h.update({"feedback_storage": "sqlite"}))
    res = run_merge("--run-dir", run_dir)
    assert res.returncode == 1
    assert "health gate failed" in res.stderr and "feedback_storage" in res.stderr and "sqlite" in res.stderr
    assert not (run_dir / "k6_summary.json").exists()


def test_health_gate_otel_enabled_true_exit_1(tmp_path, k6):
    run_dir = k6.build_run_dir(tmp_path)
    k6.edit_json(run_dir / "pytorch_fp32" / "healthz.json", lambda h: h.update({"otel_enabled": True}))
    res = run_merge("--run-dir", run_dir)
    assert res.returncode == 1
    assert "health gate failed" in res.stderr and "otel_enabled" in res.stderr and "True" in res.stderr
    assert not (run_dir / "k6_summary.json").exists()


def test_thresholds_failed_and_cloud_failed_modes_kept_with_notes(tmp_path, k6):
    run_dir = k6.build_run_dir(tmp_path)
    k6.edit_json(run_dir / "pytorch_fp32" / "mode_meta.json",
                 lambda m: m.update({"status": "thresholds_failed", "k6_exit_code": 99}))
    k6.edit_json(run_dir / "pytorch_fp32" / "k6_raw_summary.json",
                 lambda r: r.update({"thresholds_failed": ["http_req_duration{stage:50x}", "checks"]}))
    k6.edit_json(run_dir / "onnx_int8" / "mode_meta.json",
                 lambda m: m.update({"status": "cloud_failed", "k6_exit_code": 97}))
    _, out = merge_ok(run_dir)
    assert [m["mode"] for m in out["modes"]] == k6.MODES
    n1 = mode_of(out, "pytorch_fp32")["notes"]
    assert "k6 status thresholds_failed, exit code 99" in n1
    assert "thresholds_failed: http_req_duration{stage:50x}, checks" in n1
    n2 = mode_of(out, "onnx_int8")["notes"]
    assert "k6 status cloud_failed, exit code 97" in n2 and "thresholds_failed: none" in n2


def test_check_contract_mock_passes():
    res = run_merge("--check", MOCK)
    assert res.returncode == 0 and res.stdout.strip() == "ok" and res.stderr == ""


def test_check_corrupted_copy_and_bad_files_fail(tmp_path, k6):
    bad = k6.read_json(MOCK)
    bad["schema_version"] = "0.0.0"
    del bad["environment_notes"]
    bad_path = tmp_path / "bad.json"
    k6.write_json(bad_path, bad)
    res = run_merge("--check", bad_path)
    assert res.returncode == 1 and "ok" not in res.stdout.split()
    assert "schema_version" in res.stderr and "environment_notes" in res.stderr
    junk = tmp_path / "junk.json"
    junk.write_text("{nope", encoding="utf-8", newline="\n")
    assert run_merge("--check", junk).returncode == 1
    assert run_merge("--check", tmp_path / "missing.json").returncode == 1


def test_custom_out_path_and_lf_output(tmp_path, k6):
    run_dir = k6.build_run_dir(tmp_path)
    out_path = tmp_path / "nested" / "dir" / "summary.json"
    res = run_merge("--run-dir", run_dir, "--out", out_path)
    assert res.returncode == 0 and out_path.is_file() and not (run_dir / "k6_summary.json").exists()
    data = out_path.read_bytes()
    assert b"\r" not in data and data.endswith(b"\n") and not data.endswith(b"\n\n")
    assert "\u00a710".encode("utf-8") in data
    text = data.decode("utf-8")
    assert text == json.dumps(json.loads(text), indent=2, ensure_ascii=False) + "\n"


def test_cli_usage_errors_exit_2(tmp_path, k6):
    run_dir = k6.build_run_dir(tmp_path)
    cases = ([], ["--out", tmp_path / "x.json"], ["--check", MOCK, "--out", tmp_path / "x.json"],
             ["--check", MOCK, "--allow-missing-rss"], ["--bogus"], ["--run-dir"])
    for args in cases:
        assert run_merge(*args).returncode == 2, args
    res = run_merge("--run-dir", tmp_path / "missing-run")
    assert res.returncode == 1 and "does not exist" in res.stderr


@pytest.mark.parametrize("case,needle", [
    ("format", "format is"), ("git_sha_upper", "git_sha must be"), ("git_sha_short", "git_sha must be"),
    ("hardware_missing", "hardware"), ("modes_empty", "modes must be"), ("mode_unknown", "not a supported mode"),
    ("endpoint_bad", "endpoint is"), ("batch_size_missing", "batch_size"), ("provenance_bad", "provenance is"),
])
def test_bad_run_meta_exit_1(tmp_path, k6, case, needle):
    run_dir = k6.build_run_dir(tmp_path)

    def mutate(meta):
        if case == "format":
            meta["format"] = "wrong/1"
        elif case == "git_sha_upper":
            meta["git_sha"] = "ABCDEF0123456789"
        elif case == "git_sha_short":
            meta["git_sha"] = "abc123"
        elif case == "hardware_missing":
            del meta["hardware"]
        elif case == "modes_empty":
            meta["modes"] = []
        elif case == "mode_unknown":
            meta["modes"] = ["gpu_mode"]
        elif case == "endpoint_bad":
            meta["endpoint"] = "foo"
        elif case == "batch_size_missing":
            meta["endpoint"], meta["batch_size"] = "batch", None
        elif case == "provenance_bad":
            meta["provenance"] = "rumour"

    k6.edit_json(run_dir / "run_meta.json", mutate)
    res = run_merge("--run-dir", run_dir)
    assert res.returncode == 1 and needle in res.stderr
    assert not (run_dir / "k6_summary.json").exists()


def test_raw_vs_run_meta_mismatch_and_plan_mismatch_exit_1(tmp_path, k6):
    run_a = k6.build_run_dir(tmp_path / "a")
    k6.edit_json(run_a / "pytorch_fp32" / "k6_raw_summary.json", lambda r: r.update({"endpoint": "batch"}))
    res_a = run_merge("--run-dir", run_a)
    assert res_a.returncode == 1 and "endpoint" in res_a.stderr and "batch" in res_a.stderr
    run_b = k6.build_run_dir(tmp_path / "b")
    k6.edit_json(run_b / "onnx_int8" / "k6_raw_summary.json",
                 lambda r: r["plan"]["stages"][0].update({"duration_s": 31}))
    res_b = run_merge("--run-dir", run_b)
    assert res_b.returncode == 1 and "plan differs" in res_b.stderr


def test_custom_schema_path_is_honored(tmp_path, k6):
    schema = k6.read_json(SCHEMA)
    schema["properties"]["schema_version"]["const"] = "9.9.9"
    schema_path = tmp_path / "schema.json"
    k6.write_json(schema_path, schema)
    run_dir = k6.build_run_dir(tmp_path)
    res = run_merge("--run-dir", run_dir, "--schema", schema_path)
    assert res.returncode == 1 and "schema validation" in res.stderr and "schema_version" in res.stderr
    assert not (run_dir / "k6_summary.json").exists()
    res2 = run_merge("--check", MOCK, "--schema", schema_path)
    assert res2.returncode == 1 and "schema_version" in res2.stderr
    res3 = run_merge("--check", MOCK, "--schema", tmp_path / "missing-schema.json")
    assert res3.returncode == 1 and "not found" in res3.stderr


def test_batch_endpoint_notes_and_config_hash(tmp_path, k6):
    run_dir = k6.build_run_dir(tmp_path, endpoint="batch", batch_size=16)
    _, out = merge_ok(run_dir)
    assert "endpoint POST /v1/route/batch (batch size 16)" in out["modes"][0]["notes"]
    assert "endpoint POST /v1/route/batch (batch size 16)" in out["environment_notes"]
    payload = config_payload(k6, endpoint="batch", batch_size=16)
    assert out["config_sha256"] == sha256_canonical(payload)


@pytest.mark.skipif(not FIXTURE.is_file(), reason="mockserver k6 fixture not present")
def test_mockserver_fixture_maps_real_k6_output(tmp_path, k6):
    fixture = k6.read_json(FIXTURE)
    assert fixture["_fixture"] == "k6 v2.4.0 output against a local mock HTTP server; synthetic, not a measurement"
    assert fixture["format"] == "intent4shell-k6-raw/1"
    run_dir = k6.build_run_dir(tmp_path, provenance="illustrative", quick=fixture["quick"], plan=fixture["plan"])
    for mode in k6.MODES:
        k6.write_json(run_dir / mode / "k6_raw_summary.json", fixture)
    _, out = merge_ok(run_dir)
    assert out["provenance"] == "illustrative"
    assert out["config"]["script_version"] == fixture["script_version"] + "+merge-k6-1.0.0"
    raw_1x = fixture["stages"]["1x"]
    st = stage_of(out, "onnx_int8", "1x")
    assert st["requests"] == raw_1x["requests"] == 4241
    assert st["rps"] == round(4241 / 3, 3) == 1413.667
    assert st["p95_ms"] == round(raw_1x["http_req_duration_ms"]["p95"], 2) == 1.83
    assert st["p99_ms"] == round(raw_1x["http_req_duration_ms"]["p99"], 2)
    assert st["status_counts"] == raw_1x["status_counts"] == {"200": 4241}
    assert [s["label"] for s in mode_of(out, "onnx_int8")["stages"]] == ["1x", "10x", "50x"]
    assert "quick=true (reduced quick smoke schedule)" in out["environment_notes"]
    assert stage_of(out, "pytorch_fp32", "50x")["peak_rss_mb"] == 703.1
