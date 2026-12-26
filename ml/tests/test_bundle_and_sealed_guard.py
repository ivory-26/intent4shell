"""Offline tests for root artifact manifest verifier and sealed-test guard (Issue #6)."""

from __future__ import annotations

import json
import sys
import threading
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.src import bundle_manifest as bm  # noqa: E402
from ml.src import illustrative_e2e as ie2e  # noqa: E402
from ml.src import sealed_test_guard as stg  # noqa: E402


def test_illustrative_e2e_bundle_and_root_manifest_negatives(tmp_path: Path) -> None:
    out = tmp_path / "bundle"
    summary = ie2e.run_illustrative_e2e_bundle(out_dir=out, contract_root=ROOT / "contracts")
    assert summary["provenance"] == "illustrative" and summary["test_eval_count"] == 0
    mp = out / "MANIFEST.sha256"
    ver = bm.verify_root_artifact_manifest(mp, out, expected_models=("baseline", "tuned"))
    assert ver["verified_entries"] == summary["manifest_verified"]

    # Local pytorch_ref is excluded and ignored cleanly.
    (out / "pytorch_ref").mkdir()
    (out / "pytorch_ref" / "ignore.bin").write_bytes(b"local-only")
    assert bm.verify_root_artifact_manifest(mp, out)["verified_entries"] == ver["verified_entries"]

    # Unexpected extra deployable file rejected.
    rogue = out / "reports" / "rogue.json"
    rogue.write_text("{}", encoding="utf-8")
    with pytest.raises(bm.RootManifestError, match="Unexpected deployable"):
        bm.verify_root_artifact_manifest(mp, out)
    rogue.unlink()

    # Tampered file rejected.
    pol = out / "policy" / "routing_policy.tuned.json"
    orig_pol = pol.read_bytes()
    pol.write_bytes(orig_pol + b" ")
    with pytest.raises(bm.RootManifestError, match="SHA mismatch"):
        bm.verify_root_artifact_manifest(mp, out)
    pol.write_bytes(orig_pol)

    # Self-entry in manifest rejected.
    orig_man = mp.read_text(encoding="utf-8")
    mp.write_text("0" * 64 + "  MANIFEST.sha256\n" + orig_man, encoding="utf-8")
    with pytest.raises(bm.RootManifestError, match="self-entry"):
        bm.verify_root_artifact_manifest(mp, out)
    mp.write_text(orig_man, encoding="utf-8")

    # Calibration source mismatch rejected.
    am_p = out / "models" / "tuned" / "active_model.json"
    orig_am = am_p.read_text(encoding="utf-8")
    am_bad = json.loads(orig_am)
    am_bad["calibration_source"] = "routing_policy.baseline.json"
    am_p.write_text(json.dumps(am_bad), encoding="utf-8")
    with pytest.raises(bm.RootManifestError, match="calibration_source"):
        bm.verify_root_artifact_manifest(mp, out)
    am_p.write_text(orig_am, encoding="utf-8")

    # Symlink check (runs on Linux CI; skips honestly on Windows without privilege).
    link = out / "reports" / "alias.json"
    try:
        link.symlink_to(out / "reports" / "eval_summary.json")
    except (OSError, NotImplementedError):
        pytest.skip("OS requires symlink permission. Run this case on Linux CI.")
    with pytest.raises(bm.RootManifestError, match="symlink"):
        bm.verify_root_artifact_manifest(mp, out)


def test_sealed_test_guard_single_pass_concurrency_crash_and_regen(tmp_path: Path) -> None:
    freeze = "f" * 64
    split_sha = "1" * 64
    auth = {
        "status": "authorized",
        "purpose": "single_post_freeze_test_pass",
        "release_captain": "captain-synth",
        "freeze_sha256": freeze,
        "split_manifest_sha256": split_sha,
        "models": ["baseline", "tuned"],
        "model_digests": {"baseline": "a" * 64, "tuned": "b" * 64},
        "policy_digests": {"baseline": "c" * 64, "tuned": "d" * 64},
        "shared_authority_confirmed": True,
    }

    # Missing/wrong auth denied BEFORE reader executes.
    calls = {"n": 0}

    def _reader() -> dict:
        calls["n"] += 1
        return {
            "split": "test",
            "split_manifest_sha256": split_sha,
            "freeze_sha256": freeze,
            "models": {"baseline": {"acc": 0.7}, "tuned": {"acc": 0.8}},
            "model_digests": auth["model_digests"],
            "policy_digests": auth["policy_digests"],
            "paired_ids_sha256": "e" * 64,
        }

    for bad_auth in (
        None,
        {**auth, "status": "pending"},
        {**auth, "purpose": "checkpoint_identity_approval"},
        {**auth, "freeze_sha256": "0" * 64},
        {**auth, "models": ["tuned"]},
        {**auth, "shared_authority_confirmed": False},
    ):
        with pytest.raises(stg.SealedTestGuardError):
            stg.execute_single_sealed_test_pass(
                state_path=tmp_path / "denied.json",
                results_path=tmp_path / "denied_res.json",
                authorization=bad_auth,
                expected_freeze_sha256=freeze,
                reader_fn=_reader,
                allow_local_test_only=True,
            )
    assert calls["n"] == 0

    # Concurrent invocation allows AT MOST ONE reader execution!
    state_ok = tmp_path / "once.json"
    res_ok = tmp_path / "once_res.json"
    barrier = threading.Barrier(2)
    outcomes: list[str] = []
    lock = threading.Lock()

    def _worker() -> None:
        barrier.wait()
        try:
            stg.execute_single_sealed_test_pass(
                state_path=state_ok,
                results_path=res_ok,
                authorization=auth,
                expected_freeze_sha256=freeze,
                reader_fn=_reader,
                allow_local_test_only=True,
            )
            with lock:
                outcomes.append("ok")
        except stg.SealedTestGuardError:
            with lock:
                outcomes.append("denied")

    t1, t2 = threading.Thread(target=_worker), threading.Thread(target=_worker)
    t1.start()
    t2.start()
    t1.join()
    t2.join()
    assert sorted(outcomes) == ["denied", "ok"]
    assert calls["n"] == 1

    # Regeneration from saved results works with ZERO second reader call!
    regen = stg.regenerate_from_saved_results(
        state_path=state_ok,
        saved_results_path=res_ok,
        expected_freeze_sha256=freeze,
        build_report_fn=lambda s: {"regenerated": True, **s},
    )
    assert regen["regenerated"] is True and calls["n"] == 1

    # Crash after reservation locks state at failed_uncertain_partial (no auto-reset!).
    state_crash = tmp_path / "crash.json"
    res_crash = tmp_path / "crash_res.json"

    def _boom() -> dict:
        raise RuntimeError("simulated crash")

    with pytest.raises(stg.SealedTestGuardError, match="failed_uncertain_partial"):
        stg.execute_single_sealed_test_pass(
            state_path=state_crash,
            results_path=res_crash,
            authorization=auth,
            expected_freeze_sha256=freeze,
            reader_fn=_boom,
            allow_local_test_only=True,
        )
    assert (
        json.loads(state_crash.read_text(encoding="utf-8"))["status"] == "failed_uncertain_partial"
    )
    with pytest.raises(stg.SealedTestGuardError, match="already exists"):
        stg.execute_single_sealed_test_pass(
            state_path=state_crash,
            results_path=res_crash,
            authorization=auth,
            expected_freeze_sha256=freeze,
            reader_fn=_reader,
            allow_local_test_only=True,
        )
    assert calls["n"] == 1
