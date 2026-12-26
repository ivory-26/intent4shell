"""Tests for scripts/release/sealed_test_reservation.py (Issue #25)."""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from conftest import REPO, TAG, git

SCRIPT_DIR = Path(__file__).resolve().parents[1]
SCRIPT = SCRIPT_DIR / "sealed_test_reservation.py"
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from sealed_test_reservation import (  # noqa: E402
    GitTagReservationBackend,
    ReservationAlreadyClaimed,
    ReservationError,
)

FREEZE, SPLIT, MANIFEST = "1" * 64, "2" * 64, "3" * 64
MODEL = {"baseline": "4" * 64, "tuned": "5" * 64}
POLICY = {"baseline": "6" * 64, "tuned": "7" * 64}
DIGESTS = {"results_sha256": "8" * 64, "paired_ids_sha256": "9" * 64, "labels_sha256": "a" * 64,
           "logits_baseline_sha256": "b" * 64, "logits_tuned_sha256": "c" * 64}
PREFIX = f"refs/tags/sealed-test/{TAG}/"
FAKE_GH = '''\
import json, os, sys
from pathlib import Path
log = os.environ.get("FAKE_GH_LOG")
if log:
    with open(log, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(sys.argv[1:]) + "\\n")
state = json.loads(Path(os.environ["FAKE_GH_STATE"]).read_text(encoding="utf-8"))
if sys.argv[1:2] == ["api"] and sys.argv[2].endswith("/issues/25/comments"):
    if state.get("fail"):
        print("fake_gh: api failure", file=sys.stderr)
        sys.exit(1)
    print(json.dumps(state.get("comments", [])))
    sys.exit(0)
print("fake_gh: unsupported " + " ".join(sys.argv[1:]), file=sys.stderr)
sys.exit(1)
'''


def _setup_gh(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, str]:
    fake, state, log = tmp_path / "fake_gh.py", tmp_path / "gh_state.json", tmp_path / "gh_log.jsonl"
    fake.write_text(FAKE_GH, encoding="utf-8")
    state.write_text(json.dumps({"comments": []}), encoding="utf-8")
    if sys.platform == "win32":
        wrapper = tmp_path / "fake_gh.cmd"
        wrapper.write_text(f'@echo off\r\n"{sys.executable}" "{fake}" %*\r\n', encoding="utf-8")
    else:
        wrapper = tmp_path / "fake_gh.sh"
        wrapper.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{fake}" "$@"\n', encoding="utf-8", newline="\n")
        wrapper.chmod(0o755)
    gh = {"gh": wrapper.as_posix(), "state": state.as_posix(), "log": log.as_posix()}
    monkeypatch.setenv("GH", gh["gh"])
    monkeypatch.setenv("FAKE_GH_STATE", gh["state"])
    monkeypatch.setenv("FAKE_GH_LOG", gh["log"])
    monkeypatch.delenv("GIT", raising=False)
    monkeypatch.delenv("RELEASE_CAPTAIN_LOGIN", raising=False)
    return gh


def _freeze(work: Path) -> None:
    git(work, "tag", "-a", TAG, "-m", f"release {TAG}")
    git(work, "push", "origin", f"refs/tags/{TAG}")


@pytest.fixture
def res(git_repo: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict:
    gh = _setup_gh(tmp_path, monkeypatch)
    _freeze(git_repo["work"])
    return {"work": git_repo["work"], "origin": git_repo["origin"], "head": git_repo["head"], "gh": gh, "tmp": tmp_path}


def _clone(origin: Path, dest: Path) -> Path:
    subprocess.run(["git", "clone", "--quiet", origin.as_posix(), str(dest)], check=True, capture_output=True)
    for key, value in (("user.email", "runner-b@example.invalid"), ("user.name", "Runner B"), ("tag.gpgsign", "false")):
        git(dest, "config", key, value)
    return dest


def _backend(work: Path, **over) -> GitTagReservationBackend:
    opts = {"remote": "origin", "freeze_tag": TAG, "executor": "runner-a", "manifest_sha256": MANIFEST}
    opts.update(over)
    return GitTagReservationBackend(work, **opts)


def _meta(**over) -> dict:
    meta = {"freeze_sha256": FREEZE, "split_manifest_sha256": SPLIT, "model_digests": dict(MODEL), "policy_digests": dict(POLICY)}
    meta.update(over)
    return meta


def _receipt(**over) -> dict:
    rcpt = {"status": "completed", "split": "test", "test_eval_count": 1, "freeze_sha256": FREEZE,
            "split_manifest_sha256": SPLIT, "model_digests": dict(MODEL), "policy_digests": dict(POLICY),
            "release_captain": "ivory-26", **DIGESTS}
    rcpt.update(over)
    return rcpt


def _cli(work: Path, gh: dict, *args: str) -> subprocess.CompletedProcess[str]:
    env = {k: v for k, v in os.environ.items() if k not in ("GIT", "RELEASE_CAPTAIN_LOGIN")}
    env.update({"GH": gh["gh"], "FAKE_GH_STATE": gh["state"], "FAKE_GH_LOG": gh["log"]})
    return subprocess.run([sys.executable, str(SCRIPT), *args], cwd=str(work), capture_output=True, text=True,
                          encoding="utf-8", errors="replace", env=env, check=False, timeout=180)


def _claim_args(*extra: str) -> list[str]:
    return ["claim", "--freeze-tag", TAG, "--remote", "origin", "--repo", REPO, "--freeze-sha256", FREEZE,
            "--manifest-sha256", MANIFEST, "--split-manifest-sha256", SPLIT,
            "--model-digests", f"baseline={MODEL['baseline']},tuned={MODEL['tuned']}",
            "--policy-digests", f"baseline={POLICY['baseline']},tuned={POLICY['tuned']}",
            "--executor", "runner-cli", *extra]


def _remote_refs(work: Path) -> list[str]:
    out = git(work, "ls-remote", "origin", f"refs/tags/sealed-test/{TAG}/*")
    return sorted(line.split("\t")[1] for line in out.splitlines() if line and "^{}" not in line)


def _set_comments(gh: dict, comments: list[dict]) -> None:
    Path(gh["state"]).write_text(json.dumps({"comments": comments}), encoding="utf-8")


def _push_recovery(work: Path, name: str, reservation_id: str, head: str, manifest: str = MANIFEST) -> None:
    record = {"schema": "intentfit.sealed_test_reservation/v1", "kind": "recovery", "freeze_tag": TAG,
              "freeze_commit": head, "freeze_sha256": FREEZE, "manifest_sha256": manifest,
              "split_manifest_sha256": SPLIT, "model_digests": MODEL, "policy_digests": POLICY,
              "executor": {"id": "captain", "hostname": "h"}, "created_at": "2026-12-26T09:00:00Z", "reservation_id": reservation_id}
    refname = f"sealed-test/{TAG}/{name}"
    git(work, "tag", "-a", "-m", json.dumps(record, sort_keys=True, separators=(",", ":")), refname, head)
    git(work, "push", "origin", f"refs/tags/{refname}")


def _results_payload() -> dict:
    return {"split": "test", "freeze_sha256": FREEZE, "split_manifest_sha256": SPLIT, "model_digests": MODEL,
            "policy_digests": POLICY, **{k: v for k, v in DIGESTS.items() if k != "results_sha256"}}


def test_claim_succeeds_once_with_canonical_record(res: dict) -> None:
    work, head = res["work"], res["head"]
    result = _backend(work).reserve_once(FREEZE, _meta())
    assert result["action"] == "claimed"
    rid = result["reservation_id"]
    assert git(work, "ls-remote", "origin", f"{PREFIX}claim").split() == [rid, f"{PREFIX}claim"]
    message = git(work, "cat-file", "tag", f"refs/tags/sealed-test/{TAG}/claim").split("\n\n", 1)[1]
    record = json.loads(message)
    assert message == json.dumps(record, sort_keys=True, separators=(",", ":"))
    assert (record["schema"], record["kind"]) == ("intentfit.sealed_test_reservation/v1", "claim")
    assert (record["freeze_tag"], record["freeze_commit"]) == (TAG, head)
    assert (record["freeze_sha256"], record["manifest_sha256"], record["split_manifest_sha256"]) == (FREEZE, MANIFEST, SPLIT)
    assert (record["model_digests"], record["policy_digests"]) == (MODEL, POLICY)
    assert record["executor"]["id"] == "runner-a" and record["executor"]["hostname"]
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", record["created_at"])


def test_second_claim_from_other_clone_is_denied(res: dict) -> None:
    work, origin = res["work"], res["origin"]
    rid = _backend(work).reserve_once(FREEZE, _meta())["reservation_id"]
    other = _clone(origin, res["tmp"] / "clone-b")
    with pytest.raises(ReservationAlreadyClaimed, match=rid):
        _backend(other, executor="runner-b").reserve_once(FREEZE, _meta())
    cli = _cli(other, res["gh"], *_claim_args())
    assert cli.returncode == 3 and "DENIED" in cli.stderr
    assert _remote_refs(work) == [f"{PREFIX}claim"]


def test_missing_or_lightweight_freeze_tag_fails_closed(git_repo: dict, tmp_path: Path, monkeypatch) -> None:
    gh = _setup_gh(tmp_path, monkeypatch)
    work = git_repo["work"]
    with pytest.raises(ReservationError, match="freeze tag"):
        _backend(work).reserve_once(FREEZE, _meta())
    assert _cli(work, gh, *_claim_args()).returncode == 1
    git(work, "tag", TAG)  # lightweight tag
    git(work, "push", "origin", f"refs/tags/{TAG}")
    with pytest.raises(ReservationError, match="freeze tag"):
        _backend(work).reserve_once(FREEZE, _meta())
    cli = _cli(work, gh, *_claim_args())
    assert cli.returncode == 1 and "FAIL" in cli.stderr
    assert _remote_refs(work) == [] and git(work, "tag", "--list", "sealed-test/*") == ""


def test_freeze_commit_not_on_main_fails_closed(git_repo: dict, tmp_path: Path, monkeypatch) -> None:
    gh = _setup_gh(tmp_path, monkeypatch)
    work = git_repo["work"]
    git(work, "checkout", "-b", "side")
    (work / "side.txt").write_text("side\n", encoding="utf-8")
    git(work, "add", "side.txt")
    git(work, "commit", "-m", "side")
    git(work, "tag", "-a", TAG, "-m", "freeze on side")
    git(work, "push", "origin", f"refs/tags/{TAG}")
    with pytest.raises(ReservationError, match="not on origin/main"):
        _backend(work).reserve_once(FREEZE, _meta())
    cli = _cli(work, gh, *_claim_args())
    assert cli.returncode == 1 and "not on origin/main" in cli.stderr
    assert _remote_refs(work) == []


def test_cli_dry_run_and_usage_errors(git_repo: dict, tmp_path: Path, monkeypatch) -> None:
    gh = _setup_gh(tmp_path, monkeypatch)
    work = git_repo["work"]
    _freeze(work)
    dry = _cli(work, gh, *_claim_args("--dry-run"))
    assert dry.returncode == 0 and "DRY RUN: no claim ref created" in dry.stdout and '"kind": "claim"' in dry.stdout
    assert _remote_refs(work) == [] and git(work, "tag", "--list", "sealed-test/*") == ""
    assert _cli(work, gh, "claim").returncode == 2
    assert _cli(work, gh, "bogus").returncode == 2
    assert _cli(work, gh, "status", "--dry-run").returncode == 2


def test_complete_requires_claim_and_is_single(res: dict, tmp_path: Path) -> None:
    work, backend = res["work"], _backend(res["work"])
    with pytest.raises(ReservationError, match="no claim"):
        backend.mark_completed(FREEZE, _receipt())
    results = tmp_path / "results.json"
    results.write_text(json.dumps(_results_payload()), encoding="utf-8")
    no_claim = _cli(work, res["gh"], "complete", "--freeze-tag", TAG, "--freeze-sha256", FREEZE, "--results-file", str(results))
    assert no_claim.returncode == 1 and "no claim" in no_claim.stderr
    rid = backend.reserve_once(FREEZE, _meta())["reservation_id"]
    with pytest.raises(ReservationError, match="test_eval_count"):
        backend.mark_completed(FREEZE, _receipt(test_eval_count=2))
    record = backend.mark_completed(FREEZE, _receipt())
    assert (record["kind"], record["reservation_id"], record["test_eval_count"]) == ("completed", rid, 1)
    assert all(record[k] == v for k, v in DIGESTS.items()) and record["release_captain"] == "ivory-26"
    assert _remote_refs(work) == [f"{PREFIX}claim", f"{PREFIX}completed"]
    with pytest.raises(ReservationError, match="already exists"):
        backend.mark_completed(FREEZE, _receipt())
    with pytest.raises(ReservationError, match="already completed"):
        backend.mark_failed(FREEZE, "RuntimeError")
    with pytest.raises(ReservationAlreadyClaimed, match=rid):
        backend.reserve_once(FREEZE, _meta())


def test_cli_claim_status_complete_flow(res: dict, tmp_path: Path) -> None:
    work, gh = res["work"], res["gh"]
    status = _cli(work, gh, "status", "--freeze-tag", TAG)
    assert status.returncode == 0 and status.stdout.strip() == "RESERVATION: free"
    claimed = _cli(work, gh, *_claim_args())
    assert claimed.returncode == 0, claimed.stderr
    match = re.search(r"CLAIMED reservation_id=([0-9a-f]{40}) ref=refs/tags/sealed-test/" + TAG + "/claim", claimed.stdout)
    assert match, claimed.stdout
    rid = match.group(1)
    assert _cli(work, gh, *_claim_args()).returncode == 3
    status = _cli(work, gh, "status", "--freeze-tag", TAG)
    assert status.returncode == 0 and "RESERVATION: claimed" in status.stdout
    assert f"RECORD claim ref={PREFIX}claim sha={rid}" in status.stdout
    assert f'"freeze_commit": "{res["head"]}"' in status.stdout and '"executor": {' in status.stdout
    results = tmp_path / "results.json"
    results.write_text(json.dumps(_results_payload()), encoding="utf-8")
    completed = _cli(work, gh, "complete", "--freeze-tag", TAG, "--freeze-sha256", FREEZE, "--results-file", str(results))
    assert completed.returncode == 0, completed.stderr
    assert f"COMPLETED reservation_id={rid}" in completed.stdout
    status = _cli(work, gh, "status", "--freeze-tag", TAG)
    assert "RESERVATION: completed" in status.stdout and "RECORD completed" in status.stdout
    assert hashlib.sha256(results.read_bytes()).hexdigest() in status.stdout and '"test_eval_count": 1' in status.stdout
    again = _cli(work, gh, "complete", "--freeze-tag", TAG, "--freeze-sha256", FREEZE, "--results-file", str(results))
    assert again.returncode == 1
    assert _cli(work, gh, "fail", "--freeze-tag", TAG, "--freeze-sha256", FREEZE, "--error-type", "X").returncode == 1


def test_fail_locks_reservation_until_captain_recovery(res: dict, tmp_path: Path) -> None:
    work, head, gh = res["work"], res["head"], res["gh"]
    backend = _backend(work)
    rid = backend.reserve_once(FREEZE, _meta())["reservation_id"]
    failed = backend.mark_failed(FREEZE, "RuntimeError")
    assert (failed["kind"], failed["reservation_id"], failed["error_type"]) == ("failed", rid, "RuntimeError")
    assert backend.mark_failed(FREEZE, "RuntimeError") == failed  # idempotent for the same reservation
    assert _remote_refs(work) == [f"{PREFIX}claim", f"{PREFIX}failed"]
    status = _cli(work, gh, "status", "--freeze-tag", TAG)
    assert "RECORD failed" in status.stdout and "RESERVATION: failed" in status.stdout
    other = _clone(res["origin"], tmp_path / "clone-b")
    runner_b = _backend(other, executor="runner-b")
    with pytest.raises(ReservationAlreadyClaimed, match="recovery"):
        runner_b.reserve_once(FREEZE, _meta())
    assert _cli(other, gh, *_claim_args()).returncode == 3

    plan = _cli(work, gh, "authorize-recovery", "--freeze-tag", TAG, "--repo", REPO, "--freeze-sha256", FREEZE)
    assert plan.returncode == 0, plan.stderr
    assert f"SEALED-TEST-RECOVERY {rid}" in plan.stdout
    assert f"git tag -a --cleanup=verbatim -F - sealed-test/{TAG}/recovery-1 {head} <<'EOF'" in plan.stdout
    assert f"git push origin refs/tags/sealed-test/{TAG}/recovery-1" in plan.stdout
    assert not Path(gh["log"]).exists()  # never posts or calls gh
    assert _remote_refs(work) == [f"{PREFIX}claim", f"{PREFIX}failed"]
    record_line = plan.stdout.split("<<'EOF'\n", 1)[1].split("\nEOF\n", 1)[0]
    printed = json.loads(record_line)
    assert (printed["kind"], printed["reservation_id"]) == ("recovery", rid)
    assert record_line == json.dumps(printed, sort_keys=True, separators=(",", ":"))

    # A recovery ref naming another reservation id does not authorize, even with the captain comment.
    _push_recovery(work, "recovery-1", "f" * 64, head)
    _set_comments(gh, [{"user": {"login": "ivory-26"}, "body": f"SEALED-TEST-RECOVERY {rid}"}])
    with pytest.raises(ReservationAlreadyClaimed):
        runner_b.reserve_once(FREEZE, _meta())
    # The right reservation id in the ref still needs the exact comment line by the captain login.
    _push_recovery(work, "recovery-2", rid, head)
    for comments in (
        [{"user": {"login": "mallory"}, "body": f"SEALED-TEST-RECOVERY {rid}"}],
        [{"user": {"login": "ivory-26"}, "body": f"please see SEALED-TEST-RECOVERY {rid} now"}],
        [{"user": {"login": "ivory-26"}, "body": "SEALED-TEST-RECOVERY " + "0" * 64}],
    ):
        _set_comments(gh, comments)
        with pytest.raises(ReservationAlreadyClaimed, match="recovery denied"):
            runner_b.reserve_once(FREEZE, _meta())
    with pytest.raises(ReservationAlreadyClaimed, match="recovery denied"):
        runner_b.mark_completed(FREEZE, _receipt())  # completion after failure also needs recovery
    assert _remote_refs(work) == [f"{PREFIX}claim", f"{PREFIX}failed", f"{PREFIX}recovery-1", f"{PREFIX}recovery-2"]

    _set_comments(gh, [{"user": {"login": "ivory-26"}, "body": f"Approved.\r\n\r\nSEALED-TEST-RECOVERY {rid}\r\nThanks."}])
    cli = _cli(other, gh, *_claim_args())
    assert cli.returncode == 0 and f"RECOVERED reservation_id={rid}" in cli.stdout, cli.stderr
    recovered = runner_b.reserve_once(FREEZE, _meta())
    assert (recovered["action"], recovered["reservation_id"], recovered["recovery_refs"]) == ("recovered", rid, ["recovery-2"])
    assert git(other, "ls-remote", "origin", f"{PREFIX}claim").split()[0] == rid  # same claim, no new reservation
    assert _remote_refs(work) == [f"{PREFIX}claim", f"{PREFIX}failed", f"{PREFIX}recovery-1", f"{PREFIX}recovery-2"]
    done = runner_b.mark_completed(FREEZE, _receipt())
    assert (done["kind"], done["reservation_id"]) == ("completed", rid)
    assert _remote_refs(work) == [f"{PREFIX}claim", f"{PREFIX}completed", f"{PREFIX}failed",
                                  f"{PREFIX}recovery-1", f"{PREFIX}recovery-2"]


def test_recovery_with_different_digests_is_refused(res: dict) -> None:
    work, head, gh = res["work"], res["head"], res["gh"]
    backend = _backend(work)
    rid = backend.reserve_once(FREEZE, _meta())["reservation_id"]
    backend.mark_failed(FREEZE, "RuntimeError")
    _push_recovery(work, "recovery-1", rid, head, manifest="e" * 64)
    _set_comments(gh, [{"user": {"login": "ivory-26"}, "body": f"SEALED-TEST-RECOVERY {rid}"}])
    with pytest.raises(ReservationError, match="digests differ"):
        backend.reserve_once(FREEZE, _meta())


def test_unknown_ref_under_prefix_fails_closed(res: dict) -> None:
    work, head = res["work"], res["head"]
    git(work, "tag", "-a", "-m", "{}", f"sealed-test/{TAG}/claim2", head)
    git(work, "push", "origin", f"refs/tags/sealed-test/{TAG}/claim2")
    with pytest.raises(ReservationError, match="unexpected refs"):
        _backend(work).reserve_once(FREEZE, _meta())
    assert _remote_refs(work) == [f"{PREFIX}claim2"]