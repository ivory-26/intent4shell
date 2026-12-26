"""Tests for scripts/release/freeze_release.sh (Issue #25)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from conftest import (
    ASSETS,
    FREEZE_SCRIPT,
    GREEN_CHECKS,
    REPO,
    TAG,
    TITLE,
    base_env,
    check_runs,
    gh_calls,
    git,
    requires_bash,
    run_script,
    set_state,
    sha256_file,
    tag_annotated,
)

pytestmark = requires_bash


def _api(head: str, conclusions: dict[str, str] | None = None) -> dict:
    return {f"repos/{REPO}/commits/{head}/check-runs": check_runs(conclusions or GREEN_CHECKS)}


def _run(args: list[str], work: Path, fake_gh: dict[str, Path], env: dict[str, str] | None = None, input_text: str | None = None):
    merged = base_env(
        {
            "GH": fake_gh["wrapper"].as_posix(),
            "FAKE_GH_STATE": fake_gh["state"].as_posix(),
            "FAKE_GH_LOG": fake_gh["log"].as_posix(),
            **(env or {}),
        }
    )
    return run_script(FREEZE_SCRIPT, *args, cwd=work, env=merged, input_text=input_text)


def _args(assets_dir: Path) -> list[str]:
    return ["--repo", REPO, "--assets-dir", assets_dir.as_posix()]


def test_help_and_usage_errors(tmp_path: Path) -> None:
    helptext = run_script(FREEZE_SCRIPT, "--help", cwd=tmp_path, env=base_env())
    assert helptext.returncode == 0
    assert "Usage: freeze_release.sh" in helptext.stdout
    for option in ("--commit", "--tag", "--assets-dir", "--repo", "--skip-ci-check", "--execute"):
        assert option in helptext.stdout
    bogus = run_script(FREEZE_SCRIPT, "--bogus", cwd=tmp_path, env=base_env())
    assert bogus.returncode == 2
    assert "unknown argument: --bogus" in bogus.stderr
    missing = run_script(FREEZE_SCRIPT, "--tag", cwd=tmp_path, env=base_env())
    assert missing.returncode == 2
    assert "--tag requires a value" in missing.stderr


def test_dry_run_prints_plan_without_changes(git_repo: dict, release_assets: Path, fake_gh: dict) -> None:
    work, head = git_repo["work"], git_repo["head"]
    set_state(fake_gh, api=_api(head))
    result = _run(_args(release_assets), work, fake_gh)
    assert result.returncode == 0, result.stdout + result.stderr
    out = result.stdout
    for line in (
        "PASS working tree clean",
        f"PASS commit {head} is on origin/main",
        f"PASS tag {TAG} absent locally and remotely",
        "PASS CI green (contracts backend ml-unit frontend)",
        "PASS assets verified",
        f"PASS release state: no existing release for {TAG}",
        "DRY RUN",
    ):
        assert line in out, out
    assert f"git tag -a {TAG} {head}" in out
    assert f"git push origin refs/tags/{TAG}" in out
    assert f"gh release create {TAG}" in out
    assert "--verify-tag" in out and f"--title {TITLE}" in out and "--notes-file" in out
    assert git(work, "tag", "--list") == ""
    assert git(work, "ls-remote", "--tags", "origin") == ""
    calls = [call["argv"] for call in gh_calls(fake_gh)]
    assert calls and all(argv[0] == "api" or argv[:2] == ["release", "view"] for argv in calls), calls


def test_execute_creates_annotated_tag_and_release(git_repo: dict, release_assets: Path, fake_gh: dict) -> None:
    work, head = git_repo["work"], git_repo["head"]
    set_state(fake_gh, api=_api(head))
    result = _run(_args(release_assets) + ["--execute"], work, fake_gh, env={"FREEZE_CONFIRM": TAG})
    assert result.returncode == 0, result.stdout + result.stderr
    assert git(work, "cat-file", "-t", f"refs/tags/{TAG}") == "tag"
    assert git(work, "rev-parse", f"{TAG}^{{commit}}") == head
    remote = git(work, "ls-remote", "--tags", "origin", f"refs/tags/{TAG}", f"refs/tags/{TAG}^{{}}")
    lines = [line.split("\t") for line in remote.splitlines()]
    assert len(lines) == 2 and lines[1] == [head, f"refs/tags/{TAG}^{{}}"]

    calls = gh_calls(fake_gh)
    creates = [call for call in calls if call["argv"][:2] == ["release", "create"]]
    assert len(creates) == 1
    argv = creates[0]["argv"]
    assert argv[2] == TAG
    assert [Path(arg).name for arg in argv[3:5]] == list(ASSETS)
    assert argv[argv.index("--repo") + 1] == REPO
    assert argv[argv.index("--title") + 1] == TITLE
    assert "--verify-tag" in argv and "--notes-file" in argv
    notes = creates[0]["notes"]
    assert head in notes and TITLE in notes
    for asset in ASSETS:
        assert sha256_file(release_assets / asset) in notes
    state = json.loads(fake_gh["state"].read_text(encoding="utf-8"))
    assert state["release"]["isDraft"] is False
    assert state["release"]["title"] == TITLE
    assert {asset["name"] for asset in state["release"]["assets"]} == set(ASSETS)


def test_execute_draft_uploads_and_publishes(git_repo: dict, release_assets: Path, fake_gh: dict) -> None:
    work, head = git_repo["work"], git_repo["head"]
    set_state(fake_gh, api=_api(head), release={"isDraft": True, "title": "draft", "assets": []})
    result = _run(_args(release_assets) + ["--execute"], work, fake_gh, env={"FREEZE_CONFIRM": TAG})
    assert result.returncode == 0, result.stdout + result.stderr
    assert f"PASS release state: draft release {TAG} exists" in result.stdout
    calls = [call["argv"] for call in gh_calls(fake_gh)]
    assert not [argv for argv in calls if argv[:2] == ["release", "create"]]
    upload_idx = next(i for i, argv in enumerate(calls) if argv[:2] == ["release", "upload"])
    edit_idx = next(i for i, argv in enumerate(calls) if argv[:2] == ["release", "edit"])
    assert upload_idx < edit_idx
    upload, edit = calls[upload_idx], calls[edit_idx]
    assert upload[2] == TAG and "--clobber" not in upload
    assert [Path(arg).name for arg in upload[3:5]] == list(ASSETS)
    assert "--draft=false" in edit and "--verify-tag" in edit and edit[edit.index("--title") + 1] == TITLE
    state = json.loads(fake_gh["state"].read_text(encoding="utf-8"))
    assert state["release"]["isDraft"] is False and state["release"]["title"] == TITLE
    assert git(work, "ls-remote", "--tags", "origin", f"refs/tags/{TAG}^{{}}")


def _draft_with(release_assets: Path, tgz_digest: str | None = None, files: bool = False) -> dict:
    tgz, manifest = release_assets / "artifacts.tar.gz", release_assets / "MANIFEST.sha256"
    release = {"isDraft": True, "title": "v1.0-freeze-artifacts", "assets": [
        {"name": "artifacts.tar.gz", "digest": "sha256:" + (tgz_digest or sha256_file(tgz))},
        {"name": "MANIFEST.sha256", "digest": "sha256:" + sha256_file(manifest)},
    ]}
    if files:
        release["asset_files"] = {"artifacts.tar.gz": tgz.as_posix(), "MANIFEST.sha256": manifest.as_posix()}
    return release


def test_draft_with_matching_assets_publishes_without_upload(git_repo: dict, release_assets: Path, fake_gh: dict) -> None:
    work, head = git_repo["work"], git_repo["head"]
    set_state(fake_gh, api=_api(head), release=_draft_with(release_assets))
    result = _run(_args(release_assets) + ["--execute"], work, fake_gh, env={"FREEZE_CONFIRM": TAG})
    assert result.returncode == 0, result.stdout + result.stderr
    assert "PASS draft asset digests match" in result.stdout
    calls = [call["argv"][:2] for call in gh_calls(fake_gh)]
    assert ["release", "upload"] not in calls and ["release", "create"] not in calls
    assert ["release", "edit"] in calls


def test_draft_assets_downloaded_when_no_local_copy(git_repo: dict, release_assets: Path, fake_gh: dict, tmp_path: Path) -> None:
    work, head = git_repo["work"], git_repo["head"]
    set_state(fake_gh, api=_api(head), release=_draft_with(release_assets, files=True))
    result = _run(["--repo", REPO, "--assets-dir", (tmp_path / "absent").as_posix()], work, fake_gh)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "PASS downloaded draft assets" in result.stdout and "PASS draft asset digests match" in result.stdout


def test_draft_with_different_assets_fails(git_repo: dict, release_assets: Path, fake_gh: dict) -> None:
    work, head = git_repo["work"], git_repo["head"]
    set_state(fake_gh, api=_api(head), release=_draft_with(release_assets, tgz_digest="0" * 64))
    result = _run(_args(release_assets) + ["--execute"], work, fake_gh, env={"FREEZE_CONFIRM": TAG})
    assert result.returncode == 1
    assert "draft assets differ" in result.stderr + result.stdout
    assert not [c for c in gh_calls(fake_gh) if c["argv"][:2] in (["release", "upload"], ["release", "edit"])]


def test_published_release_is_never_modified(git_repo: dict, release_assets: Path, fake_gh: dict) -> None:
    work, head = git_repo["work"], git_repo["head"]
    set_state(fake_gh, api=_api(head), release={"isDraft": False, "title": TITLE, "assets": []})
    result = _run(_args(release_assets) + ["--execute"], work, fake_gh, env={"FREEZE_CONFIRM": TAG})
    assert result.returncode == 1
    assert "already published" in result.stderr + result.stdout
    assert not [c for c in gh_calls(fake_gh) if c["argv"][:2] in (["release", "upload"], ["release", "edit"])]


def test_already_tagged_is_reused(git_repo: dict, release_assets: Path, fake_gh: dict) -> None:
    work, head = git_repo["work"], git_repo["head"]
    assert tag_annotated(work) == head
    set_state(fake_gh, api=_api(head), release={"isDraft": True, "title": "draft", "assets": []})
    result = _run(_args(release_assets) + ["--execute"], work, fake_gh, env={"FREEZE_CONFIRM": TAG})
    assert result.returncode == 0, result.stdout + result.stderr
    assert f"PASS tag {TAG} already-tagged (annotated at {head})" in result.stdout
    assert "tag -a" not in result.stdout and "git push" not in result.stdout
    assert git(work, "rev-parse", f"{TAG}^{{commit}}") == head
    mutating = [call["argv"][:2] for call in gh_calls(fake_gh) if call["argv"][:2] in (["release", "upload"], ["release", "edit"])]
    assert mutating == [["release", "upload"], ["release", "edit"]]


def test_dirty_tree_fails(git_repo: dict, release_assets: Path, fake_gh: dict) -> None:
    work = git_repo["work"]
    (work / "scratch.txt").write_text("dirty\n", encoding="utf-8")
    result = _run(_args(release_assets) + ["--skip-ci-check"], work, fake_gh)
    assert result.returncode == 1
    assert "freeze_release: FAIL working-tree:" in result.stderr
    assert git(work, "tag", "--list") == ""
    assert gh_calls(fake_gh) == []


def test_commit_not_on_main_fails(git_repo: dict, release_assets: Path, fake_gh: dict) -> None:
    work = git_repo["work"]
    git(work, "checkout", "-b", "feature")
    (work / "feature.txt").write_text("feature\n", encoding="utf-8")
    git(work, "add", "feature.txt")
    git(work, "commit", "-m", "feature")
    feature = git(work, "rev-parse", "HEAD")
    result = _run(_args(release_assets) + ["--commit", feature, "--skip-ci-check"], work, fake_gh)
    assert result.returncode == 1
    assert "freeze_release: FAIL commit:" in result.stderr
    assert "not on origin/main" in result.stderr
    assert git(work, "tag", "--list") == ""


@pytest.mark.parametrize(
    ("conclusions", "needle"),
    [
        ({**GREEN_CHECKS, "backend": "failure"}, "backend=failure"),
        ({key: value for key, value in GREEN_CHECKS.items() if key != "frontend"}, "frontend=missing"),
    ],
)
def test_ci_not_green_fails(git_repo: dict, release_assets: Path, fake_gh: dict, conclusions: dict, needle: str) -> None:
    work, head = git_repo["work"], git_repo["head"]
    set_state(fake_gh, api=_api(head, conclusions))
    result = _run(_args(release_assets), work, fake_gh)
    assert result.returncode == 1
    assert "freeze_release: FAIL ci:" in result.stderr
    assert needle in result.stderr
    assert git(work, "tag", "--list") == ""


@pytest.mark.parametrize("mode", ["manifest-mismatch", "missing-archive"])
def test_asset_problems_fail(git_repo: dict, release_assets: Path, fake_gh: dict, mode: str) -> None:
    work = git_repo["work"]
    if mode == "manifest-mismatch":
        manifest = release_assets / "MANIFEST.sha256"
        manifest.write_bytes(manifest.read_bytes() + b"\n")
    else:
        (release_assets / "artifacts.tar.gz").unlink()
    result = _run(_args(release_assets) + ["--skip-ci-check"], work, fake_gh)
    assert result.returncode == 1
    assert "freeze_release: FAIL assets:" in result.stderr
    assert ("differs from the standalone file" if mode == "manifest-mismatch" else "missing") in result.stderr
    assert git(work, "tag", "--list") == ""


def test_existing_lightweight_tag_fails(git_repo: dict, release_assets: Path, fake_gh: dict) -> None:
    work = git_repo["work"]
    git(work, "tag", TAG)
    result = _run(_args(release_assets) + ["--skip-ci-check"], work, fake_gh)
    assert result.returncode == 1
    assert "lightweight" in result.stderr
    assert git(work, "ls-remote", "--tags", "origin") == ""


def test_execute_requires_confirmation(git_repo: dict, release_assets: Path, fake_gh: dict) -> None:
    work, head = git_repo["work"], git_repo["head"]
    set_state(fake_gh, api=_api(head))
    args = _args(release_assets) + ["--execute"]
    no_input = _run(args, work, fake_gh)
    assert no_input.returncode == 1 and "FAIL confirmation" in no_input.stderr
    wrong = _run(args, work, fake_gh, env={"FREEZE_CONFIRM": "v9.9"})
    assert wrong.returncode == 1 and "FREEZE_CONFIRM" in wrong.stderr
    typed = _run(args, work, fake_gh, input_text="nope\n")
    assert typed.returncode == 1 and "expected" in typed.stderr
    assert git(work, "tag", "--list") == ""
    assert git(work, "ls-remote", "--tags", "origin") == ""
    assert [c for c in gh_calls(fake_gh) if c["argv"][0] == "release" and c["argv"][1] != "view"] == []
    ok = _run(args, work, fake_gh, input_text=f"{TAG}\n")
    assert ok.returncode == 0, ok.stdout + ok.stderr
    assert git(work, "rev-parse", f"{TAG}^{{commit}}") == head
