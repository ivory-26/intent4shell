"""Tests for scripts/release/verify_release.sh (Issue #25)."""

from __future__ import annotations

from pathlib import Path

import pytest

from conftest import (
    ASSETS,
    REPO,
    TAG,
    TITLE,
    VERIFY_SCRIPT,
    base_env,
    gh_calls,
    git,
    published_release,
    requires_bash,
    run_script,
    set_state,
    sha256_file,
    tag_annotated,
)

pytestmark = requires_bash


def _run(work: Path, release_assets: Path, fake_gh: dict, *args: str):
    env = base_env(
        {
            "GH": fake_gh["wrapper"].as_posix(),
            "FAKE_GH_STATE": fake_gh["state"].as_posix(),
            "FAKE_GH_LOG": fake_gh["log"].as_posix(),
            "ARTIFACTS_BASE_URL": release_assets.resolve().as_uri(),
        }
    )
    return run_script(VERIFY_SCRIPT, "--repo", REPO, *args, cwd=work, env=env)


def test_help_and_usage_errors(tmp_path: Path) -> None:
    helptext = run_script(VERIFY_SCRIPT, "--help", cwd=tmp_path, env=base_env())
    assert helptext.returncode == 0
    assert "Usage: verify_release.sh" in helptext.stdout
    for option in ("--tag", "--repo", "--expect-commit"):
        assert option in helptext.stdout
    bogus = run_script(VERIFY_SCRIPT, "--bogus", cwd=tmp_path, env=base_env())
    assert bogus.returncode == 2 and "unknown argument: --bogus" in bogus.stderr
    missing = run_script(VERIFY_SCRIPT, "--repo", cwd=tmp_path, env=base_env())
    assert missing.returncode == 2 and "--repo requires a value" in missing.stderr


def test_verify_release_passes_and_prints_asset_hashes(git_repo: dict, release_assets: Path, fake_gh: dict) -> None:
    work, head = git_repo["work"], git_repo["head"]
    tag_annotated(work)
    set_state(fake_gh, release=published_release())
    result = _run(work, release_assets, fake_gh, "--tag", TAG, "--expect-commit", head)
    assert result.returncode == 0, result.stdout + result.stderr
    out = result.stdout
    assert out.strip().splitlines()[-1] == "VERIFY_RELEASE: PASS"
    assert f"PASS remote tag {TAG} is annotated (commit {head})" in out
    assert f"PASS tag commit {head} is on origin/main" in out
    assert f"PASS tag commit matches --expect-commit {head}" in out
    assert f"PASS release {TAG} is published as '{TITLE}'" in out
    for asset in ASSETS:
        assert f"verify_release: {asset} sha256={sha256_file(release_assets / asset)}" in out
    views = [call["argv"] for call in gh_calls(fake_gh) if call["argv"][:2] == ["release", "view"]]
    assert len(views) == 1
    assert views[0][views[0].index("--json") + 1] == "isDraft,title,assets"


def test_verify_release_fails_on_lightweight_tag(git_repo: dict, release_assets: Path, fake_gh: dict) -> None:
    work = git_repo["work"]
    git(work, "tag", TAG)
    git(work, "push", "origin", f"refs/tags/{TAG}")
    set_state(fake_gh, release=published_release())
    result = _run(work, release_assets, fake_gh)
    assert result.returncode == 1
    assert result.stdout.strip().splitlines()[-1] == "VERIFY_RELEASE: FAIL"
    assert "lightweight" in result.stderr
    assert gh_calls(fake_gh) == []


def test_verify_release_fails_on_draft_release(git_repo: dict, release_assets: Path, fake_gh: dict) -> None:
    work = git_repo["work"]
    tag_annotated(work)
    set_state(fake_gh, release=published_release(draft=True))
    result = _run(work, release_assets, fake_gh)
    assert result.returncode == 1
    assert result.stdout.strip().splitlines()[-1] == "VERIFY_RELEASE: FAIL"
    assert "still a draft" in result.stderr
    assert "sha256=" not in result.stdout


def test_verify_release_fails_on_bad_commit_and_missing_asset(git_repo: dict, release_assets: Path, fake_gh: dict) -> None:
    work = git_repo["work"]
    tag_annotated(work)
    set_state(fake_gh, release=published_release())
    mismatch = _run(work, release_assets, fake_gh, "--expect-commit", "0" * 40)
    assert mismatch.returncode == 1
    assert mismatch.stdout.strip().splitlines()[-1] == "VERIFY_RELEASE: FAIL"
    assert "expect-commit" in mismatch.stderr

    set_state(fake_gh, release={"isDraft": False, "title": TITLE, "assets": [{"name": "artifacts.tar.gz"}]})
    missing = _run(work, release_assets, fake_gh)
    assert missing.returncode == 1
    assert missing.stdout.strip().splitlines()[-1] == "VERIFY_RELEASE: FAIL"
    assert "missing asset MANIFEST.sha256" in missing.stderr

    git(work, "checkout", "-b", "side")
    (work / "side.txt").write_text("side\n", encoding="utf-8")
    git(work, "add", "side.txt")
    git(work, "commit", "-m", "side")
    git(work, "tag", "-a", "v0.0-side", "-m", "side")
    git(work, "push", "origin", "refs/tags/v0.0-side")
    off_main = _run(work, release_assets, fake_gh, "--tag", "v0.0-side")
    assert off_main.returncode == 1
    assert off_main.stdout.strip().splitlines()[-1] == "VERIFY_RELEASE: FAIL"
    assert "not on origin/main" in off_main.stderr
