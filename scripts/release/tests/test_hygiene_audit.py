"""Tests for scripts/release/hygiene_audit.py (Issue #25)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from conftest import git

SCRIPT = Path(__file__).resolve().parents[1] / "hygiene_audit.py"

# Secret-shaped fixtures are assembled at runtime so this file never matches
# the scanner and does not contain a complete credential-like literal.
GITHUB_VALUE = "gh" + "p_" + "Q7m2N9x4R8t1V6w3Y5z0B2c4D6f8H1j3K5"
GENERIC_VALUE = "Zx9" + "Qw8Er7Ty6Ui5Op4As3"
AI_TOOL = "Clau" + "de Code"

ARTIFACT_REASON = "generated artifact (published via Release + MANIFEST)"
FORBIDDEN_CASES = [
    (".env", "environment file"),
    (".env.local", "environment file"),
    ("weights/model.onnx", "model weight file"),
    ("db/catalog.db", "database file"),
    ("db/catalog.db-wal", "database file"),
    ("db/app.sqlite", "database file"),
    ("db/app.sqlite-shm", "database file"),
    ("research/dump.json", "research dump"),
    ("artifacts/models/model.json", ARTIFACT_REASON),
    ("artifacts/MANIFEST.sha256", ARTIFACT_REASON),
    ("pytorch_ref/ops.txt", "generated pytorch reference artifact"),
    ("certs/server.pem", "key/certificate file"),
    ("secrets/server.key", "key/certificate file"),
    (".modal/state.json", "Modal local state"),
]


def write(path: Path, content: str | bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(content, bytes):
        path.write_bytes(content)
    else:
        path.write_text(content, encoding="utf-8", newline="\n")
    return path


def commit(repo: Path, subject: str, *paragraphs: str) -> None:
    git(repo, "add", "-A")
    args = ["commit", "--allow-empty", "--no-verify", "-m", subject]
    for paragraph in paragraphs:
        args += ["-m", paragraph]
    git(repo, *args)


def audit(repo: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), "--repo", str(repo), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
        timeout=120,
    )


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    root.mkdir()
    git(root, "init", "-b", "main")
    git(root, "config", "user.email", "hygiene-test@example.invalid")
    git(root, "config", "user.name", "Hygiene Test")
    git(root, "config", "commit.gpgsign", "false")
    git(root, "config", "core.hooksPath", ".githooks")
    write(root / ".githooks" / "pre-commit", "#!/bin/sh\nexit 0\n")
    write(root / ".env.example", "API" + "_KEY=changeme\n")
    write(root / "README.md", "fixture\n")
    commit(root, "init")
    return root


def test_clean_repo_passes(repo: Path) -> None:
    result = audit(repo)
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stderr == ""
    statuses = {
        line.split()[1]: line.split()[0]
        for line in result.stdout.splitlines()
        if line.startswith(("PASS ", "FAIL ", "WARN ", "SKIP "))
    }
    assert statuses == {
        "forbidden_paths": "PASS",
        "large_files": "PASS",
        "secrets": "PASS",
        "git_status": "PASS",
        "hooks": "PASS",
        "commit_messages": "PASS",
        "artifacts": "PASS",
    }
    assert "PASS forbidden_paths - no forbidden tracked paths (3 tracked file(s))" in result.stdout
    assert "PASS hooks - core.hooksPath=.githooks and .githooks/pre-commit exists" in result.stdout
    assert result.stdout.splitlines()[-1] == "HYGIENE: PASS"


def test_forbidden_tracked_paths_fail(repo: Path) -> None:
    for rel, _ in FORBIDDEN_CASES:
        write(repo / rel, "not real data\n")
    commit(repo, "add forbidden files")
    result = audit(repo)
    assert result.returncode == 1
    assert f"FAIL forbidden_paths - {len(FORBIDDEN_CASES)} forbidden tracked path(s):" in result.stdout
    for rel, reason in FORBIDDEN_CASES:
        assert f"  - {rel} ({reason})" in result.stdout
    assert ".env.example" not in result.stdout
    assert result.stdout.splitlines()[-1] == "HYGIENE: FAIL"


def test_artifact_paths_are_case_insensitive(repo: Path) -> None:
    write(repo / "Artifacts/models/case.json", "{}\n")
    commit(repo, "add cased artifact")
    result = audit(repo)
    assert result.returncode == 1
    assert "FAIL forbidden_paths - 1 forbidden tracked path(s):" in result.stdout
    assert ARTIFACT_REASON in result.stdout
    assert "WARN artifacts - 1 tracked file(s) under artifacts/ besides README/.gitkeep:" in result.stdout


def test_placeholder_values_are_not_flagged(repo: Path) -> None:
    placeholder = "changeme-" + "placeholder-0000"
    text = (
        "api" + "_key = \"" + placeholder + "\"\n"
        + "sec" + "ret: \"<your-secret-here>\"\n"
        + "pass" + "word = \"${SERVICE_PASSWORD_XYZ}\"\n"
    )
    write(repo / "config/settings.example", text)
    commit(repo, "add example settings")
    result = audit(repo)
    assert result.returncode == 0, result.stdout
    assert "PASS secrets - no secret patterns in 4 scanned tracked text file(s) (0 skipped)" in result.stdout


def test_secret_patterns_report_location_only(repo: Path) -> None:
    text = "\n".join(
        [
            "notes",
            "auth " + "tok" + "en = " + GITHUB_VALUE,
            "api" + "_key = \"" + GENERIC_VALUE + "\"",
        ]
    )
    write(repo / "config/settings.txt", text + "\n")
    commit(repo, "add settings")
    result = audit(repo)
    assert result.returncode == 1
    out = result.stdout
    assert "FAIL secrets - 2 potential secret(s) in tracked files (values not shown):" in out
    assert "  - config/settings.txt:2 [github_token]" in out
    assert "  - config/settings.txt:3 [generic_secret]" in out
    assert GITHUB_VALUE not in out
    assert GENERIC_VALUE not in out
    doc = json.loads(audit(repo, "--json").stdout)
    secrets = next(c for c in doc["checks"] if c["name"] == "secrets")
    assert secrets["items"] == ["config/settings.txt:2 [github_token]", "config/settings.txt:3 [generic_secret]"]
    serialized = json.dumps(doc)
    assert GITHUB_VALUE not in serialized and GENERIC_VALUE not in serialized


def test_dirty_tree_fails_and_skip_status_passes(repo: Path) -> None:
    write(repo / "README.md", "modified\n")
    dirty = audit(repo)
    assert dirty.returncode == 1
    assert "FAIL git_status - 1 uncommitted path(s)" in dirty.stdout
    assert "README.md" in dirty.stdout
    assert dirty.stdout.splitlines()[-1] == "HYGIENE: FAIL"
    skipped = audit(repo, "--skip-status")
    assert skipped.returncode == 0
    assert "SKIP git_status - skipped (--skip-status)" in skipped.stdout
    assert skipped.stdout.splitlines()[-1] == "HYGIENE: PASS"


def test_hooks_missing_or_wrong_fail(repo: Path) -> None:
    git(repo, "config", "--unset", "core.hooksPath")
    missing = audit(repo)
    assert missing.returncode == 1
    assert "FAIL hooks - core.hooksPath is not set" in missing.stdout
    assert "bash scripts/install-hooks.sh" in missing.stdout
    skipped = audit(repo, "--skip-hooks")
    assert skipped.returncode == 0
    assert "SKIP hooks - skipped (--skip-hooks)" in skipped.stdout
    git(repo, "config", "core.hooksPath", "hooks")
    wrong = audit(repo)
    assert wrong.returncode == 1
    assert "FAIL hooks - core.hooksPath is 'hooks', expected '.githooks'" in wrong.stdout
    git(repo, "config", "core.hooksPath", ".githooks")
    (repo / ".githooks" / "pre-commit").unlink()
    absent = audit(repo, "--skip-status")
    assert absent.returncode == 1
    assert "FAIL hooks - .githooks/pre-commit is missing" in absent.stdout


def test_ai_coauthor_trailer_fails(repo: Path) -> None:
    trailer = "Co-authored-by: " + AI_TOOL + " <noreply@anthropic.invalid>"
    commit(repo, "feat: add notes", trailer)
    result = audit(repo)
    assert result.returncode == 1
    assert "FAIL commit_messages - 1 commit message(s) with AI attribution:" in result.stdout
    assert "feat: add notes" in result.stdout


def test_generated_with_ai_fails_and_rev_range_scopes_check(repo: Path) -> None:
    generated = "Gener" + "ated with [" + AI_TOOL + "](https://clau" + "de.com/clau" + "de-code)"
    commit(repo, "docs: note", generated)
    commit(repo, "fix: typo", "Co-authored-by: Human Dev <dev@example.invalid>")
    scoped = audit(repo, "--rev-range", "HEAD~1..HEAD")
    assert scoped.returncode == 0
    assert "PASS commit_messages - 1 commit message(s) free of AI attribution" in scoped.stdout
    full = audit(repo)
    assert full.returncode == 1
    assert "FAIL commit_messages - 1 commit message(s) with AI attribution:" in full.stdout
    assert "docs: note" in full.stdout
    assert "fix: typo" not in full.stdout


def test_artifacts_warn_and_large_file_limit(repo: Path) -> None:
    write(repo / "artifacts/README.md", "Published via Releases.\n")
    write(repo / "artifacts/notes.txt", "extra\n")
    commit(repo, "add artifacts files")
    warned = audit(repo)
    assert warned.returncode == 0
    assert "WARN artifacts - 1 tracked file(s) under artifacts/ besides README/.gitkeep:" in warned.stdout
    assert "  - artifacts/notes.txt" in warned.stdout
    assert "  - artifacts/README.md" not in warned.stdout
    assert warned.stdout.splitlines()[-1] == "HYGIENE: PASS"
    write(repo / "big.txt", "x" * 2048 + "\n")
    commit(repo, "add big text file")
    big = audit(repo, "--max-file-mb", "0.001")
    assert big.returncode == 1
    assert "FAIL large_files - 1 tracked file(s) larger than 0.001 MB:" in big.stdout
    assert "  - big.txt (2.0 KB)" in big.stdout
    huge_limit = audit(repo, "--max-file-mb", "1e308")
    assert huge_limit.returncode == 0, huge_limit.stderr
    assert "PASS large_files" in huge_limit.stdout


def test_json_output_is_parseable_and_structured(repo: Path) -> None:
    clean = audit(repo, "--json")
    assert clean.returncode == 0
    assert json.loads(clean.stdout)["status"] == "PASS"
    write(repo / "model.onnx", "not really weights")
    commit(repo, "add weights")
    failed = audit(repo, "--json")
    assert failed.returncode == 1
    doc = json.loads(failed.stdout)
    assert doc["schema"] == "hygiene_audit.v1"
    assert doc["status"] == "FAIL"
    assert Path(doc["repo"]).resolve() == repo.resolve()
    assert doc["rev_range"] == "HEAD"
    assert doc["max_file_mb"] == 5.0
    assert [c["name"] for c in doc["checks"]] == [
        "forbidden_paths",
        "large_files",
        "secrets",
        "git_status",
        "hooks",
        "commit_messages",
        "artifacts",
    ]
    checks = {c["name"]: c for c in doc["checks"]}
    assert checks["forbidden_paths"]["status"] == "FAIL"
    assert checks["forbidden_paths"]["items"] == ["model.onnx (model weight file)"]
    assert checks["git_status"]["items"] == []
    assert "HYGIENE:" not in failed.stdout


def test_usage_and_repository_errors_exit_2(repo: Path, tmp_path: Path) -> None:
    plain = tmp_path / "plain"
    plain.mkdir()
    for path in (plain, tmp_path / "missing"):
        result = audit(path)
        assert result.returncode == 2
        assert result.stdout == ""
        assert "hygiene_audit: error:" in result.stderr
    for args in (
        ("--max-file-mb", "-1"),
        ("--max-file-mb", "nan"),
        ("--max-file-mb", "inf"),
        ("--rev-range", "nope..HEAD"),
        ("--rev-range=-all",),
    ):
        assert audit(repo, *args).returncode == 2, args
