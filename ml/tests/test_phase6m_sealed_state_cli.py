"""Phase 6M regression tests: --prefreeze-stage --sealed-state count verification."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.src import export_cli  # noqa: E402
from ml.src import illustrative_e2e as ie2e  # noqa: E402
from ml.src.contracts_io import load_json  # noqa: E402


def _write_json(path: Path, data: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return path


def _make_prefreeze_dir(tmp_path: Path) -> Path:
    out = tmp_path / "pf_bundle"
    ie2e.run_illustrative_e2e_bundle(out_dir=out, contract_root=ROOT / "contracts")
    for rel in (
        "reports/eval_summary.json",
        "reports/validation_logits.json",
        "reports/validation_logits.json.gz",
    ):
        (out / rel).unlink()
    rc = export_cli.main(["--prefreeze-stage", "--build-manifest", "--out-dir", str(out)])
    assert rc == 0
    return out


def test_prefreeze_stage_sealed_state_reporting_cases(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    pf_dir = _make_prefreeze_dir(tmp_path)
    capsys.readouterr()

    # 1. Absent --sealed-state -> unchecked / null (never hardcoded 0!)
    assert export_cli.main(["--prefreeze-stage", "--out-dir", str(pf_dir)]) == 0
    d1 = json.loads(capsys.readouterr().out)
    assert d1["test_eval_count_checked"] is False
    assert d1["test_eval_count"] is None

    # 2. Valid not_run (0)
    s_unrun = _write_json(tmp_path / "s_unrun.json", {"status": "not_run", "test_eval_count": 0})
    assert (
        export_cli.main(
            ["--prefreeze-stage", "--out-dir", str(pf_dir), "--sealed-state", str(s_unrun)]
        )
        == 0
    )
    d2 = json.loads(capsys.readouterr().out)
    assert d2["test_eval_count_checked"] is True
    assert d2["test_eval_count"] == 0

    # 3. Valid completed (1) — never overwritten with 0!
    s_done = _write_json(
        tmp_path / "s_done.json",
        {
            "status": "completed",
            "test_eval_count": 1,
            "results_saved": True,
            "results_sha256": "a" * 64,
            "freeze_sha256": "b" * 64,
            "split_manifest_sha256": "c" * 64,
            "paired_ids_sha256": "d" * 64,
            "release_captain": "ivory-26",
        },
    )
    assert (
        export_cli.main(
            ["--prefreeze-stage", "--out-dir", str(pf_dir), "--sealed-state", str(s_done)]
        )
        == 0
    )
    d3 = json.loads(capsys.readouterr().out)
    assert d3["test_eval_count_checked"] is True
    assert d3["test_eval_count"] == 1

    # 4. completed with count=0 -> BLOCKED
    s_bad_cnt = _write_json(
        tmp_path / "s_bad_cnt.json", {**load_json(s_done), "test_eval_count": 0}
    )
    assert (
        export_cli.main(
            ["--prefreeze-stage", "--out-dir", str(pf_dir), "--sealed-state", str(s_bad_cnt)]
        )
        == 2
    )

    # 5. bool count -> BLOCKED
    s_bool = _write_json(tmp_path / "s_bool.json", {**load_json(s_done), "test_eval_count": True})
    assert (
        export_cli.main(
            ["--prefreeze-stage", "--out-dir", str(pf_dir), "--sealed-state", str(s_bool)]
        )
        == 2
    )

    # 6. reserved_in_progress / failed_uncertain_partial -> BLOCKED
    for bad_st in ("reserved_in_progress", "failed_uncertain_partial"):
        sp = _write_json(tmp_path / f"s_{bad_st}.json", {"status": bad_st, "test_eval_count": 1})
        assert (
            export_cli.main(
                ["--prefreeze-stage", "--out-dir", str(pf_dir), "--sealed-state", str(sp)]
            )
            == 2
        )

    # 7. tampered/missing results_sha256 -> BLOCKED
    s_tamp = _write_json(tmp_path / "s_tamp.json", {**load_json(s_done), "results_sha256": "xyz"})
    assert (
        export_cli.main(
            ["--prefreeze-stage", "--out-dir", str(pf_dir), "--sealed-state", str(s_tamp)]
        )
        == 2
    )

    # 8. missing file -> BLOCKED
    assert (
        export_cli.main(
            [
                "--prefreeze-stage",
                "--out-dir",
                str(pf_dir),
                "--sealed-state",
                str(tmp_path / "no_such_state.json"),
            ]
        )
        == 2
    )
