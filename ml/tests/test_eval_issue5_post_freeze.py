"""Tests for ml/probes/eval_issue5_post_freeze.py with a fake runtime (no ONNX, no raw text out)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

pytest.importorskip("pydantic")

from backend.app.inference import load_and_validate_contracts  # noqa: E402

from ml.probes import eval_issue5_post_freeze as ev  # noqa: E402
from ml.src.contracts_io import sha256_json  # noqa: E402

PROBE_CSV = ROOT / "ml/probes/oos_probe.csv"
STRESS_CSV = ROOT / "ml/probes/messages_stress.csv"


class FakeRuntime:
    """Peaked logits (confident ID) for even rows, flat logits (OOS-like) for odd rows."""

    def logits(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        z = np.zeros((len(texts), 77))
        z[::2, 3] = 12.0
        return z


@pytest.fixture(scope="module")
def setup():
    contracts = load_and_validate_contracts(ROOT / "contracts")
    policy = json.loads((ROOT / "contracts/routing_policy.json").read_text(encoding="utf-8"))
    return contracts, {"baseline": policy, "tuned": policy}, {m: FakeRuntime() for m in ev.MODELS}


def _texts_absent(payload: dict, csv_path: Path) -> bool:
    import csv

    dumped = json.dumps(payload)
    with csv_path.open(encoding="utf-8", newline="") as fh:
        return all(f'"{row["text"]}"' not in dumped for row in csv.DictReader(fh))


def test_probe_eval_split_and_companion_counts(setup) -> None:
    contracts, policies, runtimes = setup
    rows = ev.probe_eval_rows(PROBE_CSV)
    assert len(rows) == 110
    report, companion = ev._probe_eval(runtimes, contracts, policies, rows)
    near_idx = [i for i, r in enumerate(rows) if r["subtype"].startswith("near_")]
    expected_misses = sum(1 for i in near_idx if i % 2 == 0)
    for m in ev.MODELS:
        comp = companion["models"][m]
        assert comp["near_oos_n"] == len(near_idx)
        assert comp["near_oos_missed"] == expected_misses == len(comp["misses"])
        assert all(x["text_preview"] is None for x in comp["misses"])
        flagged = report["models"][m]["groups"]["near"]["oos_flagged"]
        assert flagged == len(near_idx) - expected_misses
    assert companion["mixed_into_train_fit_oof"] is False
    assert _texts_absent({"r": report, "c": companion}, PROBE_CSV)


def test_stress_eval_has_no_raw_text(setup) -> None:
    contracts, policies, runtimes = setup
    report = ev._stress_eval(runtimes, contracts, policies, STRESS_CSV)
    assert report["n"] == 300 and report["synthetic"] is True
    assert report["models"]["tuned"]["overall_labelled"]["n"] == 225
    assert _texts_absent(report, STRESS_CSV)


def _auth(ids_sha: str) -> dict:
    return {
        "status": "authorized",
        "purpose": "post_freeze_oos_probe_eval",
        "release_captain": "captain",
        "freeze_sha256": "a" * 64,
        "split_manifest_sha256": "b" * 64,
        "oos_probe_csv_sha256": "c" * 64,
        "policy_sha256": "d" * 64,
        "probe_eval_ids_sha256": ids_sha,
    }


def _gate(auth):
    ids_sha = sha256_json([r["id"] for r in ev.probe_eval_rows(PROBE_CSV)])
    return ev.authorize_probe_eval(
        auth,
        freeze_sha256="a" * 64,
        split_manifest_sha256="b" * 64,
        oos_probe_csv_sha256="c" * 64,
        policy_sha256="d" * 64,
        probe_eval_ids_sha256=ids_sha,
    ), ids_sha


def test_authorization_gate_accepts_matching_bindings() -> None:
    ids_sha = sha256_json([r["id"] for r in ev.probe_eval_rows(PROBE_CSV)])
    meta, _ = _gate(_auth(ids_sha))
    assert meta["release_captain"] == "captain" and meta["probe_eval_ids_sha256"] == ids_sha


@pytest.mark.parametrize(
    "change",
    [
        {"status": "pending"},
        {"purpose": "other"},
        {"release_captain": ""},
        {"freeze_sha256": "e" * 64},
        {"policy_sha256": "e" * 64},
        {"probe_eval_ids_sha256": "e" * 64},
    ],
)
def test_authorization_gate_rejects_bad_bindings(change) -> None:
    ids_sha = sha256_json([r["id"] for r in ev.probe_eval_rows(PROBE_CSV)])
    with pytest.raises(PermissionError):
        _gate({**_auth(ids_sha), **change})


def test_authorization_gate_rejects_missing_context() -> None:
    with pytest.raises(PermissionError):
        _gate(None)
