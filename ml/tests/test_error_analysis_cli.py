"""CLI-level regression tests for error_analysis.py measured-mode input guards (Phase 1-2)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.src.contracts_io import atomic_write_json, load_json, sha256_bytes  # noqa: E402
from ml.src.error_analysis import build_error_taxonomy  # noqa: E402
from ml.src.error_analysis import main as ea_main  # noqa: E402


def _fixture_inputs(tmp_path: Path) -> tuple[Path, Path, Path, list[str], dict[str, str]]:
    n = 10
    z = np.full((n, 77), -2.0, dtype=np.float64)
    y = np.array([0, 51, 41, 21, 51, 14, 0, 1, 2, 3], dtype=np.int64)
    pred = np.array([1, 52, 11, 49, 52, 23, 0, 1, 2, 3], dtype=np.int64)
    for i in range(n):
        z[i, pred[i]] = 3.0
    ids = [f"banking77:train:{i:05d}" for i in range(n)]
    acts = np.zeros(n, dtype=np.int8)
    oof_dir = tmp_path / "oof"
    oof_dir.mkdir()
    np.savez(oof_dir / "oof_logits.npz", logits=z, labels=y, ids=np.array(ids))
    act_npz = tmp_path / "acts.npz"
    np.savez(act_npz, outer_actions=acts)
    texts = {
        ids[0]: "help now",
        ids[1]: " ".join(["word"] * 30),
        ids[2]: "lost crd pls help urgently at station",
        ids[3]: "my pin is blocked after wrong attempts",
        ids[4]: "someone used my card without permission",
        ids[5]: "card reader failed on terminal today",
        ids[6]: "activate my card please",
        ids[7]: "check balance today",
        ids[8]: "order replacement card",
        ids[9]: "verify my identity now",
    }
    return oof_dir, act_npz, tmp_path / "out.json", ids, texts


def test_cli_measured_requires_texts_and_reproduces_nonzero_slices(tmp_path: Path) -> None:
    oof_dir, act_npz, out_json, ids, texts = _fixture_inputs(tmp_path)
    pol_path = ROOT / "contracts/routing_policy.json"

    # Missing --texts-json in measured mode must fail closed.
    with pytest.raises(ValueError, match="--texts-json is required"):
        ea_main(
            [
                "--oof",
                str(oof_dir),
                "--policy",
                str(pol_path),
                "--outer-actions",
                str(act_npz),
                "--provenance",
                "measured",
                "--out",
                str(out_json),
            ]
        )

    texts_path = tmp_path / "texts.json"
    hashes_path = tmp_path / "hashes.json"
    tok_path = tmp_path / "tok.json"
    atomic_write_json(texts_path, texts)
    atomic_write_json(hashes_path, {k: sha256_bytes(v.encode("utf-8")) for k, v in texts.items()})
    atomic_write_json(tok_path, {ids[1]: 140, ids[0]: 3})

    rc = ea_main(
        [
            "--oof",
            str(oof_dir),
            "--policy",
            str(pol_path),
            "--outer-actions",
            str(act_npz),
            "--texts-json",
            str(texts_path),
            "--text-hashes",
            str(hashes_path),
            "--token-counts-json",
            str(tok_path),
            "--provenance",
            "illustrative",
            "--out",
            str(out_json),
        ]
    )
    assert rc == 0
    doc = load_json(out_json)
    slices = {s["name"]: s["n"] for s in doc["slices"]}
    assert slices["short_le_5_tokens"] > 0
    assert slices["typo_slang_cue"] > 0
    assert slices["long_gt_p95_tokens"] > 0
    assert "long_truncated_input" in doc["family_counts"]
    assert all(r["text_preview"] is None for r in doc["records"])
    assert "someone used my card" not in json.dumps(doc)


def test_cli_near_duplicate_pair_added_to_gallery_without_raw_text(tmp_path: Path) -> None:
    oof_dir, act_npz, out_json, ids, texts = _fixture_inputs(tmp_path)
    # Force an exact normalized duplicate error pair on two high-index error rows.
    texts[ids[4]] = "card reader failed on terminal today!!!"
    texts[ids[5]] = "card reader failed on terminal today"
    texts_path = tmp_path / "texts_nd.json"
    atomic_write_json(texts_path, texts)
    rc = ea_main(
        [
            "--oof",
            str(oof_dir),
            "--policy",
            str(ROOT / "contracts/routing_policy.json"),
            "--outer-actions",
            str(act_npz),
            "--texts-json",
            str(texts_path),
            "--provenance",
            "illustrative",
            "--out",
            str(out_json),
        ]
    )
    assert rc == 0
    doc = load_json(out_json)
    reasons = [g["reason"] for g in doc["failure_gallery"]]
    assert any("Near-duplicate pair" in r for r in reasons)
    assert "card reader failed on terminal today" not in json.dumps(doc)


def test_measured_rejects_hash_mismatch_missing_extra_ids_and_bool_tokens(tmp_path: Path) -> None:
    lm = load_json(ROOT / "contracts/label_map.json")
    qm = load_json(ROOT / "contracts/queue_map.json")
    n = 9003
    ids = [f"banking77:train:{i:05d}" for i in range(n)]
    fold = np.arange(n) % 5
    from ml.src.contracts_io import sha256_json
    from ml.src.policy_core import build_queue_lookup, decide_vectorized, extract_signals

    contract = load_json(ROOT / "contracts/splits.json")
    contract["roles"]["train_fit"]["ids_sha256"] = sha256_json(ids)
    contract["folds"]["folds"] = [
        {"fold": k, "ids_sha256": sha256_json(ids[k::5])} for k in range(5)
    ]
    contract["folds"]["fold_assignment_sha256"] = sha256_json({str(k): ids[k::5] for k in range(5)})
    c_path = tmp_path / "synthetic_contract.json"
    atomic_write_json(c_path, contract)
    pol = load_json(ROOT / "contracts/routing_policy.json")
    y = np.concatenate((np.zeros(31, int), np.ones(37, int), 2 + np.arange(n - 68) % 75))
    z = np.zeros((n, 77))
    z[np.arange(n), y] = 12.0
    z[0, 2] = 15.0
    sig = extract_signals(z, temperature=1.0, queue_lookup=build_queue_lookup(lm["id2label"], qm))
    texts = {sid: f"synthetic text {i}" for i, sid in enumerate(ids)}
    base_kw = {
        "raw_logits": z,
        "labels": y,
        "ids": ids,
        "outer_actions": decide_vectorized(sig, pol),
        "temperature": 1.0,
        "energy_threshold": -6.0,
        "id2label": dict(lm["id2label"]),
        "queue_map": qm,
        "folds": fold,
        "per_fold_policies": dict.fromkeys(range(5), pol),
        "verify_replayed_actions": True,
        "contract_splits_path": c_path,
        "schema_path": ROOT / "contracts/schemas/error_taxonomy.schema.json",
        "git_sha": "0" * 40,
        "config_sha256": "a" * 64,
        "policy_sha256": "b" * 64,
        "provenance": "measured",
    }

    # Missing ID in texts_by_id.
    missing_tx = dict(texts)
    missing_tx.pop(ids[0])
    with pytest.raises(ValueError, match="missing=1"):
        build_error_taxonomy(**base_kw, texts_by_id=missing_tx)

    # Extra ID in texts_by_id.
    extra_tx = {**texts, "banking77:train:99999": "extra"}
    with pytest.raises(ValueError, match="extra=1"):
        build_error_taxonomy(**base_kw, texts_by_id=extra_tx)

    # Hash mismatch.
    bad_hashes = {k: sha256_bytes(v.encode("utf-8")) for k, v in texts.items()}
    bad_hashes[ids[0]] = "0" * 64
    with pytest.raises(ValueError, match="Text SHA-256 mismatch"):
        build_error_taxonomy(**base_kw, texts_by_id=texts, text_hashes_by_id=bad_hashes)

    # Boolean token count rejected.
    with pytest.raises(ValueError, match="bool rejected"):
        build_error_taxonomy(
            **base_kw,
            texts_by_id=texts,
            token_counts_by_id={ids[0]: True},  # type: ignore[dict-item]
        )

    # Negative token count rejected.
    with pytest.raises(ValueError, match="non-negative integer"):
        build_error_taxonomy(**base_kw, texts_by_id=texts, token_counts_by_id={ids[0]: -1})

    # Synthetic/illustrative fixture remains usable without texts_by_id.
    oof_dir, _act_npz, _out, s_ids, _s_texts = _fixture_inputs(tmp_path)
    with np.load(oof_dir / "oof_logits.npz", allow_pickle=False) as ar:
        sz, sy = ar["logits"], ar["labels"]
    ill = build_error_taxonomy(
        raw_logits=sz,
        labels=sy,
        ids=s_ids,
        outer_actions=np.zeros(len(s_ids), dtype=np.int8),
        temperature=1.0,
        energy_threshold=-2.0,
        id2label=dict(lm["id2label"]),
        queue_map=qm,
        schema_path=ROOT / "contracts/schemas/error_taxonomy.schema.json",
        git_sha="0" * 40,
        config_sha256="a" * 64,
        policy_sha256="b" * 64,
        provenance="illustrative",
    )
    assert ill["provenance"] == "illustrative"
