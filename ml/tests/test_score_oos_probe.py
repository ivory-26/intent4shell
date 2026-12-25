"""Offline unit, spy, boundary, and Phase D replay tests for ml/src/score_oos_probe.py."""

from __future__ import annotations

import hashlib
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from ml.src.config import load_training_config
from ml.src.contracts_io import (
    EXPECTED_NUM_LABELS,
    atomic_write_json,
    load_json,
    sha256_file,
    validate_label_map,
)
from ml.src.eval_metrics import compute_oos_auroc, select_label_smoothing_from_auroc
from ml.src.oos_probe import load_oos_probe, probe_file_sha256, split_oos_probe
from ml.src.score_oos_probe import (
    _load_and_score_cpu_checkpoint,
    score_models_and_decide_ls,
    validate_and_split_probe_calib,
    validate_rung1_manifest_and_configs,
)
from ml.src.train_data import PINNED_TRAIN_SHA, TextExample
from ml.src.train_fold import make_run_key

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIGS = REPO_ROOT / "ml" / "configs"
PROBE_CSV = REPO_ROOT / "ml" / "probes" / "oos_probe.csv"
LABEL_MAP = REPO_ROOT / "contracts" / "label_map.json"
SPLIT_SHA = "1" * 64
GIT_SHA = "4" * 40
SRC_SHA = "6" * 64


def _r1_configs() -> list[Any]:
    return [
        load_training_config(CONFIGS / "rung1_ls0.yaml"),
        load_training_config(CONFIGS / "rung1_llrd_ls.yaml"),
        load_training_config(CONFIGS / "rung1_ls10.yaml"),
    ]


def _make_manifest(
    tmp_path: Path,
    cfgs: list[Any],
    *,
    split_sha: str = SPLIT_SHA,
    best_epoch: int = 3,
    smoke: bool = False,
) -> list[dict[str, Any]]:
    entries = []
    for cfg in cfgs:
        key = make_run_key(cfg, fold=None, split_manifest_sha256=split_sha)
        run_key = f"train_{key}"
        rdir = tmp_path / run_key
        rdir.mkdir(parents=True, exist_ok=True)
        ckpt = rdir / "checkpoint_best.pt"
        ckpt.write_bytes(f"ckpt-{cfg.name}".encode())
        csha = sha256_file(ckpt)
        atomic_write_json(rdir / "checkpoint_best.pt.sha256.json", {"sha256": csha})
        summary = {
            "run_key": run_key,
            "rung": 1,
            "name": cfg.name,
            "fold": None,
            "seed": 42,
            "config_hash": cfg.config_hash,
            "best_epoch": best_epoch,
            "smoke": smoke,
            "n_fit": 9003,
            "n_eval": 1000,
            "epochs_completed": cfg.epochs,
            "best_val_loss": 1.0,
            "history": [
                {
                    "epoch": epoch,
                    "rung": 1,
                    "seed": 42,
                    "fold": None,
                    "config_hash": cfg.config_hash,
                    "status": "measured",
                    "val_loss": float(cfg.epochs + 1 - epoch),
                }
                for epoch in range(1, cfg.epochs + 1)
            ],
            "provenance_hashes": {
                "run_key": run_key,
                "config_hash": cfg.config_hash,
                "split_manifest_sha256": split_sha,
                "train_parquet_sha256": PINNED_TRAIN_SHA,
                "git_sha": GIT_SHA,
                "source_digest_sha256": SRC_SHA,
            },
        }
        atomic_write_json(rdir / "summary.json", summary)
        entries.append(
            {
                "run_key": run_key,
                "run_dir": str(rdir),
                "config_hash": cfg.config_hash,
                "best_epoch": best_epoch,
                "expected_checkpoint_sha256": csha,
            }
        )
    return entries


def test_cli_help_works_without_torch_or_network() -> None:
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "ml/src/score_oos_probe.py"), "--help"],
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert proc.returncode == 0
    assert "--runs-manifest" in proc.stdout
    assert "--expected-calib-ids-sha256" in proc.stdout
    assert "probe_eval" not in proc.stdout.split("usage:")[-1].split("--")[0]


def test_validate_rung1_manifest_accepts_three_and_rejects_bad_variants(tmp_path: Path) -> None:
    cfgs = _r1_configs()
    entries = _make_manifest(tmp_path, cfgs)
    runs = validate_rung1_manifest_and_configs(entries, cfgs, expected_split_sha=SPLIT_SHA)
    assert [r["label_smoothing"] for r in runs] == [0.0, 0.05, 0.10]

    # Duplicate LS / missing variant
    with pytest.raises(ValueError, match="Duplicate config hash"):
        validate_rung1_manifest_and_configs(
            entries, [cfgs[0], cfgs[0], cfgs[2]], expected_split_sha=SPLIT_SHA
        )

    # Wrong split hash
    bad_split = _make_manifest(tmp_path / "bs", cfgs, split_sha="9" * 64)
    with pytest.raises(ValueError, match="Split manifest hash mismatch"):
        validate_rung1_manifest_and_configs(bad_split, cfgs, expected_split_sha=SPLIT_SHA)

    # Smoke rejected
    smoke_e = _make_manifest(tmp_path / "sm", cfgs, smoke=True)
    with pytest.raises(ValueError, match="non-smoke"):
        validate_rung1_manifest_and_configs(smoke_e, cfgs, expected_split_sha=SPLIT_SHA)

    # Config hash mismatch
    entries_bad_cfg = [dict(entries[0], config_hash="0" * 64), entries[1], entries[2]]
    with pytest.raises(ValueError, match="Config hash mismatch"):
        validate_rung1_manifest_and_configs(entries_bad_cfg, cfgs, expected_split_sha=SPLIT_SHA)

    # Best epoch mismatch
    entries_bad_ep = [dict(entries[0], best_epoch=2), entries[1], entries[2]]
    with pytest.raises(ValueError, match="Best epoch mismatch"):
        validate_rung1_manifest_and_configs(entries_bad_ep, cfgs, expected_split_sha=SPLIT_SHA)


@pytest.mark.parametrize(
    "mistake",
    ["swap", "duplicate", "short", "epoch", "wrong_key", "wrong_config", "missing_config"],
)
def test_rung1_identity_is_bound_to_measured_history(tmp_path: Path, mistake: str) -> None:
    cfgs = _r1_configs()
    entries = _make_manifest(tmp_path, cfgs)
    path = Path(entries[0]["run_dir"]) / "summary.json"
    summary = load_json(path)
    if mistake == "swap":
        # A stale manifest and summary can agree while the checkpoint belongs to a different LS.
        for i in (0, 1):
            target = Path(entries[i]["run_dir"]) / "summary.json"
            row = load_json(target)
            row["config_hash"] = entries[i]["config_hash"] = cfgs[1 - i].config_hash
            atomic_write_json(target, row)
    else:
        if mistake == "duplicate":
            entries[0]["expected_checkpoint_sha256"] = entries[1]["expected_checkpoint_sha256"]
        elif mistake == "short":
            summary["epochs_completed"] = 1
        elif mistake == "epoch":
            summary["best_epoch"] = entries[0]["best_epoch"] = 1
        elif mistake == "wrong_key":
            summary["provenance_hashes"]["run_key"] = entries[1]["run_key"]
        elif mistake == "wrong_config":
            summary["provenance_hashes"]["config_hash"] = cfgs[1].config_hash
        else:
            del summary["provenance_hashes"]["config_hash"]
        atomic_write_json(path, summary)
    with pytest.raises(ValueError):
        validate_rung1_manifest_and_configs(entries, cfgs, expected_split_sha=SPLIT_SHA)


def test_probe_split_excludes_eval_and_checks_hashes() -> None:
    csv_sha = probe_file_sha256(PROBE_CSV)
    rows = load_oos_probe(PROBE_CSV)
    calib, eval_rows, meta = split_oos_probe(rows, seed=42, calib_fraction=0.5)
    eval_ids = {r["id"] for r in eval_rows}

    got_calib, pmeta = validate_and_split_probe_calib(
        PROBE_CSV,
        expected_probe_sha256=csv_sha,
        expected_calib_ids_sha256=meta["calib_ids_sha256"],
    )
    assert len(got_calib) == len(calib)
    assert not ({r["id"] for r in got_calib} & eval_ids)
    assert pmeta["probe_eval_scored"] is False and pmeta["probe_eval_tokenized"] is False

    with pytest.raises(ValueError, match="CSV SHA-256 mismatch"):
        validate_and_split_probe_calib(
            PROBE_CSV,
            expected_probe_sha256="0" * 64,
            expected_calib_ids_sha256=meta["calib_ids_sha256"],
        )
    with pytest.raises(ValueError, match="calib ID hash mismatch"):
        validate_and_split_probe_calib(
            PROBE_CSV, expected_probe_sha256=csv_sha, expected_calib_ids_sha256="0" * 64
        )


def test_score_models_spies_no_eval_and_rejects_bad_logits_or_label_order(tmp_path: Path) -> None:
    cfgs = _r1_configs()
    entries = _make_manifest(tmp_path, cfgs)
    runs = validate_rung1_manifest_and_configs(entries, cfgs, expected_split_sha=SPLIT_SHA)
    id2label = validate_label_map(load_json(LABEL_MAP))
    names = [id2label[str(i)] for i in range(EXPECTED_NUM_LABELS)]
    rows = load_oos_probe(PROBE_CSV)
    calib, eval_rows, meta = split_oos_probe(rows, seed=42, calib_fraction=0.5)
    eval_ids = {r["id"] for r in eval_rows}
    val_ex = [TextExample(id=f"banking77:train:{i:05d}", text="x", label=i % 77) for i in range(20)]
    seen_ids: list[str] = []

    rng = np.random.default_rng(7)

    def _spy_scorer(run: dict[str, Any], vex: Any, crows: Any) -> dict[str, np.ndarray]:
        for r in crows:
            assert r["id"] not in eval_ids
            seen_ids.append(r["id"])
        # Higher energy for OOS than ID
        id_z = rng.normal(0.0, 2.0, size=(len(vex), EXPECTED_NUM_LABELS)).astype(np.float32) + 2.0
        oos_z = rng.normal(0.0, 1.0, size=(len(crows), EXPECTED_NUM_LABELS)).astype(np.float32)
        return {"val_logits": id_z, "calib_logits": oos_z, "label_names": names}

    pmeta = {
        "probe_csv_sha256": probe_file_sha256(PROBE_CSV),
        "probe_calib_ids_sha256": meta["calib_ids_sha256"],
    }
    res = score_models_and_decide_ls(
        runs,
        val_examples=val_ex,
        calib_rows=calib,
        id2label=id2label,
        scorer_fn=_spy_scorer,
        split_manifest_sha256=SPLIT_SHA,
        probe_meta=pmeta,
        scorer_git_sha=GIT_SHA,
        scorer_source_digest=SRC_SHA,
    )
    assert len(seen_ids) == 3 * len(calib)
    assert res["probe_eval_scored"] is False and res["test_accessed"] is False
    assert res["decision"]["selected_label_smoothing"] in (0.0, 0.05)

    # Wrong label order rejected
    with pytest.raises(ValueError, match="Label order mismatch"):
        score_models_and_decide_ls(
            runs,
            val_examples=val_ex,
            calib_rows=calib,
            id2label=id2label,
            scorer_fn=lambda r, v, c: {
                "val_logits": np.zeros((len(v), 77), dtype=np.float32),
                "calib_logits": np.zeros((len(c), 77), dtype=np.float32),
                "label_names": list(reversed(names)),
            },
            split_manifest_sha256=SPLIT_SHA,
            probe_meta=pmeta,
            scorer_git_sha=GIT_SHA,
            scorer_source_digest=SRC_SHA,
        )

    # Non-finite logits rejected
    bad_z = np.zeros((len(calib), 77), dtype=np.float32)
    bad_z[0, 0] = np.nan
    with pytest.raises(ValueError, match="Non-finite logits"):
        score_models_and_decide_ls(
            runs,
            val_examples=val_ex,
            calib_rows=calib,
            id2label=id2label,
            scorer_fn=lambda r, v, c: {
                "val_logits": np.zeros((len(v), 77), dtype=np.float32),
                "calib_logits": bad_z,
                "label_names": names,
            },
            split_manifest_sha256=SPLIT_SHA,
            probe_meta=pmeta,
            scorer_git_sha=GIT_SHA,
            scorer_source_digest=SRC_SHA,
        )


def test_exact_ls_decision_boundary() -> None:
    assert (
        select_label_smoothing_from_auroc({0.0: 0.90, 0.05: 0.89, 0.10: 0.91})[
            "selected_label_smoothing"
        ]
        == 0.05
    )
    assert (
        select_label_smoothing_from_auroc({0.0: 0.90, 0.05: 0.889999, 0.10: 0.91})[
            "selected_label_smoothing"
        ]
        == 0.0
    )


def test_bad_checkpoint_hash_rejected_before_deserialization(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("torch")
    import torch

    called = {"load": False}

    def _forbid_load(*_a: Any, **_k: Any) -> Any:
        called["load"] = True
        raise AssertionError("torch.load must never run on hash mismatch!")

    monkeypatch.setattr(torch, "load", _forbid_load)
    cfgs = _r1_configs()
    entries = _make_manifest(tmp_path, cfgs)
    runs = validate_rung1_manifest_and_configs(entries, cfgs, expected_split_sha=SPLIT_SHA)
    runs[0]["ckpt_path"].write_bytes(b"tampered")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        _load_and_score_cpu_checkpoint(
            runs[0],
            val_examples=[],
            calib_rows=[],
            id2label=validate_label_map(load_json(LABEL_MAP)),
            cache_dir=tmp_path,
        )
    assert called["load"] is False


def test_replay_saved_phase_d_logits_if_present() -> None:
    p_dir = REPO_ROOT / "tmp/issue-3/phase-d-out/phase_d_oos_logits"
    val_map = {
        0.0: REPO_ROOT
        / "tmp/issue-3/batch1-out/batch1_runs/train_r1_rung1_ls0_full_4439c54c00f5/val_logits/epoch_3_val_logits.npz",
        0.05: REPO_ROOT
        / "tmp/issue-3/batch1-out/batch1_runs/train_r1_rung1_llrd_ls_full_6cd7ccf70be3/val_logits/epoch_3_val_logits.npz",
        0.10: REPO_ROOT
        / "tmp/issue-3/batch1-out/batch1_runs/train_r1_rung1_ls10_full_3fa358eb0bf2/val_logits/epoch_3_val_logits.npz",
    }
    oos_map = {
        0.0: p_dir / "rung1_ls0_probe_calib_logits.npz",
        0.05: p_dir / "rung1_llrd_ls_probe_calib_logits.npz",
        0.10: p_dir / "rung1_ls10_probe_calib_logits.npz",
    }
    if not all(p.is_file() for p in (*val_map.values(), *oos_map.values())):
        pytest.skip("Saved Phase D arrays not present in this checkout")

    aurocs: dict[float, float] = {}
    for ls in (0.0, 0.05, 0.10):
        with (
            np.load(val_map[ls], allow_pickle=False) as va,
            np.load(oos_map[ls], allow_pickle=False) as oa,
        ):
            aurocs[ls] = float(compute_oos_auroc(va["logits"], oa["probe_calib_logits"])["auroc"])
    assert round(aurocs[0.0], 6) == 0.986082
    assert round(aurocs[0.05], 6) == 0.987045
    assert round(aurocs[0.10], 6) == 0.987300
    assert select_label_smoothing_from_auroc(aurocs)["selected_label_smoothing"] == 0.05
    assert (
        hashlib.sha256(PROBE_CSV.read_bytes()).hexdigest()
        == "24405fccd01b6b977f658c56d6d7576f2f156076689240d01d003753867ea7b1"
    )


def test_cli_main_end_to_end_with_spies_and_output_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import ml.src.score_oos_probe as sop

    cfgs = _r1_configs()
    entries = _make_manifest(tmp_path / "runs", cfgs)
    manifest_p = tmp_path / "r1_manifest.json"
    atomic_write_json(manifest_p, {"runs": entries})
    id2label = validate_label_map(load_json(LABEL_MAP))
    names = [id2label[str(i)] for i in range(EXPECTED_NUM_LABELS)]
    rows = load_oos_probe(PROBE_CSV)
    _calib, _eval, meta = split_oos_probe(rows, seed=42, calib_fraction=0.5)
    csv_sha = probe_file_sha256(PROBE_CSV)
    val_ex = [
        TextExample(id=f"banking77:train:{i:05d}", text="ok", label=i % 77) for i in range(10)
    ]

    class _FakeLoader:
        split_manifest_sha256 = SPLIT_SHA

        def load_examples(self, purpose: str, _reader: Any) -> list[dict[str, Any]]:
            assert purpose == "epoch_choice"
            return [{"id": ex.id, "text": ex.text, "label": ex.label} for ex in val_ex]

    monkeypatch.setattr(
        sop, "load_verified_contracts_and_loader", lambda **_kw: (id2label, {}, _FakeLoader())
    )
    monkeypatch.setattr(
        sop,
        "load_train_index",
        lambda **_kw: ({ex.id: ex for ex in val_ex}, PINNED_TRAIN_SHA),
    )
    monkeypatch.setattr(
        sop,
        "_load_and_score_cpu_checkpoint",
        lambda run, val_examples, calib_rows, **_kw: {
            "val_logits": np.ones((len(val_examples), 77), dtype=np.float32),
            "calib_logits": np.zeros((len(calib_rows), 77), dtype=np.float32),
            "label_names": names,
        },
    )

    out_p = tmp_path / "out_diag.json"
    argv = [
        "--runs-manifest",
        str(manifest_p),
        "--configs",
        str(CONFIGS / "rung1_ls0.yaml"),
        str(CONFIGS / "rung1_llrd_ls.yaml"),
        str(CONFIGS / "rung1_ls10.yaml"),
        "--probe-csv",
        str(PROBE_CSV),
        "--expected-probe-sha256",
        csv_sha,
        "--expected-calib-ids-sha256",
        meta["calib_ids_sha256"],
        "--out",
        str(out_p),
    ]
    assert sop.main(argv) == 0
    rep = load_json(out_p)
    assert rep["decision"]["selected_label_smoothing"] == 0.05
    assert rep["probe_eval_scored"] is False and rep["test_accessed"] is False

    # Refuse overwrite
    with pytest.raises(FileExistsError):
        sop.main(argv)

    # Refuse input collision
    with pytest.raises(ValueError, match="collides with input"):
        sop.main([*argv[:-1], str(manifest_p)])

    # Even a hash-matching probe must be disjoint from the pinned training source.
    duplicate = TextExample(id=val_ex[0].id, text=_calib[0]["text"], label=0)
    monkeypatch.setattr(
        sop, "load_train_index", lambda **kw: ({duplicate.id: duplicate}, PINNED_TRAIN_SHA)
    )
    monkeypatch.setattr(
        sop, "_load_and_score_cpu_checkpoint", lambda *a, **kw: pytest.fail("inference ran")
    )
    blocked = tmp_path / "blocked.json"
    with pytest.raises(ValueError, match="overlaps training"):
        sop.main([*argv[:-1], str(blocked)])
    assert not blocked.exists()


def test_real_cpu_checkpoint_scores_offline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Use real serialization, both digest checks and a tiny DistilBERT forward pass."""
    torch = pytest.importorskip("torch")
    import transformers as hf

    from ml.src.checkpointing import save_atomic_epoch_checkpoint

    cfgs = _r1_configs()
    entries = _make_manifest(tmp_path, cfgs)
    runs = validate_rung1_manifest_and_configs(entries, cfgs, expected_split_sha=SPLIT_SHA)
    run = runs[0]
    labels = validate_label_map(load_json(LABEL_MAP))
    config = hf.DistilBertConfig(
        vocab_size=32,
        dim=16,
        hidden_dim=32,
        n_layers=1,
        n_heads=2,
        max_position_embeddings=32,
        num_labels=77,
        id2label={int(i): name for i, name in labels.items()},
        label2id={name: int(i) for i, name in labels.items()},
    )
    source = hf.DistilBertForSequenceClassification(config)
    with torch.no_grad():
        source.classifier.weight.zero_()
        source.classifier.bias.copy_(torch.arange(77, dtype=torch.float32))
    payload = {
        "epoch": run["best_epoch"],
        "best_epoch": run["best_epoch"],
        "provenance_hashes": run["provenance_hashes"],
        "model_state_dict": source.state_dict(),
    }
    saved = save_atomic_epoch_checkpoint(run["run_dir"], payload=payload, is_best=True)
    run["expected_checkpoint_sha256"] = saved["best_sha256"]

    class Tokenizer:
        pad_token_id = 0

        def __call__(self, texts, **kwargs):
            ids = [[1] + [2] * len(text.split()) + [3] for text in texts]
            return {"input_ids": ids, "attention_mask": [[1] * len(x) for x in ids]}

    def check_forward(module, inputs, output):
        assert not module.training and torch.is_inference_mode_enabled()
        assert output.logits.device.type == "cpu" and output.logits.dtype == torch.float32

    def new_model(*args, **kwargs):
        fresh = hf.DistilBertForSequenceClassification(config)
        fresh.register_forward_hook(check_forward)
        return fresh

    # Replace network factories only. The loader, state dict and forward pass are real.
    monkeypatch.setattr(hf.AutoTokenizer, "from_pretrained", lambda *a, **kw: Tokenizer())
    monkeypatch.setattr(hf.AutoModelForSequenceClassification, "from_pretrained", new_model)
    output = _load_and_score_cpu_checkpoint(
        run,
        val_examples=[
            TextExample(id="a", text="one", label=1),
            TextExample(id="b", text="two words", label=2),
        ],
        calib_rows=[{"id": "c", "text": "example"}],
        id2label=labels,
        cache_dir=tmp_path,
    )
    for key, n in (("val_logits", 2), ("calib_logits", 1)):
        np.testing.assert_array_equal(output[key], np.tile(np.arange(77), (n, 1)))
    assert output["label_names"] == [labels[str(i)] for i in range(77)]
