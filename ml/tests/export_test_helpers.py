"""Shared offline synthetic fixture builders for Issue #6 export guard & orchestrator tests."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.src import export_orchestrator as ex  # noqa: E402
from ml.src.contracts_io import load_json, sha256_file, sha256_json  # noqa: E402


def make_descriptor(
    tmp_path: Path,
    id2label: dict[str, str],
    *,
    model_name: str = "tuned",
    fold: int = 1,
    run_key: str = "train_r3_synth_fold1",
    ckpt_bytes: bytes = b"synthetic-checkpoint-bytes-f1",
) -> dict:
    ckpt = tmp_path / f"{model_name}_f{fold}.bin"
    ckpt.write_bytes(ckpt_bytes)
    tok_dir = tmp_path / "tokenizer"
    tok_dir.mkdir(exist_ok=True)
    tok_hashes = {}
    for fname in ex.REQUIRED_TOKENIZER_FILES:
        fp = tok_dir / fname
        if not fp.exists():
            fp.write_text("{}", encoding="utf-8")
        tok_hashes[fname] = sha256_file(fp)
    return {
        "model_name": model_name,
        "fold": fold,
        "run_key": run_key,
        "base_model": ex.PINNED_BASE_MODEL,
        "base_model_revision": ex.PINNED_BASE_REVISION,
        "checkpoint_path": str(ckpt),
        "checkpoint_sha256": sha256_file(ckpt),
        "tokenizer_dir": str(tok_dir),
        "tokenizer_files_sha256": tok_hashes,
        "id2label": id2label,
    }


def make_approval(
    desc: dict,
    *,
    model_version: str,
    training_rung: int,
    label_map_sha: str,
    split_sha: str,
    config_sha: str,
) -> dict:
    return {
        "status": "approved",
        "approved_by": "synthetic-owner",
        "model_name": desc["model_name"],
        "model_version": model_version,
        "training_rung": training_rung,
        "fold": desc["fold"],
        "run_key": desc["run_key"],
        "selection": "fixed_final",
        "configured_epochs": 3,
        "epochs_completed": 3,
        "best_epoch": 3,
        "checkpoint_sha256": desc["checkpoint_sha256"],
        "config_sha256": config_sha,
        "split_manifest_sha256": split_sha,
        "label_map_sha256": label_map_sha,
        "base_model": ex.PINNED_BASE_MODEL,
        "base_model_revision": ex.PINNED_BASE_REVISION,
        "tokenizer_files_sha256": dict(desc["tokenizer_files_sha256"]),
    }


def make_contracts(
    tmp_path: Path, val_ids: list[str], oof_ids: list[str], folds: np.ndarray
) -> tuple[Path, dict]:
    synth_c = tmp_path / "contracts"
    (synth_c / "schemas").mkdir(parents=True, exist_ok=True)
    for rel in (
        "label_map.json",
        "queue_map.json",
        "schemas/active_model.schema.json",
        "schemas/routing_policy.schema.json",
    ):
        (synth_c / rel).write_text(
            (ROOT / "contracts" / rel).read_text(encoding="utf-8"), encoding="utf-8"
        )
    sp = load_json(ROOT / "contracts/splits.json")
    sp["roles"]["val"]["ids_sha256"] = sha256_json(val_ids)
    sp["roles"]["train_fit"]["ids_sha256"] = sha256_json(oof_ids)
    sp["folds"]["folds"] = [
        {
            "fold": k,
            "ids_sha256": sha256_json(
                [oof_ids[i] for i in range(len(oof_ids)) if int(folds[i]) == k]
            ),
        }
        for k in range(5)
    ]
    sp["split_manifest_sha256"] = "d" * 64
    (synth_c / "splits.json").write_text(json.dumps(sp), encoding="utf-8")
    return synth_c, sp


def make_policy(
    path: Path,
    *,
    model_version: str = "tuned-rung3-synth",
    provenance: str = "measured",
    split_sha: str | None = "d" * 64,
    fit_source: str = "oof",
    temp: float = 0.5,
    energy_temp: float = 1.0,
    energy_q: float = 0.95,
    runtime: str | None = None,
    bad_tier_order: bool = False,
) -> Path:
    doc = load_json(ROOT / "contracts/routing_policy.json")
    doc["model_version"] = model_version
    doc["provenance"] = provenance
    doc["calibration"]["temperature"] = temp
    doc["calibration"]["fit_source"] = fit_source
    doc["calibration"]["fit_split"] = "train_fit"
    doc["oos_guardrail"]["energy_temperature"] = energy_temp
    doc["oos_guardrail"]["threshold_quantile"] = energy_q
    doc["oos_guardrail"]["energy_threshold"] = -4.0
    doc["splits"]["split_manifest_sha256"] = split_sha
    if bad_tier_order:
        doc["tier_thresholds"]["HIGH"]["assist_min_p1"] = 0.9
        doc["tier_thresholds"]["HIGH"]["auto_min_p1"] = 0.4
    if runtime is not None:
        doc["runtime"] = runtime
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc), encoding="utf-8")
    return path


def make_policy_runtime_rec(
    pol_path: Path,
    *,
    runtime: str,
    model_name: str,
    model_version: str,
    model_sha: str,
    graph_sha: str,
    split_sha: str,
    oof_sha: str,
) -> dict:
    return {
        "policy_sha256": sha256_file(pol_path),
        "runtime": runtime,
        "model_name": model_name,
        "model_version": model_version,
        "model_sha256": model_sha,
        "graph_sha256": graph_sha,
        "split_manifest_sha256": split_sha,
        "provenance": "measured",
        "fit_inputs": {
            "fit_source": "oof",
            "fit_split": "train_fit",
            "oof_artifact_sha256": oof_sha,
        },
    }


def make_five_fold_oof_bundle(
    work_dir: Path,
    label_names: list[str],
    *,
    serving_fold: int = 1,
    serving_ckpt_sha: str,
    serving_graph_sha: str,
    n_rows: int = 20,
) -> tuple[dict, str, dict[str, str], dict[str, int], Path]:
    work_dir.mkdir(parents=True, exist_ok=True)
    ids = [f"banking77:train:{i:05d}" for i in range(n_rows)]
    folds = np.arange(n_rows, dtype=np.int64) % 5
    z = np.zeros((n_rows, 77), dtype=np.float32)
    z[:, 0] = 4.0
    for i in range(n_rows):
        z[i, i % 7] += 0.25
    y = np.arange(n_rows, dtype=np.int64) % 77
    pooled_path = work_dir / "pooled_oof.npz"
    np.savez(
        pooled_path,
        logits=z,
        labels=y,
        ids=np.array(ids),
        folds=folds,
        label_names=np.array(label_names),
    )
    fold_hashes = {
        str(k): sha256_json([ids[i] for i in range(n_rows) if int(folds[i]) == k]) for k in range(5)
    }
    fold_records: dict[str, dict] = {}
    fold_ckpts: dict[str, str] = {}
    fold_graphs: dict[str, str] = {}
    for k in range(5):
        idxs = [i for i in range(n_rows) if int(folds[i]) == k]
        k_ids = [ids[i] for i in idxs]
        k_fit = [ids[i] for i in range(n_rows) if int(folds[i]) != k]
        fp = work_dir / f"fold_{k}.npz"
        np.savez(
            fp,
            logits=z[idxs],
            labels=y[idxs],
            ids=np.array(k_ids),
            label_names=np.array(label_names),
        )
        ckpt_sha = serving_ckpt_sha if k == serving_fold else f"{k + 1}" * 64
        graph_sha = serving_graph_sha if k == serving_fold else f"{k + 6:x}" * 64
        fold_ckpts[str(k)] = ckpt_sha
        fold_graphs[str(k)] = graph_sha
        fold_records[str(k)] = {
            "fold": k,
            "run_key": f"train_r3_synth_fold{k}",
            "checkpoint_sha256": ckpt_sha,
            "graph_sha256": graph_sha,
            "fit_ids_sha256": sha256_json(k_fit),
            "holdout_ids_sha256": fold_hashes[str(k)],
            "predictions_npz_path": str(fp),
            "predictions_sha256": sha256_file(fp),
        }
    labels_by_id = {ids[i]: int(y[i]) for i in range(n_rows)}
    prov = {
        "runtime": "onnx_int8",
        "split": "train_fit",
        "n_rows": n_rows,
        "n_folds": 5,
        "model_sha256": serving_ckpt_sha,
        "graph_sha256": serving_graph_sha,
        "oof_artifact_path": str(pooled_path),
        "oof_artifact_sha256": sha256_file(pooled_path),
        "fold_checkpoint_sha256s": fold_ckpts,
        "fold_graph_sha256s": fold_graphs,
        "fold_records": fold_records,
    }
    return prov, sha256_json(ids), fold_hashes, labels_by_id, pooled_path


def make_graph_callback(
    blob: bytes, *, bad_sha: bool = False, bad_sig: bool = False, head_ok: object = True
):
    def _fn(_src: Path, dst: Path) -> dict:
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(blob)
        return {
            "head_check": {"passed": head_ok},
            "graph_sha256": ("0" * 64) if bad_sha else sha256_file(dst),
            "input_names": ["wrong"] if bad_sig else ["input_ids", "attention_mask"],
            "output_names": ["logits"],
        }

    return _fn


def make_replay(
    *,
    fp32_bytes: bytes,
    int8_bytes: bytes | None,
    val_ids: list[str],
    labels: np.ndarray,
    label_map_sha: str,
    tok_hashes: dict[str, str],
    fp32_logits: np.ndarray,
    int8_logits: np.ndarray | None,
) -> dict:
    return {
        "fp32_graph_sha256": hashlib.sha256(fp32_bytes).hexdigest(),
        "int8_graph_sha256": hashlib.sha256(int8_bytes).hexdigest()
        if int8_bytes is not None
        else None,
        "val_ids_sha256": sha256_json(val_ids),
        "labels_sha256": sha256_json(np.asarray(labels, dtype=np.int64).tolist()),
        "label_map_sha256": label_map_sha,
        "tokenizer_files_sha256": dict(tok_hashes),
        "fp32_logits_sha256": sha256_json(np.asarray(fp32_logits, dtype=np.float64).tolist()),
        "int8_logits_sha256": sha256_json(np.asarray(int8_logits, dtype=np.float64).tolist())
        if int8_logits is not None
        else None,
    }
