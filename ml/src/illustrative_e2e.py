"""Isolated illustrative two-model end-to-end bundle rehearsal (Issue #6).

ALWAYS produces provenance="illustrative" and test_eval_count=0 inside fresh temp storage.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

if __package__ in (None, ""):
    from bundle_manifest import build_root_artifact_manifest, verify_root_artifact_manifest
    from contracts_io import load_json, sha256_file, sha256_json
    from export_orchestrator import run_fixture_export_for_tests
    from policy_core import build_queue_lookup
    from report_ablation import build_ablation_table, write_ablation_table
    from report_eval_summary import EXPECTED_NUM_LABELS, build_eval_summary, write_eval_summary
    from report_logits import build_validation_logits, write_validation_logits_pair
else:
    from .bundle_manifest import build_root_artifact_manifest, verify_root_artifact_manifest
    from .contracts_io import load_json, sha256_file, sha256_json
    from .export_orchestrator import run_fixture_export_for_tests
    from .policy_core import build_queue_lookup
    from .report_ablation import build_ablation_table, write_ablation_table
    from .report_eval_summary import EXPECTED_NUM_LABELS, build_eval_summary, write_eval_summary
    from .report_logits import build_validation_logits, write_validation_logits_pair


def run_illustrative_e2e_bundle(*, out_dir: Path, contract_root: Path) -> dict[str, Any]:
    """Run an isolated synthetic two-model illustrative bundle rehearsal (always illustrative)."""

    lm = load_json(contract_root / "label_map.json")
    qm = load_json(contract_root / "queue_map.json")
    id2label = dict(lm["id2label"])
    ql = build_queue_lookup(id2label, qm)
    rng = np.random.default_rng(42)
    n = 12
    ids = [f"synth:val:{i:04d}" for i in range(n)]
    y = np.arange(n, dtype=np.int64) % EXPECTED_NUM_LABELS
    zb = rng.normal(0.0, 0.2, size=(n, EXPECTED_NUM_LABELS))
    zt = rng.normal(0.0, 0.2, size=(n, EXPECTED_NUM_LABELS))
    for i in range(n):
        zb[i, y[i]] += 3.0
        zt[i, y[i]] += 4.5

    synth_c = out_dir / "_synth_contracts"
    (synth_c / "schemas").mkdir(parents=True, exist_ok=True)
    for rel in (
        "label_map.json",
        "queue_map.json",
        "routing_policy.json",
        "schemas/active_model.schema.json",
        "schemas/routing_policy.schema.json",
    ):
        (synth_c / rel).write_bytes((contract_root / rel).read_bytes())
    sp = load_json(contract_root / "splits.json")
    sp["roles"]["val"]["ids_sha256"] = sha256_json(ids)
    (synth_c / "splits.json").write_text(json.dumps(sp), encoding="utf-8")

    pol_dir = out_dir / "policy"
    pol_dir.mkdir(parents=True, exist_ok=True)
    base_pol = load_json(contract_root / "routing_policy.json")
    base_pol.update({"model_version": "baseline-illustrative", "provenance": "illustrative"})
    base_pol["calibration"]["temperature"] = 1.0
    base_pol["oos_guardrail"]["energy_threshold"] = -2.0
    tuned_pol = load_json(contract_root / "routing_policy.json")
    tuned_pol.update({"model_version": "tuned-illustrative", "provenance": "illustrative"})
    tuned_pol["calibration"]["temperature"] = 0.8
    tuned_pol["oos_guardrail"]["energy_threshold"] = -2.5
    (pol_dir / "routing_policy.baseline.json").write_text(
        json.dumps(base_pol, indent=2) + "\n", encoding="utf-8"
    )
    (pol_dir / "routing_policy.tuned.json").write_text(
        json.dumps(tuned_pol, indent=2) + "\n", encoding="utf-8"
    )

    tok_src = out_dir / "_synth_tok"
    tok_src.mkdir(parents=True, exist_ok=True)
    tok_hashes = {}
    for fn in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        fp = tok_src / fn
        fp.write_text("{}", encoding="utf-8")
        tok_hashes[fn] = sha256_file(fp)
    ckpt = out_dir / "_synth_ckpt.bin"
    ckpt.write_bytes(b"illustrative-only-not-weights")
    cfg_sha, git_sha, ts = "e" * 64, "0" * 40, "2026-12-25T00:00:00Z"

    for role, z, pfile, rung in (
        ("baseline", zb, pol_dir / "routing_policy.baseline.json", 0),
        ("tuned", zt, pol_dir / "routing_policy.tuned.json", 3),
    ):
        run_fixture_export_for_tests(
            descriptor={
                "model_name": role,
                "base_model": "distilbert/distilbert-base-uncased",
                "base_model_revision": "12040accade4e8a0f71eabdb258fecc2e7e948be",
                "checkpoint_path": str(ckpt),
                "checkpoint_sha256": sha256_file(ckpt),
                "tokenizer_dir": str(tok_src),
                "tokenizer_files_sha256": tok_hashes,
                "id2label": id2label,
            },
            contract_root=synth_c,
            out_dir=out_dir / "models" / role,
            policy_fp32_path=pfile,
            val_eval_inputs={"val_ids_fp32": ids, "labels": y, "fp32_logits": z},
            git_sha=git_sha,
            config_sha256=cfg_sha,
            model_version=f"{role}-illustrative",
            training_rung=rung,
            export_fn=lambda _c, d: (
                d.parent.mkdir(parents=True, exist_ok=True),
                d.write_bytes(b"illustrative-onnx"),
                {"head_check": {"passed": True}},
            )[2],
        )

    rep_dir = out_dir / "reports"
    abl = build_ablation_table(
        rows_input=[
            {
                "rung": r,
                "name": f"rung{r}",
                "additions": [],
                "config_path": f"ml/configs/r{r}.yaml",
                "config_sha256": None,
                "status": "not_run" if r == 5 else "pending",
                "split": "val",
                "metrics": {
                    k: None
                    for k in (
                        "accuracy_top1",
                        "accuracy_top3",
                        "macro_f1",
                        "weighted_f1",
                        "ece15",
                        "nll",
                    )
                },
            }
            for r in range(6)
        ],
        generated_at=ts,
        git_sha=git_sha,
        split={"name": "val", "n": n},
        config_sha256=cfg_sha,
        seed=42,
        provenance="illustrative",
        schema_path=contract_root / "schemas/ablation_table.schema.json",
    )
    write_ablation_table(
        abl, rep_dir / "ablation_table.json", contract_root / "schemas/ablation_table.schema.json"
    )
    vl = build_validation_logits(
        ids_baseline=ids,
        ids_tuned=ids,
        labels=y,
        logits_baseline=zb,
        logits_tuned=zt,
        split_name="val",
        id2label=id2label,
        queue_lookup=ql,
        policy_baseline=base_pol,
        policy_tuned=tuned_pol,
        generated_at=ts,
        git_sha=git_sha,
        config_sha256=cfg_sha,
        seed=42,
        provenance="illustrative",
        schema_path=contract_root / "schemas/validation_logits.schema.json",
    )
    write_validation_logits_pair(
        vl,
        rep_dir / "validation_logits.json",
        schema_path=contract_root / "schemas/validation_logits.schema.json",
    )

    def _pol_blk(p: Mapping[str, Any]) -> dict[str, Any]:
        return {
            "policy_version": str(p["model_version"]),
            "thresholds": p["tier_thresholds"],
            "energy_threshold": float(p["oos_guardrail"]["energy_threshold"]),
            "energy_threshold_quantile": float(p["oos_guardrail"]["threshold_quantile"]),
            "cross_queue": {
                "enabled": True,
                "max_margin": 0.1,
                "escalate_if_either_queue_high_risk": True,
            },
            "nested_cv_stability": {
                "n_folds": 5,
                "seed": 42,
                "threshold_intervals": [
                    {"tier": "HIGH", "field": "auto_min_p1", "ci_low": 0.4, "ci_high": 0.4}
                ],
            },
            "bayes_diagnostic": {"agreement_rate": 1.0, "n_compared": n, "note": "illustrative"},
        }

    ev = build_eval_summary(
        logits_baseline=zb,
        logits_tuned=zt,
        labels=y,
        ids=ids,
        id2label=id2label,
        queue_lookup=ql,
        policy_baseline=base_pol,
        policy_tuned=tuned_pol,
        policy_report_block={"baseline": _pol_blk(base_pol), "tuned": _pol_blk(tuned_pol)},
        oos_block={
            "probe": {
                "n": 0,
                "split": {"probe_calib": 0, "probe_eval": 0},
                "sources": ["illustrative"],
                "synthetic": True,
            },
            "detector_bakeoff": [
                {
                    "signal": "energy",
                    "auroc": 0.5,
                    "fpr_at_95_tpr": 0.5,
                    "tpr_at_1_fpr": 0.0,
                    "recall_at_operating_threshold": 0.0,
                    "id_flag_rate": 0.05,
                }
            ],
            "threshold_sweep": [
                {
                    "quantile": 0.95,
                    "threshold": -2.5,
                    "id_flag_rate": 0.05,
                    "oos_recall": 0.0,
                    "selected": True,
                }
            ],
        },
        slices=[
            {
                "name": "illustrative_all",
                "n": n,
                "accuracy_top1": 1.0,
                "macro_f1": 1.0,
                "notes": "synthetic",
                "synthetic": True,
            }
        ],
        pre_registered_targets=[
            {
                "target": "demo",
                "criterion": "illustrative",
                "status": "pending",
                "value": None,
                "evidence": "synthetic",
            }
        ],
        split_roles={
            r: {"role": r, "allowed_uses": [], "forbidden_uses": []}
            for r in ("val", "train_fit", "test")
        },
        split_meta={"name": "val", "role": "illustrative"},
        generated_at=ts,
        git_sha=git_sha,
        config_sha256=cfg_sha,
        seed=42,
        provenance="illustrative",
        test_eval_count=0,
        schema_path=contract_root / "schemas/eval_summary.schema.json",
        n_resamples=200,
    )
    write_eval_summary(
        ev, rep_dir / "eval_summary.json", contract_root / "schemas/eval_summary.schema.json"
    )
    manifest_p = build_root_artifact_manifest(out_dir, expected_models=("baseline", "tuned"))
    ver = verify_root_artifact_manifest(manifest_p, out_dir, expected_models=("baseline", "tuned"))
    return {
        "provenance": "illustrative",
        "test_eval_count": 0,
        "manifest_verified": ver["verified_entries"],
        "out_dir": str(out_dir),
    }
