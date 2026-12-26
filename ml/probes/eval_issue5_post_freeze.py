"""Post-freeze Issue #5 evaluation: near-OOS companion gallery + synthetic stress-slice report.

Scores the frozen ONNX FP32 baseline/tuned artifacts on CPU onnxruntime with the Rust
``tokenizers`` runtime and the backend's frozen v1.2.0 decision rules. Outputs contain zero raw
text: rows are referenced by synthetic probe ID and text SHA-256 only.

Steps:
1. Parity check on ``val`` (allowed use ``int8_parity_gate``/runtime parity) against
   ``artifacts/reports/validation_logits.json``.
2. Score ``probe_eval`` (OOS probe, post-freeze authorized) and emit the near-OOS companion
   gallery (near-OOS rows the energy guard did not flag). Never mixed into ``train_fit`` OOF.
3. Score ``ml/probes/messages_stress.csv`` and emit per-category / per-source / per-variant slices.

The BANKING77 ``test`` split is never read.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import subprocess
import sys
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.app.inference import load_and_validate_contracts  # noqa: E402
from backend.app.router import (  # noqa: E402
    compute_energy_score,
    compute_entropy_norm,
    compute_probabilities,
    evaluate_decision,
)
from ml.src.contracts_io import sha256_json  # noqa: E402
from ml.src.oos_bakeoff import _validate_probe_eval_authorization  # noqa: E402
from ml.src.oos_probe import load_oos_probe, split_oos_probe  # noqa: E402

MODELS = ("baseline", "tuned")
VAL_N = 1000
VAL_ID_RE = re.compile(r"banking77:train:\d{5}")
TRAIN_FILE = "data/train-00000-of-00001.parquet"
DATASET_ID = "PolyAI/banking77"
DATASET_REV = "1846984189f2bc0ac51c6fc3a600fa9e1714e0c6"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class FrozenRuntime:
    """ONNX FP32 + tokenizers runtime mirroring backend/app/inference.py."""

    def __init__(self, model_dir: Path) -> None:
        import onnxruntime as ort
        from tokenizers import Tokenizer

        manifest = json.loads((model_dir / "active_model.json").read_text(encoding="utf-8"))
        self.max_length = int(manifest["tokenization"]["max_length"])
        self.onnx_path = model_dir / "onnx" / "model_fp32.onnx"
        tok = Tokenizer.from_file(str(model_dir / "tokenizer" / "tokenizer.json"))
        tok.enable_truncation(max_length=self.max_length)
        tok.enable_padding(pad_id=tok.token_to_id("[PAD]"), pad_token="[PAD]")
        self.tokenizer = tok
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        self.session = ort.InferenceSession(
            str(self.onnx_path), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        self.output_name = self.session.get_outputs()[0].name
        self.input_names = {i.name for i in self.session.get_inputs()}

    def logits(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        out: list[np.ndarray] = []
        for start in range(0, len(texts), batch_size):
            enc = self.tokenizer.encode_batch(texts[start : start + batch_size])
            feeds = {
                "input_ids": np.array([e.ids for e in enc], dtype=np.int64),
                "attention_mask": np.array([e.attention_mask for e in enc], dtype=np.int64),
            }
            if "token_type_ids" in self.input_names:
                feeds["token_type_ids"] = np.zeros_like(feeds["input_ids"])
            out.append(np.asarray(self.session.run([self.output_name], feeds)[0], np.float64))
        return np.concatenate(out, axis=0)


def _route_rows(logits: np.ndarray, contracts: Any, policy: dict[str, Any]) -> list[dict[str, Any]]:
    temp = float(policy["calibration"]["temperature"])
    e_temp = float(policy["oos_guardrail"]["energy_temperature"])
    rows: list[dict[str, Any]] = []
    for z in logits:
        probs = compute_probabilities(z, temp)
        order = np.argsort(-probs, kind="stable")
        top1, top2 = contracts.id2label[int(order[0])], contracts.id2label[int(order[1])]
        p1, p2 = float(probs[order[0]]), float(probs[order[1]])
        ent = compute_entropy_norm(probs)
        energy = compute_energy_score(z, e_temp)
        dec = evaluate_decision(
            top1=top1, p1=p1, top2=top2, p2=p2, entropy_norm=ent, energy_score=energy,
            contracts=contracts, policy=policy,
        )
        rows.append(
            {
                "predicted_intent": top1,
                "predicted_queue_id": contracts.intent_to_queue[top1],
                "p1": p1,
                "margin": p1 - p2,
                "entropy_norm": ent,
                "energy_score": energy,
                "action": dec.action,
                "oos_flagged": bool(dec.oos_flagged),
                "cross_queue_conflict": bool(dec.cross_queue_conflict),
            }
        )
    return rows


def _val_parity(
    runtimes: dict[str, FrozenRuntime], val_report: Path, cache: Path, contracts, policies
) -> dict[str, Any]:
    from ml.src.hf_assets import download_train_only_parquet, read_train_parquet

    texts_all, _labels = read_train_parquet(
        download_train_only_parquet(DATASET_ID, DATASET_REV, TRAIN_FILE, cache)
    )
    report = json.loads(val_report.read_text(encoding="utf-8"))
    recs = [r for r in report["records"] if r.get("split") == "val"]
    if len(recs) != VAL_N or len(recs) != len(report["records"]):
        raise ValueError(f"Expected exactly {VAL_N} val-only records in {val_report.name}.")
    ids = [r["id"] for r in recs]
    if any(not VAL_ID_RE.fullmatch(i) for i in ids):
        raise ValueError("val record IDs must match banking77:train:<5 digits>.")
    if sha256_json(ids) != report["split"]["ids_sha256"]:
        raise ValueError("val IDs SHA-256 does not match the report split.ids_sha256.")
    texts = [texts_all[int(i.rsplit(":", 1)[1])] for i in ids]
    out: dict[str, Any] = {
        "split": "val",
        "val_ids_sha256": report["split"]["ids_sha256"],
        "allowed_use": "int8_parity_gate (runtime parity only; no fitting or selection)",
        "n": len(recs),
        "note": "validation_logits.json text_sha256 values are ID placeholders; row alignment is "
        "checked by logit equality instead",
    }
    for name, rt in runtimes.items():
        z = rt.logits(texts)
        ref = np.array([r[f"logits_{name}"] for r in recs], dtype=np.float64)
        routed = _route_rows(z, contracts, policies[name])
        out[name] = {
            "max_abs_logit_diff": float(np.max(np.abs(z - ref))),
            "argmax_agreement": float(np.mean(z.argmax(1) == ref.argmax(1))),
            "action_agreement": float(
                np.mean([a["action"] == r[f"signals_{name}"]["action"]
                         for a, r in zip(routed, recs, strict=True)])
            ),
        }
    return out


def _rate(n: int, d: int) -> float | None:
    return None if d == 0 else n / d


def authorize_probe_eval(
    authorization: Any,
    *,
    freeze_sha256: str,
    split_manifest_sha256: str,
    oos_probe_csv_sha256: str,
    policy_sha256: str,
    probe_eval_ids_sha256: str,
) -> dict[str, str]:
    """Fail-closed post-freeze gate (same bindings as oos_bakeoff) plus the probe_eval ID hash."""
    meta = _validate_probe_eval_authorization(
        authorization,
        expected_freeze_sha256=freeze_sha256,
        expected_split_manifest_sha256=split_manifest_sha256,
        expected_oos_probe_csv_sha256=oos_probe_csv_sha256,
        expected_policy_sha256=policy_sha256,
    )
    if authorization.get("probe_eval_ids_sha256") != probe_eval_ids_sha256:
        raise PermissionError("Denied: authorization probe_eval_ids_sha256 mismatch.")
    return {**meta, "probe_eval_ids_sha256": probe_eval_ids_sha256}


def probe_eval_rows(probe_csv: Path) -> list[dict[str, str]]:
    _calib, eval_rows, _meta = split_oos_probe(load_oos_probe(probe_csv), seed=42,
                                               calib_fraction=0.5)
    return eval_rows


def _probe_eval(runtimes, contracts, policies, eval_rows) -> tuple[dict, dict]:
    texts = [r["text"] for r in eval_rows]
    report: dict[str, Any] = {"split": "probe_eval", "n": len(eval_rows), "models": {}}
    companion: dict[str, Any] = {
        "artifact": "near_oos_probe_companion",
        "split": "probe_eval",
        "synthetic": True,
        "source": "synthetic_authored_draft",
        "provenance": "measured",
        "mixed_into_train_fit_oof": False,
        "raw_text_emitted": False,
        "miss_definition": "near_* probe_eval row with energy_score <= operating energy_threshold "
        "(strict > flags OOS), i.e. not caught by the OOS guardrail",
        "models": {},
    }
    for name, rt in runtimes.items():
        pol = policies[name]
        thr = float(pol["oos_guardrail"]["energy_threshold"])
        routed = _route_rows(rt.logits(texts), contracts, pol)
        per_sub: dict[str, Counter] = defaultdict(Counter)
        misses: list[dict[str, Any]] = []
        for row, r in zip(eval_rows, routed, strict=True):
            st = row["subtype"]
            per_sub[st]["n"] += 1
            per_sub[st]["flagged"] += int(r["oos_flagged"])
            per_sub[st][f"action:{r['action']}"] += 1
            if st.startswith("near_") and not r["oos_flagged"]:
                misses.append(
                    {
                        "probe_id": row["id"],
                        "subtype": st,
                        "text_sha256": _sha256_text(row["text"]),
                        "text_preview": None,
                        **{k: r[k] for k in ("predicted_intent", "predicted_queue_id", "action")},
                        **{k: round(r[k], 6) for k in ("p1", "margin", "energy_score")},
                    }
                )
        groups = {"near": [s for s in per_sub if s.startswith("near_")],
                  "far": [s for s in per_sub if s.startswith("far_")]}
        summary = {}
        for g, subs in groups.items():
            n = sum(per_sub[s]["n"] for s in subs)
            f = sum(per_sub[s]["flagged"] for s in subs)
            acts = Counter()
            for s in subs:
                acts.update({k[7:]: v for k, v in per_sub[s].items() if k.startswith("action:")})
            summary[g] = {"n": n, "oos_flagged": f, "oos_recall": _rate(f, n),
                          "actions": dict(sorted(acts.items()))}
        report["models"][name] = {
            "energy_threshold": thr,
            "groups": summary,
            "per_subtype": {s: dict(sorted(c.items())) for s, c in sorted(per_sub.items())},
        }
        companion["models"][name] = {
            "energy_threshold": thr,
            "near_oos_n": summary["near"]["n"],
            "near_oos_missed": len(misses),
            "missed_auto_routed": sum(m["action"] == "AUTO_ROUTE" for m in misses),
            "misses": misses,
        }
    return report, companion


def _stress_eval(runtimes, contracts, policies, stress_csv: Path) -> dict[str, Any]:
    with stress_csv.open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    labels = set(contracts.label2id)
    for r in rows:
        if r["label"] and r["label"] not in labels:
            raise ValueError(f"Stress row {r['id']} has non-canonical label.")
    texts = [r["text"] for r in rows]
    report: dict[str, Any] = {
        "dataset": "ml/probes/messages_stress.csv",
        "n": len(rows),
        "synthetic": True,
        "provenance": "measured",
        "evidence_class": "synthetic stress slice; not field evidence; not ID headline evidence",
        "raw_text_emitted": False,
        "models": {},
    }
    for name, rt in runtimes.items():
        routed = _route_rows(rt.logits(texts), contracts, policies[name])
        slices: dict[str, dict[str, Counter]] = {"category": defaultdict(Counter),
                                                 "source": defaultdict(Counter),
                                                 "variant": defaultdict(Counter)}
        for row, r in zip(rows, routed, strict=True):
            for dim in slices:
                c = slices[dim][row[dim]]
                c["n"] += 1
                c["oos_flagged"] += int(r["oos_flagged"])
                c[f"action:{r['action']}"] += 1
                if row["label"]:
                    c["labelled"] += 1
                    c["correct_top1"] += int(r["predicted_intent"] == row["label"])
                    c["wrong_auto_route"] += int(
                        r["predicted_intent"] != row["label"] and r["action"] == "AUTO_ROUTE"
                    )
                    c["wrong_queue_auto_route"] += int(
                        r["action"] == "AUTO_ROUTE"
                        and r["predicted_queue_id"] != contracts.intent_to_queue[row["label"]]
                    )
                else:
                    c["unlabelled_auto_routed"] += int(r["action"] == "AUTO_ROUTE")
        out: dict[str, Any] = {}
        for dim, groups in slices.items():
            out[dim] = {}
            for key, c in sorted(groups.items()):
                entry = {
                    "n": c["n"],
                    "oos_flag_rate": _rate(c["oos_flagged"], c["n"]),
                    "actions": {k[7:]: v for k, v in sorted(c.items()) if k.startswith("action:")},
                }
                if c["labelled"]:
                    entry.update(
                        accuracy_top1=_rate(c["correct_top1"], c["labelled"]),
                        labelled=c["labelled"],
                        wrong_auto_route=c["wrong_auto_route"],
                        wrong_queue_auto_route=c["wrong_queue_auto_route"],
                    )
                if c["n"] - c["labelled"]:
                    entry["unlabelled_auto_routed"] = c["unlabelled_auto_routed"]
                out[dim][key] = entry
        lab = [(row, r) for row, r in zip(rows, routed, strict=True) if row["label"]]
        out["overall_labelled"] = {
            "n": len(lab),
            "accuracy_top1": _rate(sum(r["predicted_intent"] == row["label"] for row, r in lab),
                                   len(lab)),
        }
        report["models"][name] = out
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--artifacts", type=Path, default=ROOT / "artifacts")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "tmp" / "issue5")
    ap.add_argument("--hf-cache", type=Path, default=ROOT / "tmp" / "hf-cache")
    ap.add_argument("--skip-val-parity", action="store_true")
    ap.add_argument(
        "--generated-at",
        default=None,
        help="Fixed UTC timestamp (YYYY-MM-DDTHH:MM:SSZ) for byte-reproducible output; "
        "defaults to the current time",
    )
    ap.add_argument(
        "--authorization",
        type=Path,
        required=True,
        help="JSON post-freeze authorization (status, purpose, release_captain, freeze_sha256, "
        "split_manifest_sha256, oos_probe_csv_sha256, policy_sha256, probe_eval_ids_sha256)",
    )
    args = ap.parse_args(argv)

    contracts = load_and_validate_contracts(ROOT / "contracts")
    policies = {
        m: json.loads((args.artifacts / "policy" / f"routing_policy.{m}.json").read_text("utf-8"))
        for m in MODELS
    }
    probe_csv = ROOT / "ml/probes/oos_probe.csv"
    stress_csv = ROOT / "ml/probes/messages_stress.csv"
    eval_rows = probe_eval_rows(probe_csv)
    eval_ids_sha = sha256_json([r["id"] for r in eval_rows])
    auth_meta = authorize_probe_eval(
        json.loads(args.authorization.read_text(encoding="utf-8")),
        freeze_sha256=_sha256_file(args.artifacts / "MANIFEST.sha256"),
        split_manifest_sha256=policies["tuned"]["splits"]["split_manifest_sha256"],
        oos_probe_csv_sha256=_sha256_file(probe_csv),
        policy_sha256=_sha256_file(args.artifacts / "policy" / "routing_policy.tuned.json"),
        probe_eval_ids_sha256=eval_ids_sha,
    )
    runtimes = {m: FrozenRuntime(args.artifacts / "models" / m) for m in MODELS}
    inputs = {
        "oos_probe_csv_sha256": _sha256_file(probe_csv),
        "messages_stress_csv_sha256": _sha256_file(stress_csv),
        **{f"{m}_model_fp32_sha256": _sha256_file(runtimes[m].onnx_path) for m in MODELS},
        **{f"{m}_policy_sha256": _sha256_file(args.artifacts / "policy" /
                                              f"routing_policy.{m}.json") for m in MODELS},
    }
    try:
        git_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        dirty = subprocess.check_output(
            ["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT, text=True
        ).strip()
        if dirty:
            git_sha += "-dirty"
    except (OSError, subprocess.CalledProcessError):
        git_sha = "unknown"
    meta = {
        "schema_version": "1.2.0",
        "contract_version": "1.2.0",
        "report_kind": "issue5_post_freeze_evidence (ad-hoc; not a contracts/schemas report)",
        "provenance": "measured",
        "git_sha": git_sha,
        "config_sha256": sha256_json({"inputs": inputs, "probe_split": {"seed": 42,
                                                                         "calib_fraction": 0.5}}),
        "seed": 42,
        "generated_at": args.generated_at
        or datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "runtime": "onnx_fp32 (CPUExecutionProvider) + tokenizers",
        "decision_rules": "backend/app/router.py evaluate_decision (contracts v1.2.0)",
        "inputs": inputs,
        "probe_eval_authorization": auth_meta,
        "test_split_read": False,
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    outputs: dict[str, Any] = {}
    if not args.skip_val_parity:
        outputs["val_runtime_parity.json"] = {
            **meta,
            **_val_parity(runtimes, args.artifacts / "reports/validation_logits.json",
                          args.hf_cache, contracts, policies),
        }
    probe, companion = _probe_eval(runtimes, contracts, policies, eval_rows)
    outputs["probe_eval_routing_report.json"] = {**meta, **probe,
                                                 "probe_eval_ids_sha256": eval_ids_sha}
    outputs["near_oos_probe_companion.json"] = {**meta, **companion,
                                                "probe_eval_ids_sha256": eval_ids_sha}
    outputs["stress_slice_eval.json"] = {**meta, **_stress_eval(runtimes, contracts, policies,
                                                                stress_csv)}
    for fname, payload in outputs.items():
        path = args.out_dir / fname
        path.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
                        encoding="utf-8")
        print(f"{_sha256_file(path)}  {path.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
