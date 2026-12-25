"""Synthetic OOF coverage and minority-class regression tests. No data downloads."""

import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.src.contracts_io import load_json, sha256_json  # noqa: E402
from ml.src.error_analysis import build_error_taxonomy  # noqa: E402
from ml.src.policy_core import build_queue_lookup, decide_vectorized, extract_signals  # noqa: E402


class TestTaxonomyFolds(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        n = 9003
        ids = [f"banking77:train:{i:05d}" for i in range(n)]
        fold = np.arange(n) % 5
        parts = [{"fold": k, "ids_sha256": sha256_json(ids[k::5])} for k in range(5)]
        contract = load_json(ROOT / "contracts/splits.json")
        contract["roles"]["train_fit"]["ids_sha256"] = sha256_json(ids)
        contract["folds"]["folds"] = parts
        contract["folds"]["fold_assignment_sha256"] = sha256_json(
            {str(k): ids[k::5] for k in range(5)}
        )
        path = Path(tmp.name) / "synthetic_contract.json"
        path.write_text(json.dumps(contract), encoding="utf-8")
        lm = load_json(ROOT / "contracts/label_map.json")["id2label"]
        qm = load_json(ROOT / "contracts/queue_map.json")
        pol = load_json(ROOT / "contracts/routing_policy.json")
        y = np.concatenate((np.zeros(31, int), np.ones(37, int), 2 + np.arange(n - 68) % 75))
        z = np.zeros((n, 77))
        z[np.arange(n), y] = 12
        z[0, 2] = 15
        sig = extract_signals(z, temperature=1.0, queue_lookup=build_queue_lookup(lm, qm))
        self.kw = dict(
            raw_logits=z,
            labels=y,
            ids=ids,
            outer_actions=decide_vectorized(sig, pol),
            temperature=1.0,
            energy_threshold=-6.0,
            id2label=lm,
            queue_map=qm,
            folds=fold,
            per_fold_policies=dict.fromkeys(range(5), pol),
            verify_replayed_actions=True,
            contract_splits_path=path,
            schema_path=ROOT / "contracts/schemas/error_taxonomy.schema.json",
            git_sha="f" * 40,
            config_sha256="a" * 64,
            policy_sha256="b" * 64,
            texts_by_id={sid: f"synthetic message {i}" for i, sid in enumerate(ids)},
            text_hashes_by_id={
                sid: __import__("ml.src.contracts_io", fromlist=["sha256_bytes"]).sha256_bytes(
                    f"synthetic message {i}".encode()
                )
                for i, sid in enumerate(ids)
            },
            provenance="measured",
        )

    def test_counts_from_entire_fit_population(self):
        report = build_error_taxonomy(**self.kw)
        rare = next(s for s in report["slices"] if s["name"] == "rare_classes_lt50")
        self.assertEqual((rare["n"], rare["error_count"]), (68, 1))

    def test_measured_rejects_hashes_without_texts(self):
        kw = dict(self.kw)
        kw["texts_by_id"] = None
        with self.assertRaisesRegex(ValueError, "requires texts_by_id"):
            build_error_taxonomy(**kw)

    def test_swapped_rows_without_manifest_must_still_fail(self):
        self.kw["folds"][[0, 1]] = [1, 0]
        with self.assertRaisesRegex(ValueError, "holdout"):
            build_error_taxonomy(**self.kw)
