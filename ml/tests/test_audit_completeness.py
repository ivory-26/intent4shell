"""Synthetic audit-builder boundary checks. Never touches the live review sheet."""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.src.calibration_report import render_calibration_markdown  # noqa: E402
from ml.src.contracts_io import sha256_bytes  # noqa: E402
from ml.src.nl_dw_audit import (  # noqa: E402
    NLDWAuditError,
    build_noisy_train_audit_report,
    build_report_from_human_answers,
)


class TestAuditCompleteness(unittest.TestCase):
    def setUp(self):
        self.rows = [
            {
                "sample_id": f"synthetic-{i}",
                "text_sha256": f"{i:064x}",
                "true_intent": "activate_my_card",
                "predicted_intent": "card_arrival",
                "oof_loss": 2.0,
            }
            for i in range(91)
        ]
        self.answers = [
            {
                "sample_id": r["sample_id"],
                "text_sha256": r["text_sha256"],
                "decision": "KEEP_HARD",
                "note": "Synthetic fixture only.",
            }
            for r in self.rows
        ]

    def build(self, answers, **kwargs):
        return build_noisy_train_audit_report(
            git_sha="0" * 40,
            config_sha256="a" * 64,
            inspected_top_fraction=91 / 9003,
            candidates=self.rows,
            validated_answers=answers,
            schema_path=ROOT / "contracts/schemas/noisy_train_audit.schema.json",
            **kwargs,
        )

    def test_pending_never_completed(self):
        self.assertEqual(self.build(None)["summary"]["n_inspected"], 0)
        with self.assertRaises(NLDWAuditError):
            self.build(None, status="audited_no_downweighting")

    def test_coverage(self):
        for bad in ([], self.answers[:-1], self.answers[1:] + self.answers[1:2]):
            with self.assertRaises(NLDWAuditError):
                self.build(bad)

    def test_mismatched_content(self):
        for change in (
            {"sample_id": "not-in-candidates"},
            {"text_sha256": "f" * 64},
            {"note": "  "},
            {"decision": "unknown"},
        ):
            with self.assertRaises(NLDWAuditError):
                self.build([{**self.answers[0], **change}, *self.answers[1:]])

    def test_complete_by_id(self):
        doc = self.build(self.answers[::-1])
        self.assertEqual(doc["summary"]["n_inspected"], 91)
        self.assertEqual(doc["status"], "audited_no_downweighting")
        self.assertIsNone(doc["treatment_control_delta"]["delta"])

    def test_suspect_requires_decision(self):
        self.answers[0]["decision"] = "SUSPECT_MISLABEL"
        with self.assertRaises(NLDWAuditError):
            self.build(self.answers)
        with self.assertRaises(NLDWAuditError):
            self.build(self.answers, status="audited_no_downweighting")
        with self.assertRaises(NLDWAuditError):
            self.build(self.answers, status="downweighted")
        report = self.build(
            self.answers, status="audited_no_downweighting", notes="Fixture decision only."
        )
        self.assertEqual(report["summary"]["n_suspected"], 1)
        self.assertEqual(report["summary"]["n_downweighted"], 0)

    def test_end_to_end_import_enriches_without_mutation(self):
        # Ranked candidates omit text_sha256; helper must enrich in-memory copy only.
        raw_cands = [{k: v for k, v in r.items() if k != "text_sha256"} for r in self.rows]
        texts = {r["sample_id"]: f"synthetic msg {i}" for i, r in enumerate(self.rows)}
        doc = {
            "input_digest": "d" * 64,
            "reviewer": "Synthetic Reviewer",
            "date": "2026-12-25",
            "answers": [
                {
                    "sample_id": r["sample_id"],
                    "text_sha256": sha256_bytes(texts[r["sample_id"]].encode("utf-8")),
                    "decision": "KEEP_HARD",
                    "note": "Synthetic ok.",
                }
                for r in raw_cands
            ],
        }
        rep = build_report_from_human_answers(
            doc,
            raw_cands,
            texts,
            expected_input_digest="d" * 64,
            git_sha="0" * 40,
            config_sha256="a" * 64,
            inspected_top_fraction=91 / 9003,
            schema_path=ROOT / "contracts/schemas/noisy_train_audit.schema.json",
        )
        self.assertEqual(rep["summary"]["n_inspected"], 91)
        self.assertTrue(all("text_sha256" not in r for r in raw_cands))
        # Truncating both lists together must never produce a completed review.
        with self.assertRaisesRegex(NLDWAuditError, "candidate count"):
            build_report_from_human_answers(
                {**doc, "answers": doc["answers"][:-1]},
                raw_cands[:-1],
                texts,
                expected_input_digest="d" * 64,
                git_sha="0" * 40,
                config_sha256="a" * 64,
                inspected_top_fraction=91 / 9003,
                schema_path=ROOT / "contracts/schemas/noisy_train_audit.schema.json",
            )
        # Reject invalid date format, wrong input digest, and extra row.
        for bad in (
            {**doc, "date": "25/12/2026"},
            {**doc, "reviewer": "  "},
            {**doc, "reviewer": 123},
            {**doc, "date": "2026-1-1"},
            {**doc, "input_digest": "e" * 64},
            {**doc, "answers": [*doc["answers"], {**doc["answers"][0], "sample_id": "extra"}]},
        ):
            with self.assertRaises(NLDWAuditError):
                build_report_from_human_answers(
                    bad,
                    raw_cands,
                    texts,
                    expected_input_digest="d" * 64,
                    git_sha="0" * 40,
                    config_sha256="a" * 64,
                    inspected_top_fraction=91 / 9003,
                    schema_path=ROOT / "contracts/schemas/noisy_train_audit.schema.json",
                )

    def test_calibration_markdown_extended_sections_deterministic(self):
        bundle = {
            "meta": {
                "contract_version": "1.1.0",
                "source_git_sha": "0" * 40,
                "plan_sha256": "a" * 64,
                "split_manifest_sha256": "b" * 64,
                "test_eval_count": 0,
            },
            "soup": {
                "baseline": {
                    "best_single_acc": 0.7,
                    "uniform_acc": 0.69,
                    "greedy_acc": 0.7,
                    "statistical_winner": "best_single",
                    "selected_candidate": "best_single",
                    "selection_reason": "no_soup",
                },
                "tuned": {
                    "best_single_acc": 0.81,
                    "uniform_acc": 0.80,
                    "greedy_acc": 0.81,
                    "statistical_winner": "best_single",
                    "selected_candidate": "best_single",
                    "selection_reason": "no_soup",
                },
            },
            "baseline": {
                "model_version": "r0",
                "temperature": 0.35,
                "raw_nll": 2.1,
                "scaled_nll": 1.0,
                "raw_ece_15": 0.5,
                "scaled_ece_15": 0.02,
                "energy_threshold_q95": -4.1,
                "auto_coverage": 0.65,
                "mean_cost_primary": 0.30,
                "total_cost_primary": 2700.5,
                "counterfactual_correct_only_cost_total": 2089.0,
                "all_reviews_minus_correct_only_total": 611.5,
                "wrong_auto_true_high": 37,
                "by_predicted_tier": {
                    t: {
                        "n": 100,
                        "n_auto": 80,
                        "precision": 0.95,
                        "coverage": 0.8,
                        "expected_cost": 0.2,
                    }
                    for t in ("HIGH", "MEDIUM", "LOW")
                },
                "policy_sha256": "c" * 64,
            },
            "tuned": {
                "model_version": "r3",
                "temperature": 0.40,
                "raw_nll": 1.3,
                "scaled_nll": 0.6,
                "raw_ece_15": 0.46,
                "scaled_ece_15": 0.03,
                "energy_threshold_q95": -4.0,
                "auto_coverage": 0.83,
                "mean_cost_primary": 0.23,
                "total_cost_primary": 2126.0,
                "counterfactual_correct_only_cost_total": 1818.0,
                "all_reviews_minus_correct_only_total": 308.0,
                "wrong_auto_true_high": 62,
                "by_predicted_tier": {
                    t: {
                        "n": 100,
                        "n_auto": 85,
                        "precision": 0.96,
                        "coverage": 0.85,
                        "expected_cost": 0.18,
                    }
                    for t in ("HIGH", "MEDIUM", "LOW")
                },
                "policy_sha256": "d" * 64,
            },
            "paired_policy_delta": {
                "delta": 0.0638,
                "ci_95_low": 0.047,
                "ci_95_high": 0.080,
                "n_resamples": 10000,
                "seed": 42,
            },
            "nl_dw_audit": {
                "status": "not_run",
                "n_inspected": 0,
                "n_suspected": 0,
                "n_downweighted": 0,
                "report_sha256": "pending",
            },
            "extended": {
                "greedy_trace_status": {
                    "r0_greedy_trace_len": 0,
                    "r3_greedy_trace_len": 0,
                    "limitation": "not logged",
                }
            },
        }
        m1 = render_calibration_markdown(bundle)
        m2 = render_calibration_markdown(bundle)
        self.assertEqual(m1, m2)
        self.assertIn("unavailable", m1)
        self.assertIn("Greedy soup member trace", m1)

    def test_import_cli_rejects_bad_anchor_and_collision_and_imports_synthetic(self):
        import json
        from contextlib import redirect_stdout
        from io import StringIO
        from tempfile import TemporaryDirectory
        from unittest.mock import patch

        from ml.src import nl_dw_audit
        from ml.src.contracts_io import sha256_file, sha256_json
        from ml.src.nl_dw_audit import main as audit_main
        from ml.src.splits import (
            compute_fold_assignment_sha256,
            compute_semantic_manifest_digest,
        )

        plan = json.loads((ROOT / "ml/configs/issue4_plan.json").read_text(encoding="utf-8"))
        plan_sha = sha256_json(plan)
        with TemporaryDirectory() as td:
            d = Path(td)
            fit_ids = [f"banking77:train:{i:05d}" for i in range(9003)]
            val_ids = [f"banking77:train:{i:05d}" for i in range(9003, 10003)]
            test_ids = [f"banking77:test:{i:05d}" for i in range(3080)]
            fold_lists = [
                {"fold": k, "ids": [fit_ids[i] for i in range(k, 9003, 5)]} for k in range(5)
            ]
            for e in fold_lists:
                e["ids_sha256"] = sha256_json(e["ids"])
            base = json.loads((ROOT / "contracts/splits.json").read_text(encoding="utf-8"))
            man = dict(base)
            man["roles"] = {
                "train_fit": {
                    **base["roles"]["train_fit"],
                    "ids": fit_ids,
                    "ids_sha256": sha256_json(fit_ids),
                },
                "val": {**base["roles"]["val"], "ids": val_ids, "ids_sha256": sha256_json(val_ids)},
                "test": {
                    **base["roles"]["test"],
                    "ids": test_ids,
                    "ids_sha256": sha256_json(test_ids),
                },
            }
            man["folds"] = {
                **base["folds"],
                "fold_assignment_sha256": compute_fold_assignment_sha256(fold_lists),
                "folds": fold_lists,
            }
            man["split_manifest_sha256"] = compute_semantic_manifest_digest(man)
            man["generated_at"] = "2026-12-25T00:00:00Z"
            compact = dict(man)
            compact["roles"] = {r: {**b, "ids": None} for r, b in man["roles"].items()}
            compact["folds"] = {**man["folds"], "folds": [{**e, "ids": None} for e in fold_lists]}

            sp_path = d / "splits.json"
            ct_path = d / "contract.json"
            sp_path.write_text(json.dumps(man), encoding="utf-8")
            ct_path.write_text(json.dumps(compact), encoding="utf-8")

            cands = [{**r, "sample_id": fit_ids[i]} for i, r in enumerate(self.rows)]
            texts = {sid: f"synthetic message {i}" for i, sid in enumerate(fit_ids)}
            cands_for_file = [{k: v for k, v in r.items() if k != "text_sha256"} for r in cands]
            cand_path = d / "cands.json"
            cand_path.write_text(json.dumps({"candidates": cands_for_file}), encoding="utf-8")
            cand_sha = sha256_file(cand_path)

            txt_path = d / "texts.json"
            txt_path.write_text(json.dumps(texts), encoding="utf-8")
            ans_path = d / "answers.json"
            ans_doc = {
                "input_digest": "d" * 64,
                "reviewer": "Synthetic Reviewer",
                "date": "2026-12-25",
                "answers": [
                    {
                        "sample_id": r["sample_id"],
                        "text_sha256": sha256_bytes(texts[r["sample_id"]].encode("utf-8")),
                        "decision": "KEEP_HARD",
                        "note": "Synthetic ok.",
                    }
                    for r in cands
                ],
            }
            ans_path.write_text(json.dumps(ans_doc), encoding="utf-8")
            out_path = d / "audit.json"

            # Bad candidates SHA anchor must fail.
            with self.assertRaisesRegex(NLDWAuditError, "SHA-256 mismatch"):
                audit_main(
                    [
                        "import",
                        "--answers",
                        str(ans_path),
                        "--candidates",
                        str(cand_path),
                        "--expected-candidates-sha256",
                        "0" * 64,
                        "--expected-input-digest",
                        "d" * 64,
                        "--splits",
                        str(sp_path),
                        "--contract",
                        str(ct_path),
                        "--train-texts-json",
                        str(txt_path),
                        "--git-sha",
                        "0" * 40,
                        "--config-sha256",
                        plan_sha,
                        "--out",
                        str(out_path),
                    ]
                )
            # Output collision must fail.
            with self.assertRaisesRegex(NLDWAuditError, "collides"):
                audit_main(
                    [
                        "import",
                        "--answers",
                        str(ans_path),
                        "--candidates",
                        str(cand_path),
                        "--expected-candidates-sha256",
                        cand_sha,
                        "--expected-input-digest",
                        "d" * 64,
                        "--splits",
                        str(sp_path),
                        "--contract",
                        str(ct_path),
                        "--train-texts-json",
                        str(txt_path),
                        "--git-sha",
                        "0" * 40,
                        "--config-sha256",
                        plan_sha,
                        "--out",
                        str(ans_path),
                    ]
                )
            base_args = [
                "import",
                "--answers",
                str(ans_path),
                "--candidates",
                str(cand_path),
                "--expected-candidates-sha256",
                cand_sha,
                "--expected-input-digest",
                "d" * 64,
                "--splits",
                str(sp_path),
                "--contract",
                str(ct_path),
                "--train-texts-json",
                str(txt_path),
                "--git-sha",
                "0" * 40,
                "--config-sha256",
                plan_sha,
            ]
            for flag in ("--schema", "--splits-schema"):
                with self.assertRaisesRegex(NLDWAuditError, "collides"):
                    audit_main([*base_args, flag, str(out_path), "--out", str(out_path)])
            with (
                patch.object(
                    nl_dw_audit, "GuardedSplitLoader", side_effect=ValueError("bad split")
                ),
                patch.object(nl_dw_audit, "load_json", wraps=nl_dw_audit.load_json) as spy,
            ):
                with self.assertRaisesRegex(ValueError, "bad split"):
                    audit_main([*base_args, "--counts-only"])
                self.assertFalse(any(c.args[0] in (ans_path, txt_path) for c in spy.call_args_list))

            preview = json.loads(json.dumps(ans_doc))
            preview["answers"][0]["decision"] = "SUSPECT_MISLABEL"
            ans_path.write_text(json.dumps(preview), encoding="utf-8")
            small = {sid: texts[sid] for sid in fit_ids[:91]}
            txt_path.write_text(json.dumps(small), encoding="utf-8")
            buf = StringIO()
            with redirect_stdout(buf):
                self.assertEqual(audit_main([*base_args, "--counts-only"]), 0)
            self.assertIn("SUSPECT_MISLABEL=1", buf.getvalue())
            self.assertIn("KEEP_HARD=90", buf.getvalue())
            self.assertNotIn("synthetic", buf.getvalue().lower())
            self.assertNotIn(fit_ids[0], buf.getvalue())
            self.assertFalse(out_path.exists())
            with self.assertRaisesRegex(NLDWAuditError, "Suspects"):
                audit_main([*base_args, "--out", str(out_path)])
            self.assertFalse(out_path.exists())
            txt_path.write_text(json.dumps({**small, val_ids[0]: "fixture"}), encoding="utf-8")
            with self.assertRaisesRegex(NLDWAuditError, "Text map"):
                audit_main([*base_args, "--counts-only"])
            txt_path.write_text(json.dumps(texts), encoding="utf-8")
            ans_path.write_text(json.dumps(ans_doc), encoding="utf-8")
            # Positive end-to-end import + validate.
            rc = audit_main(
                [
                    "import",
                    "--answers",
                    str(ans_path),
                    "--candidates",
                    str(cand_path),
                    "--expected-candidates-sha256",
                    cand_sha,
                    "--expected-input-digest",
                    "d" * 64,
                    "--splits",
                    str(sp_path),
                    "--contract",
                    str(ct_path),
                    "--train-texts-json",
                    str(txt_path),
                    "--git-sha",
                    "0" * 40,
                    "--config-sha256",
                    plan_sha,
                    "--out",
                    str(out_path),
                ]
            )
            self.assertEqual(rc, 0)
            self.assertEqual(audit_main(["validate", "--report", str(out_path)]), 0)
