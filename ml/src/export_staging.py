"""Atomic staging and finalization helper for Issue #6 ONNX export orchestration."""

from __future__ import annotations

import os
import shutil
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    from contracts_io import atomic_write_json, load_json, sha256_file
    from export_guards import (
        EXPECTED_NUM_LABELS,
        REQUIRED_TOKENIZER_FILES,
        ExportGuardError,
        fp32_only_gate_result,
        validate_graph_signature,
        validate_policy_document_strict,
        validate_policy_runtime_record,
        verify_replay_binding,
    )
    from export_onnx import (
        ECE_INCREASE_MAX,
        MACRO_F1_DROP_MAX,
        build_active_model_manifest,
        evaluate_int8_parity_gate,
    )
    from policy_core import build_queue_lookup
else:
    from .contracts_io import atomic_write_json, load_json, sha256_file
    from .export_guards import (
        EXPECTED_NUM_LABELS,
        REQUIRED_TOKENIZER_FILES,
        ExportGuardError,
        fp32_only_gate_result,
        validate_graph_signature,
        validate_policy_document_strict,
        validate_policy_runtime_record,
        verify_replay_binding,
    )
    from .export_onnx import (
        ECE_INCREASE_MAX,
        MACRO_F1_DROP_MAX,
        build_active_model_manifest,
        evaluate_int8_parity_gate,
    )
    from .policy_core import build_queue_lookup


def validate_int8_policy_and_runtime(
    *,
    policy_int8_path: Path | None,
    policy_int8_runtime_record: Mapping[str, Any] | None,
    runtime_oof_provenance: Mapping[str, Any] | None,
    validate_oof_fn: Any,
    schema_path: Path,
    expected_pol_name: str,
    model_name: str,
    model_version: str,
    model_sha: str,
    int8_graph_sha: str,
    split_sha: str,
    train_fit_sha: str,
    fold_hashes: Mapping[str, str],
    label_names: Sequence[str],
    serving_fold: int | None,
    supervised_labels_by_id: Mapping[str, int] | None,
    require_full_evidence: bool,
) -> tuple[Mapping[str, Any] | None, float | None, bool]:
    """Validate INT8 policy, 5-fold runtime OOF archive, and runtime record as one unit."""
    if policy_int8_path is None or not policy_int8_path.is_file():
        return None, None, False
    pol_doc = load_json(policy_int8_path)
    t_i = validate_policy_document_strict(
        pol_doc,
        schema_path=schema_path,
        field="policy_int8",
        expected_model_name=model_name,
        expected_model_version=model_version,
        expected_split_manifest_sha256=split_sha,
        require_measured=require_full_evidence,
    )
    if require_full_evidence and supervised_labels_by_id is None:
        return None, None, False
    rt_ok = bool(
        validate_oof_fn(
            runtime_oof_provenance,
            expected_model_sha256=model_sha,
            expected_graph_sha256=int8_graph_sha,
            expected_policy_sha256=sha256_file(policy_int8_path),
            expected_split_manifest_sha256=split_sha,
            expected_runtime="onnx_int8",
            expected_train_fit_ids_sha256=train_fit_sha,
            expected_fold_ids_sha256=fold_hashes,
            expected_label_names=label_names,
            expected_serving_fold=serving_fold,
            expected_supervised_labels_by_id=supervised_labels_by_id,
            require_fold_records=require_full_evidence,
        )
    )
    if not rt_ok:
        return None, None, False
    if require_full_evidence:
        oof_sha = (
            str(runtime_oof_provenance["oof_artifact_sha256"])
            if isinstance(runtime_oof_provenance, Mapping)
            else None
        )
        validate_policy_runtime_record(
            policy_int8_runtime_record,
            policy_path=policy_int8_path,
            expected_runtime="onnx_int8",
            expected_model_name=model_name,
            expected_model_version=model_version,
            expected_model_sha256=model_sha,
            expected_graph_sha256=int8_graph_sha,
            expected_split_manifest_sha256=split_sha,
            expected_oof_sha256=oof_sha,
            require_measured=True,
        )
        if policy_int8_path.name != expected_pol_name:
            raise ExportGuardError(
                f"policy_int8_path filename {policy_int8_path.name!r} must match backend load path {expected_pol_name!r}."
            )
    return pol_doc, t_i, True


def stage_and_finalize(
    *,
    error_cls: type[Exception],
    build_manifest_fn: Any,
    verify_manifest_fn: Any,
    validate_oof_fn: Any,
    verified: Mapping[str, Any],
    contract_root: Path,
    out_dir: Path,
    id2label: Mapping[str, str],
    qm: Mapping[str, Any],
    splits_contract: Mapping[str, Any],
    policy_fp32_path: Path,
    policy_fp32: Mapping[str, Any],
    temp_fp32: float,
    policy_fp32_runtime_record: Mapping[str, Any] | None,
    policy_int8_path: Path | None,
    policy_int8_runtime_record: Mapping[str, Any] | None,
    val_eval_inputs: Mapping[str, Any],
    runtime_oof_provenance: Mapping[str, Any] | None,
    val_replay_provenance: Mapping[str, Any] | None,
    git_sha: str,
    config_sha256: str,
    model_version: str,
    training_rung: int,
    export_fn: Any,
    quantize_fn: Any | None,
    provenance_mode: str,
    serving_fold: int | None,
    require_full_evidence: bool,
    supervised_labels_by_id: Mapping[str, int] | None = None,
    verify_onnx_bytes: bool = False,
    runtime_override: str | None = None,
    runtime_override_reason: str | None = None,
) -> dict[str, Any]:
    """Stage FP32 (and INT8 if present), verify bindings/signatures/OOF, and publish atomically."""
    if runtime_override not in (None, "onnx_fp32", "onnx_int8"):
        raise error_cls(f"Unsupported runtime_override: {runtime_override!r}.")
    if runtime_override_reason is not None and (
        not isinstance(runtime_override_reason, str) or not runtime_override_reason.strip()
    ):
        raise error_cls("runtime_override_reason must be a non-empty string when provided.")
    if export_fn is None:
        raise error_cls("export_fn must be explicitly supplied.")
    expected_pol_name = f"routing_policy.{verified['model_name']}.json"
    if require_full_evidence and policy_fp32_path.name != expected_pol_name:
        raise error_cls(
            f"policy_fp32_path filename {policy_fp32_path.name!r} must match backend load path {expected_pol_name!r}."
        )
    split_sha = splits_contract["split_manifest_sha256"]
    val_ids_sha = splits_contract["roles"]["val"]["ids_sha256"]
    train_fit_sha = splits_contract["roles"]["train_fit"]["ids_sha256"]
    fold_hashes = {str(e["fold"]): e["ids_sha256"] for e in splits_contract["folds"]["folds"]}
    label_names = [id2label[str(i)] for i in range(EXPECTED_NUM_LABELS)]
    label_map_sha = sha256_file(contract_root / "label_map.json")
    has_int8_eval = val_eval_inputs.get("int8_logits") is not None

    out_dir.parent.mkdir(parents=True, exist_ok=True)
    stage_dir = Path(tempfile.mkdtemp(prefix=f".{out_dir.name}.stage.", dir=out_dir.parent))
    try:
        fp32_path = stage_dir / "onnx/model_fp32.onnx"
        int8_path = stage_dir / "onnx/model_int8.onnx"
        tok_out = stage_dir / "tokenizer"
        tok_out.mkdir(parents=True, exist_ok=True)
        for fname in REQUIRED_TOKENIZER_FILES:
            shutil.copy2(verified["tokenizer_dir"] / fname, tok_out / fname)

        fp32_res = export_fn(verified["checkpoint_path"], fp32_path)
        if require_full_evidence:
            if verify_onnx_bytes:
                if __package__ in (None, ""):
                    from export_graph_check import StagedGraphError, verify_callback_or_staged_graph
                else:
                    from .export_graph_check import (
                        StagedGraphError,
                        verify_callback_or_staged_graph,
                    )
                try:
                    fp32_graph_sha = verify_callback_or_staged_graph(
                        fp32_res,
                        graph_path=fp32_path,
                        field="FP32 export",
                        verify_onnx_bytes=True,
                        require_backbone_quantized=False,
                    )
                except StagedGraphError as exc:
                    raise error_cls(str(exc)) from exc
            else:
                fp32_graph_sha = validate_graph_signature(
                    fp32_res, graph_path=fp32_path, field="FP32 export"
                )
            validate_policy_runtime_record(
                policy_fp32_runtime_record,
                policy_path=policy_fp32_path,
                expected_runtime="onnx_fp32",
                expected_model_name=verified["model_name"],
                expected_model_version=model_version,
                expected_model_sha256=verified["checkpoint_sha256"],
                expected_graph_sha256=fp32_graph_sha,
                expected_split_manifest_sha256=split_sha,
                require_measured=True,
            )
        else:
            if (
                not isinstance(fp32_res, Mapping)
                or fp32_res.get("head_check", {}).get("passed") is not True
            ):
                raise error_cls("FP32 classifier head verification failed.")
            fp32_graph_sha = sha256_file(fp32_path)

        int8_present, int8_head_ok, int8_graph_sha = False, False, None
        if quantize_fn is not None:
            int8_res = quantize_fn(fp32_path, int8_path)
            int8_present = int8_path.is_file() and not int8_path.is_symlink()
            if int8_present:
                raw_ok = (
                    isinstance(int8_res, Mapping)
                    and int8_res.get("head_check", {}).get("passed") is True
                )
                if require_full_evidence and raw_ok:
                    if verify_onnx_bytes:
                        if __package__ in (None, ""):
                            from export_graph_check import (
                                StagedGraphError,
                                verify_callback_or_staged_graph,
                            )
                        else:
                            from .export_graph_check import (
                                StagedGraphError,
                                verify_callback_or_staged_graph,
                            )
                        try:
                            int8_graph_sha = verify_callback_or_staged_graph(
                                int8_res,
                                graph_path=int8_path,
                                field="INT8 quantization",
                                verify_onnx_bytes=True,
                                require_backbone_quantized=True,
                            )
                        except StagedGraphError as exc:
                            raise error_cls(str(exc)) from exc
                    else:
                        int8_graph_sha = validate_graph_signature(
                            int8_res, graph_path=int8_path, field="INT8 quantization"
                        )
                    int8_head_ok = True
                else:
                    int8_head_ok = raw_ok
                    int8_graph_sha = sha256_file(int8_path)

        can_compare_int8 = int8_present and int8_head_ok and has_int8_eval
        if require_full_evidence and not verify_replay_binding(
            val_replay_provenance,
            fp32_graph_sha=fp32_graph_sha,
            int8_graph_sha=int8_graph_sha if can_compare_int8 else None,
            val_ids_sha=val_ids_sha,
            labels=val_eval_inputs["labels"],
            label_map_sha=label_map_sha,
            tokenizer_files_sha256=verified["tokenizer_files_sha256"],
            fp32_logits=val_eval_inputs["fp32_logits"],
            int8_logits=val_eval_inputs["int8_logits"] if can_compare_int8 else None,
        ):
            raise error_cls(
                "Validation replay evidence is missing or mismatched with staged graph/labels/tokenizer."
            )

        rt_ok = False
        if can_compare_int8:
            assert int8_graph_sha is not None
            policy_int8, temp_int8, rt_ok = validate_int8_policy_and_runtime(
                policy_int8_path=policy_int8_path,
                policy_int8_runtime_record=policy_int8_runtime_record,
                runtime_oof_provenance=runtime_oof_provenance,
                validate_oof_fn=validate_oof_fn,
                schema_path=contract_root / "schemas/routing_policy.schema.json",
                expected_pol_name=expected_pol_name,
                model_name=verified["model_name"],
                model_version=model_version,
                model_sha=verified["checkpoint_sha256"],
                int8_graph_sha=int8_graph_sha,
                split_sha=split_sha,
                train_fit_sha=train_fit_sha,
                fold_hashes=fold_hashes,
                label_names=label_names,
                serving_fold=serving_fold,
                supervised_labels_by_id=supervised_labels_by_id,
                require_full_evidence=require_full_evidence,
            )
            gate_res = evaluate_int8_parity_gate(
                val_eval_inputs["fp32_logits"],
                val_eval_inputs["int8_logits"],
                val_eval_inputs["labels"],
                queue_lookup=build_queue_lookup(id2label, qm),
                policy_fp32=policy_fp32,
                temp_fp32=temp_fp32,
                head_check_result={"passed": int8_head_ok},
                runtime_oof_provenance=(
                    {"verified": True, "split": "train_fit", "runtime": "onnx_int8"}
                    if rt_ok
                    else None
                ),
                temp_int8=temp_int8,
                policy_int8=policy_int8,
                runtime_override=runtime_override,
                runtime_override_reason=runtime_override_reason,
            )
        else:
            if runtime_override == "onnx_int8":
                raise error_cls(
                    "Cannot force onnx_int8 when INT8 candidate is unavailable or unverified."
                )
            reason = (
                "fp32_classifier_head_verification_failed"
                if (int8_present and not int8_head_ok)
                else "int8_candidate_unavailable_or_unverified"
            )
            gate_res = fp32_only_gate_result(
                val_eval_inputs["fp32_logits"],
                val_eval_inputs["labels"],
                temp_fp32=temp_fp32,
                fallback_reason=reason,
                macro_f1_drop_max=MACRO_F1_DROP_MAX,
                ece_increase_max=ECE_INCREASE_MAX,
            )

        cal_source = expected_pol_name if require_full_evidence else policy_fp32_path.name
        active_doc = build_active_model_manifest(
            model_name=verified["model_name"],
            model_version=model_version,
            training_rung=training_rung,
            gate_result=gate_res,
            tokenizer_files_sha256=verified["tokenizer_files_sha256"],
            split_manifest_sha256=split_sha,
            config_sha256=config_sha256,
            git_sha=git_sha,
            calibration_source=cal_source,
            schema_path=contract_root / "schemas/active_model.schema.json",
            provenance=provenance_mode,
            artifact_root=stage_dir,
        )
        atomic_write_json(stage_dir / "active_model.json", active_doc)
        rel_files = ["active_model.json", "onnx/model_fp32.onnx"]
        if int8_present:
            rel_files.append("onnx/model_int8.onnx")
        rel_files.extend(f"tokenizer/{f}" for f in REQUIRED_TOKENIZER_FILES)
        build_manifest_fn(stage_dir, rel_files)
        verify_manifest_fn(stage_dir / "MANIFEST.sha256", stage_dir)
        os.replace(stage_dir, out_dir)
        return {
            "out_dir": str(out_dir),
            "provenance": provenance_mode,
            "selected_runtime": gate_res["selected_runtime"],
            "fallback_reason": gate_res["fallback_reason"],
            "calibration_source": cal_source,
            "runtime_oof_verified": rt_ok,
        }
    except ExportGuardError as exc:
        shutil.rmtree(stage_dir, ignore_errors=True)
        raise error_cls(str(exc)) from exc
    except Exception:
        shutil.rmtree(stage_dir, ignore_errors=True)
        raise
