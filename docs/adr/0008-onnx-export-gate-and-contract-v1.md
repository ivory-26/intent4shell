# ADR-0008: ONNX FP32/INT8 gate, per-model artifacts, Stack A pins, contract v1

**Status:** accepted (2026-12-24)

## Context
Production/Modal images must exclude torch and run lean CPU inference. Dynamic INT8 quantization
usually shrinks DistilBERT dramatically, but it can change accuracy and calibration on a 77-class
task. The ML toolchain has verified version conflicts: `optimum-onnx 0.1.0` pins
`transformers<4.58`, while latest transformers is 5.x; `tokenizers>=0.20` now resolves to a
breaking 1.0.0; `datasets 5.x` conflicts with `transformers 4.57.6`'s `hub<1.0`.

## Decision
Export ONNX FP32 and dynamic INT8 for **both** baseline and tuned models (per-model
`active_model.json`), gate INT8 on `val`: if ΔMacro-F1 > 0.005 or ΔECE > 0.015 versus FP32,
select `onnx_fp32`; else `onnx_int8`. Quantization excludes the classifier head; if INT8 is
selected, refit/verify T, energy, and thresholds on INT8 OOF or fall back conservatively. Use
**Stack A** pinned versions (`transformers==4.57.6`, `optimum==2.1.0`,
`optimum-onnx[onnxruntime]==0.1.0`, `onnx==1.24.0`, `tokenizers==0.22.2`, `torch==2.10.0` CPU,
`datasets==4.5.0`, `accelerate==1.16.0`) with **Stack B** fallback (native transformers 5.x +
`torch.onnx.export(dynamo=True)` + ORT `quantize_dynamic`). Freeze contract v1.0.0 additions:
explicit judged fields (`predicted_intent`, `confidence`, `review_recommendation`,
`needs_review`), per-model policy files, canonical report names including `k6_summary`, and the
reason-code enum.

**Maintainer override (2026-12-25, ivory-26):** Per
https://github.com/ivory-26/intent4shell/issues/6#issuecomment-8073272034,
both `baseline` (R0 fold 0) and `tuned` (R3 fold 1) passed the INT8 v2 numerical parity gate on
`val` (`n = 1,000`; `parity_gate.passed: true` remains recorded unchanged). The repository owner
explicitly approved `selected_runtime: "onnx_fp32"` for both release roles. INT8 routing
stability checks are diagnostic-only; INT8 remains an alternative candidate artifact; existing
routing policies remain unchanged; and this confirmation is not automatic deployment approval.

## Alternatives considered
- Unpinned latest packages — unresolvable/breaking; rejected after verification.
- Export only tuned model — compare endpoints need baseline too; rejected.
- Always serve INT8 without gate — risks silent quality loss; rejected.

## Consequences
- Export runs early to de-risk; gate outcomes are recorded and visible in `/healthz`.
- Per-model runtime resolution is explicit; missing files fail fast in live mode.
- PyTorch FP32 exists only in the local bench image for comparison; never in prod/Modal.
