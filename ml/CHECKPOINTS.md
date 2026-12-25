# Checkpoint selection for baseline and tuned routing

**Confirmed by maintainer (`ivory-26`) for export-verification scope only** — R0 fold 0 (baseline) and R3 fold 1 (tuned) were confirmed in [PR #50 comment 8062988278](https://github.com/ivory-26/intent4shell/pull/50#issuecomment-8062988278) (standing confirmation recorded in [PR #50 comment 8071545419](https://github.com/ivory-26/intent4shell/pull/50#issuecomment-8071545419)). This authorizes Issue #6 export verification only — **not** merge, production activation, deployment, release freeze, or closing Issue #4.

## Why these folds

Measured on the same 1,000 validation examples at raw temperature 1. The [selection plan](configs/issue4_plan.json) and [selection code](src/oof_soup.py) rank folds by descending top-1 accuracy, then ascending raw NLL and fold index. Both winners led outright. Fold indices start at zero.

| Recipe | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Uniform soup | Greedy soup |
|---|---:|---:|---:|---:|---:|---:|---:|
| R0 vanilla | **70.8%** | 69.7% | 68.4% | 69.7% | 69.8% | 69.4% | 70.8% |
| R3 class weighted, LS 0.05 | 80.8% | **81.1%** | 79.7% | 80.1% | 79.7% | 80.0% | 81.3% |

Under [D4 and D20](../docs/DECISIONS.md), an ensemble must improve accuracy with a paired 95% confidence interval entirely above zero, avoid increasing expected calibration error (ECE), and have leakage-free calibration. The paired bootstrap used 10,000 resamples and seed 42. These intervals describe validation comparisons without adjustment for candidate search.

| Candidate vs best single | Accuracy change in percentage points | 95% interval in points | Raw ECE-15 change |
|---|---:|---:|---:|
| R0 uniform | -1.4 | [-2.7, -0.1] | -0.000696 |
| R0 greedy | +0.0 | [+0.0, +0.0] | +0.000000 |
| R3 uniform | -1.1 | [-2.1, -0.1] | +0.001154 |
| R3 greedy | +0.2 | [-0.7, +1.1] | +0.006950 |

R0 greedy kept only fold 0. R3 greedy averaged folds 1 and 0. It gained two correct predictions overall, with 12 improvements and 10 regressions (exact McNemar p = 0.8318). The interval crossed zero and ECE rose from 0.479078 to 0.486029. Nested ensemble calibration was also unavailable. The precomputed selection summaries have empty trace arrays. Each separate Kaggle `soup_trace.json` recorded all five steps.

## Which artifacts to verify

All ten run records report `smoke=false`, `selection=fixed_final` and `best_epoch=epochs_completed=3`. For a fold run, [the training loop](src/train_engine.py) updates the [best checkpoint](src/checkpointing.py) at the scheduled final epoch. [The fold runner](src/train_fold.py) records that selection. Validation ranks the completed folds. No holdout loss selects an epoch.

- Training revision — `0a3c9c77e4f56c7c8a14dde091f063179bbf7a1c`
- Canonical selection plan SHA-256 — `5004fe9fabaececc5fcb9e472f5513a3c6077888f4e5da085367609dc1da7577`
- [Split manifest](../contracts/splits.json) SHA-256 — `7b3aaa22421e9d3c03b18e6f8f52bb387103b15b037f5a6e8bf1f487279c3081`

Checkpoint digests come from the Kaggle session summaries and agree with the soup member metadata. The compact manifests exclude the remote weights. Rehash the retrieved binaries against these values before loading. Each selected fold trained on 7,202 examples and held out 1,801.

### Baseline — R0 fold 0

- Relative checkpoint path — `r0/runs/train_r0_rung0_vanilla_fold0_0a43f48143c0/checkpoint_best.pt`
- Checkpoint SHA-256 — `5a316e8a956f2366189fb8f403aed15b27d3323f70f2ddf8cf8c6f28234b7e9e`
- Training config hash — `ebf1b2de0ac31232088ce77e046684d581be9ae75400ca5f5368415d077ef42d`
- This fold's epoch 3 holdout archive SHA-256 — `07c0e8c31727c76d7bf4c0fb5cea7c5eafee87daba1743f90020ecdf047e47f8`
- Pooled five-fold OOF archive SHA-256 — `c864de9740a84f4d28dbbf4aa0bbd8f0a0a4c7279e34c3e511da81fa6ed04d5a`
- `routing_policy.baseline.json` SHA-256 — `08213d8d6ffd8bd890f3000f2123ecb430f68ef9939355ef1cac9d3155f5fd68`

### Tuned — R3 fold 1

- Relative checkpoint path — `r3/runs/train_r3_rung3_classweight_fold1_ab70827bf4a5/checkpoint_best.pt`
- Checkpoint SHA-256 — `a9d758594e0524c30d7d1ce2bd82f881fd75725689fdd8094915b40aeaa4974b`
- Training config hash — `8afb0c3865646ea4c6023fdd127f23faa33d613f94e711cda008f92cd64d395c`
- This fold's epoch 3 holdout archive SHA-256 — `872af1997d01ee618d8fa6797ded4d045cb36ef4e1c65b6918d716d246e81f42`
- Pooled five-fold OOF archive SHA-256 — `3783b134e5b36260bd69d7cda26aac4d05503052be74c72e4fa72b3bf75395ff`
- `routing_policy.tuned.json` SHA-256 — `d55a3fece6bebc85e3c1984fdd64135274d5b57d5ba833b71a52f1e1e9687e5c`

<details>
<summary>All ten contributing runs and their holdout archive digests</summary>

Each row links the run to its recorded checkpoint and the epoch 3 predictions for its held-out rows. All ten folds recorded `reload_holdout_max_abs_diff = 0.0` against their saved epoch 3 holdout logits (and `0.0` max absolute difference against their slice in the pooled OOF archive). These figures come from **local, uncommitted verification artifacts** (not committed in git): the Kaggle session summaries for R0 (`SHA-256: 58505b6f913c5830fcc9cc9791011f4b39de53aab185c6124f73c171837097a6`) and R3 (`SHA-256: 11d4e11616f0e6a7951d7f2c746f55d60fdd4ec01f1767e23354961b0feffb39`), plus the consolidated local check report `verification_results.json` (`SHA-256: 3a09cb329f701e70b625539c7db36ceb254f9f7cf2decd095d06f026cd40c92f`). To reproduce the reload check when a fold's `checkpoint_best.pt` and `epoch_3_val_logits.npz` are available locally:

```python
payload = load_verified_checkpoint(
    checkpoint_path,
    expected_hashes=expected_hashes,
)
model.load_state_dict(payload["model_state_dict"], strict=True)
model.eval()
```

Then run `ml.src.train_engine.evaluate_model` under `torch.inference_mode()` on that fold's `oof_calibration` holdout split with the original inference settings, and compute `np.max(np.abs(reloaded_logits - saved_fp32_logits))`.

| Run key | Held out | Checkpoint SHA-256 | Holdout archive SHA-256 |
|---|---:|---|---|
| `train_r0_rung0_vanilla_fold0_0a43f48143c0` | 1801 | `5a316e8a956f2366189fb8f403aed15b27d3323f70f2ddf8cf8c6f28234b7e9e` | `07c0e8c31727c76d7bf4c0fb5cea7c5eafee87daba1743f90020ecdf047e47f8` |
| `train_r0_rung0_vanilla_fold1_1a3f4c6302ea` | 1801 | `3be2f1f0ee7327c2b34e06c076d35ac70eef089e317976bc076391b597e04208` | `9ae8bf19f9c48c1e2895f9f38b2cb55d2d2da63ac88292ea9651075485742706` |
| `train_r0_rung0_vanilla_fold2_e0b294cbffe6` | 1801 | `71193cad6e70bab5ba57d46703aea9a3894d8d25b7a03f49d10e198552f0d5d7` | `e09560aa6e0d5c2a654a589a6994430c448c6bd5b64b0f4ad6ef866dd9b6011a` |
| `train_r0_rung0_vanilla_fold3_7b11ccadec98` | 1800 | `56a45a07be1d65d8586bba194ee879822acd0f79422a267a1732a610aa9b5704` | `c106106ff0e9a2ea7ed8125e5ee513b19187ab211680d97ca911055b5c20922e` |
| `train_r0_rung0_vanilla_fold4_d5f150a50f75` | 1800 | `156b6e6c93ee083b4ea2462cf4eb9dc96bb630ca18935dacd0b0016178ab116e` | `2a0e22f35db5649065ad3fc7d54a5f7a026ed65c7015f87da21510f24495137c` |
| `train_r3_rung3_classweight_fold0_d6c7f8eede3f` | 1801 | `3a346c019e203a95ee210f7ae409be82f1b7ddafe3646e993c0868a0b502b156` | `6cfda28acfdb728da2ad288aa71593ba4ffe711a33e6721cbbd40153fed2dabe` |
| `train_r3_rung3_classweight_fold1_ab70827bf4a5` | 1801 | `a9d758594e0524c30d7d1ce2bd82f881fd75725689fdd8094915b40aeaa4974b` | `872af1997d01ee618d8fa6797ded4d045cb36ef4e1c65b6918d716d246e81f42` |
| `train_r3_rung3_classweight_fold2_f6976566cce8` | 1801 | `5cea2340334946cf6bbe3772ac918c9354253d9d264afbe64b244f4c9fcb7185` | `842439bd84bb5d013523bf148359a3d88ba0a81eae1f8a2f88411691bb39120c` |
| `train_r3_rung3_classweight_fold3_30740c9a4ae2` | 1800 | `b1e46f796f3a5c12c394a014b63f9034e68d25a764c0c33e9d2798e59a5878b5` | `6f5151a6b1ef18175292b3b07a8348318831343a31d31919bcadb06fd6189bef` |
| `train_r3_rung3_classweight_fold4_02e2888f32c1` | 1800 | `d2bde88ed8d9c2125ff7263fa399e09abd6acc9970e18fefb361b195d2771fd0` | `c9eeffd7333a30d970e15f851cb54b61f22832111b3ffa84e69554bc9b2f3a86` |

</details>

## Calibration and routing

[Calibration](src/calibrate_policy.py) used a separate pooled five-fold out-of-fold (OOF) archive for each recipe. Each archive covers 9,003 `train_fit` examples. Each prediction came from the fold that held out that example. This provides a calibration proxy for the selected single checkpoint. The archive-to-policy link is recorded in the calibration evidence, outside the frozen policy schema.

Both measured v1.1.0 policies use `fit_source=oof`, `fit_split=train_fit`, raw energy temperature 1 and quantile 0.95. Threshold fitting used `train_fit` only. Both report `test_eval_count=0`.

| Role | Model version | Fitted temperature | Raw energy threshold |
|---|---|---:|---:|
| Baseline | `baseline-rung0-fold` | 0.3461706038528144 | -4.150376740058281 |
| Tuned | `tuned-rung3-fold` | 0.4048846259682442 | -4.066474806877157 |

| Policy | Predicted tier | Auto min p1 | Auto min margin | Auto max entropy | Assist min p1 |
|---|---|---:|---:|---:|---:|
| Baseline | HIGH | 0.4 | 0.2 | 0.35 | 0.1 |
| Baseline | MEDIUM | 0.4 | 0.0 | 0.3 | 0.1 |
| Baseline | LOW | 0.4 | 0.0 | 0.3 | 0.1 |
| Tuned | HIGH | 0.4 | 0.0 | 0.35 | 0.1 |
| Tuned | MEDIUM | 0.4 | 0.0 | 0.3 | 0.1 |
| Tuned | LOW | 0.4 | 0.0 | 0.3 | 0.1 |

The [backend loader](../backend/app/inference.py) expects separate files under `artifacts/policy/` for baseline and tuned. The confirmed mapping preserves that separation. In the measured outer-CV results, R3 predicted-HIGH auto-route precision was 96.89%, below the 99% target. Confirming checkpoint identities for export verification leaves routing safety, release freeze, and deployment approval open.

## Export checks still pending

[D19 and ADR-0015](../docs/adr/0015-quantisation-routing-stability.md) require the classification head to remain FP32. Compare FP32 and INT8 on identical validation IDs with temperature and policy held fixed. Maximum allowed Macro-F1 drop is 0.005 and ECE increase is 0.015. For each model, verify or refit the temperature, raw energy threshold and tier thresholds on genuine five-fold INT8 OOF predictions from `train_fit`. Use verified FP32 if INT8 parity or calibration cannot be established. Stop if FP32 cannot be verified. The official test stays sealed until the post-freeze evaluation.
