# BANKING77 validation evidence

Training commit `4a0f18c101e698a256cca1ffb9718694604d600b` used seed 42 and 9,003 training examples. These are exploratory single-seed validation results before calibration or routing rules.

Raw top-1 queue errors use 1,000 validation examples. Of these, 203 belong to HIGH-risk queues. The Downgrades column shows how many of those requests the model assigned to lower-risk queues.

| Run | Accuracy | Macro-F1 | Top 3 | NLL | ECE-15 | Wrong queue | Downgrades |
|---|---:|---:|---:|---:|---:|---:|---:|
| `rung0_vanilla` | 77.9% | 0.7193 | 91.9% | 1.670204 | 0.524786 | 85 | 28 |
| `rung1_ls0` | 82.0% | 0.7729 | 94.6% | 1.106819 | 0.382811 | 61 | 17 |
| `rung1_llrd_ls` | 82.2% | 0.7754 | 94.6% | 1.118831 | 0.391878 | 60 | 16 |
| `rung1_ls10` | 82.5% | 0.7854 | 95.1% | 1.131521 | 0.401979 | 58 | 15 |
| `rung2_rdrop` | 84.4% | 0.8149 | 95.4% | 0.972129 | 0.354464 | 46 | 9 |
| `rung3_classweight` | 85.5% | 0.8399 | 95.4% | 0.977459 | 0.381013 | 42 | 8 |
| `rung4_aug` | 84.9% | 0.8314 | 95.0% | 0.990002 | 0.381609 | 45 | 10 |

## Paired comparisons

Each row shows the second model minus the first in the indicated transition. The 95% percentile intervals use the same 10,000 paired resamples from NumPy default_rng(42). The p-values use exact two-sided McNemar tests on intent correctness. Accuracy is in percentage points.

| Transition | Accuracy | Macro-F1 | ECE-15 | Fixed / new errors | p |
|---|---:|---:|---:|---:|---:|
| rung0_vanilla → rung3_classweight | +7.6 [5.6, 9.6] | +0.1206 [0.0974, 0.1446] | -0.1438 [-0.1652, -0.1216] | 93 / 17 | 7.23723e-14 |
| rung1_llrd_ls → rung2_rdrop | +2.2 [1.0, 3.4] | +0.0396 [0.0233, 0.0553] | -0.0374 [-0.0497, -0.0249] | 30 / 8 | 0.000471987 |
| rung2_rdrop → rung3_classweight | +1.1 [0.0, 2.3] | +0.0249 [0.0081, 0.0421] | +0.0265 [0.0149, 0.0386] | 23 / 12 | 0.0895311 |
| rung3_classweight → rung4_aug | -0.6 [-1.4, 0.1] | -0.0085 [-0.0187, 0.0002] | +0.0006 [-0.0065, 0.0085] | 4 / 10 | 0.179565 |

## Support impact

Rung 3 fixed 47 baseline queue errors and introduced 4. It fixed 20 HIGH downgrades and introduced 0.

Counts at raw confidence ≥0.90 in table order are [0, 0, 0, 0, 0, 0, 0]. An error rate at zero coverage is undefined.

| Rung 3 intent | Support | Top 1 hits | Top 3 hits |
|---|---:|---:|---:|
| lost_or_stolen_card | 8 | 7 | 8 |
| card_swallowed | 6 | 3 | 5 |
| contactless_not_working | 4 | 3 | 3 |
| virtual_card_not_working | 4 | 0 | 4 |

Rung 3 classified 1 lost or stolen card requests as card arrival.

## Reproduction

Run `python -m ml.src.diagnose_ladder --help` at the repository root. Supply the measured training log and seven private summary paths. Each run directory must include all three validation archives and their metadata. The release contains the training log and curves. Logits stay outside Git.

- Training log SHA-256 `416acf24d8f04919ff72f99ac8a1cf45879ecdac012b50f5d67749171bb96a65`
- Training source SHA-256 `66d1341650bce1e0bf3f47ddb33016d02c6f908f281f69f7e431a64dafd2e1bb`
- Queue map SHA-256 `cf341a523d887614939acb61493572be5d517afa4fd0d955e8bb74a7a70d2cbf`
- Validation ID SHA-256 `3afa09cf0872b4dc5ec87d7733054d211b8fa30a7eeb36adb59e57bf398d8321`

| Run | Selected epoch | Validation archive SHA-256 |
|---|---:|---|
| rung0_vanilla | 3 | `f0882075e3e8b13f57ae560451e3322a83285c7d945715d57ade88dfef0db147` |
| rung1_ls0 | 3 | `e66ce609c2250789d112dff1e07b7ceee53ef78485cd26d9248748f460edf5e5` |
| rung1_llrd_ls | 3 | `a2dbd501606a3a5e2785a3b073784f032532608e16411a01df86ff6f0a7783a6` |
| rung1_ls10 | 3 | `12a60cc69da3e26f808d8144f0dfae19422d9e09c6873794946394d2ccd75c1d` |
| rung2_rdrop | 3 | `47a2c9cb35717eb8b50edf7217a085e5b2b86a58dec258c5745cacc992e56d93` |
| rung3_classweight | 3 | `75a2c50c083c800d15719f35f0ba8ec35bf7d2f91a67d8f724dd0bdae082df87` |
| rung4_aug | 3 | `913367f6b0e4448de95c2cca8d1cd7cda9d2b40e665493bda2ba0de3da3d900c` |
