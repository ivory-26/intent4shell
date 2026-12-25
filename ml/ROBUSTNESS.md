# Robustness, OOS Protocol & OOF Error Taxonomy (Issue #5)

This document summarizes the evaluation-only robustness assets, out-of-distribution (OOS)
protocol, and out-of-fold (OOF) failure analysis built for IntentFit (`ml/05-robustness`).
No synthetic row is ever used for training, calibration, or headline in-distribution metrics.
No raw customer text or private row IDs appear in this document.

## 1. Synthetic Stress Dataset (`ml/probes/messages_stress.csv`)

- **Size & structure:** `300` rows (`300` unique IDs, `300` unique normalized texts), generated
  deterministically by `ml/probes/build_messages_stress.py` from **`60` base scenarios** and
  **`240` deterministic variants** (5 transforms per base scenario).
- **Provenance disclosure:** Explicitly labelled synthetic (`source`: `synthetic_draft_base` = `60`,
  `synthetic_draft_variant` = `240`). Evaluation-only; never presented as field evidence.
  Note: duplicate-disambiguation suffixes (`"(case N)"`) are appended deterministically in
  `ml/probes/messages_stress.csv` when transforms collide on normalized text; treat exact-string
  uniqueness as a generator invariant rather than natural user variation.
- **Category coverage:** `typo_slang` (`50`), `short_underspecified` (`50`),
  `polarity_contrast` (`50`), `long_complex` (`50`), `dual_intent_ambiguous` (`25`),
  `high_risk` (`25`), `near_oos` (`25`), `far_oos` (`25`).
- **Leakage check:** `0` exact normalized-text overlaps with `train_fit` (`9,003` rows).
- **SHA-256:** `141361fcdd57d65a30686edb54a1b6c4cc706b1032a32a4566cd4687ca0171f4`.

## 2. Frozen OOS Probe (`ml/probes/oos_probe.csv`) & Bake-Off

- **Size & structure:** `220` synthetic rows (`id,text,source,subtype`; `source=synthetic_authored_draft`):
  Per-row handwritten vs. offline-LLM attribution was not recorded at authoring time, so the
  uniform `synthetic_authored_draft` tag is retained as an honest provenance boundary (evaluation-only;
  never training, calibration, or field evidence).
  - **Far-OOS (`110`):** `far_unrelated` (`20`), `far_gibberish` (`19`), `far_weather` (`18`),
    `far_travel` (`18`), `far_tech` (`18`), `far_commerce` (`17`).
  - **Near-OOS (`110`):** `near_branch` (`20`), `near_loans` (`18`), `near_investments` (`18`),
    `near_crypto` (`18`), `near_insurance` (`18`), `near_tax` (`18`).
- **Deterministic split (`ml/src/oos_probe.py`):** `split_oos_probe(seed=42, calib_fraction=0.5)`
  groups paraphrase families by SHA-256 hash of `"{seed}:{subtype}:{family_key}"` into disjoint,
  subtype-balanced `probe_calib` and `probe_eval` partitions before scoring.
- **Detector comparison (`ml/src/oos_bakeoff.py`):** Compares **Energy**, **MaxLogit**, **MSP**,
  **entropy**, and **margin** on identical `probe_eval` IDs/thresholds (AUROC, FPR@95%TPR,
  TPR@1%FPR, ID flag rate, OOS recall). No Mahalanobis baseline (per D6 / ADR-0006). Threshold
  fitting enforces a strict `ALLOWED_THRESHOLD_FIT_SPLITS` allowlist (`train_fit`, `oof`) so
  `val`, `test`, `probe_calib`, `event_day_input`, and arbitrary strings are rejected; the legacy
  `allow_heldout_eval` parameter is deprecated and ignored.
- **Post-freeze limitation:** **`probe_eval` bake-off numbers are `NOT_YET_MEASURED`.**
  Scoring runs once after model and policy freeze; no OOS metrics are fabricated here. Existing
  pre-freeze OOS development evidence lives in the Issue #3 LS × OOS probe diagnostic (separate from
  reserved `probe_eval`).

## 3. OOF Error Taxonomy (`ml/src/error_analysis.py`)

- **Provenance & fold guard:** Built strictly from clean `train_fit` 5-fold OOF predictions
  (`9,003` rows, `policy_sha256=d55a3fece6bebc85e3c1984fdd64135274d5b57d5ba833b71a52f1e1e9687e5c`),
  validating all 5 holdout digests, tracked split hash, and replayed per-fold decisions.
- **Measured `R3` OOF error total:** **`1,831` errors** out of `9,003` rows (`v4` SHA-256
  `71c158f1...d6a0`, historical `v5` with tokenizer lengths SHA-256 `44fe3bdc...eede`).
  Re-running the committed CLI with verified `train_fit` text, hash, and DistilBERT pre-truncation
  token-count maps reproduced all `1,831` records, `6` family counts, `8` slice counts, confusable
  pairs, decision impact, and `137` `cross_queue_conflict` flags with zero raw text emitted
  (`v5` reproduction SHA-256 `df6f6711...2dea`).
- **Reproducible CLI command (local private text/token inputs remain gitignored; zero raw text is
  written to output):**

  ```bash
  python -m ml.src.error_analysis \
    --oof artifacts/oof/r3 \
    --policy artifacts/policy/routing_policy.tuned.json \
    --sidecar tmp/issue-4/r3_policy_sidecar.json \
    --outer-actions tmp/issue-4/outer_actions_reconciled.npz \
    --text-hashes tmp/issue-5/train_fit_text_hashes.json \
    --texts-json tmp/phase5d-6i/private/train_fit_texts.json \
    --token-counts-json tmp/phase5d-6i/private/train_fit_token_counts.json \
    --max-token-length 128 \
    --splits artifacts/splits.json \
    --provenance measured \
    --out tmp/phase5d-6i/error_taxonomy.v6_candidate.json
  ```

  In `--provenance measured` mode, `--texts-json` is mandatory (hashes or token counts alone cannot
  reproduce lexical/typo/word-length slices), input text hashes must match every `train_fit` ID,
  and `--token-counts-json` rejects booleans and negative integers.
- **Family counts & decision impact (distinguishing wrong intent vs wrong queue):**

| Failure family | OOF errors (`n`) | Wrong `AUTO_ROUTE` (wrong queue) | Unnecessary `AGENT_ASSIST` | Unnecessary `HUMAN_ESCALATE` |
|---|---:|---:|---:|---:|
| `cross_queue_semantic_confusion` | `576` | `240` | `0` | `0` |
| `entity_or_polarity_mismatch` | `209` | `5` | `46` | `4` |
| `short_underspecified_input` | `137` | `17` | `22` | `4` |
| `informal_language_typo_failure` | `23` | `2` | `4` | `1` |
| `ambiguous_or_noisy_ground_truth` | `4` | `0` | `1` | `0` |
| `other` (incl. same-queue confusions) | `882` | `0` | `297` | `43` |
| **Total** | **`1,831`** | **`264`** | **`370`** | **`52`** |

  A wrong predicted intent inside the **same operational queue** incurs `0` primary queue-level
  cost under `AUTO_ROUTE` (separate from intent-level sensitivity in `EVALUATION.md` §5).
- **Pre-truncation token length check (`distilbert/distilbert-base-uncased` tokenizer @ `12040acc`):**
  On all `9,003` `train_fit` rows (incl. special tokens): min `4`, median `13.0`, p95 `36.0`,
  p99 `51.0`, max `98`, **`>128` truncated count = `0`** (zero truncation at `max_length=128`).
- **Slices (`error_taxonomy.v5.json`):** `all_train_fit_oof` (`9,003` / `1,831` err),
  `high_risk_true_tier` (`1,846` / `383` err), `rare_classes_lt50` (`68` / `43` err:
  `virtual_card_not_working` `37/37` errors and `contactless_not_working` `6/31` errors),
  `short_le_5_tokens` (`610` / `137` err), `long_gt_p95_tokens` (`446` / `140` err),
  `typo_slang_cue` (`68` / `27` err), `dual_intent_cross_queue` (`197` / `137` err).
- **Top cross-queue HIGH-risk confusable pairs (OOF counts):**
  1. `lost_or_stolen_card` ↔ `card_arrival` (`fraud_card_security` ↔ `cards_ordering`): `31`
  2. `card_payment_not_recognised` ↔ `transaction_charged_twice` (`fraud_card_security` ↔ `fees_fx`): `12`
  3. `cash_withdrawal_not_recognised` ↔ `declined_cash_withdrawal` (`fraud_card_security` ↔ `atm_cash`): `12`
  4. `pin_blocked` ↔ `get_physical_card` (`account_access_security` ↔ `cards_ordering`): `10`
  5. `cash_withdrawal_not_recognised` ↔ `pending_cash_withdrawal` (`fraud_card_security` ↔ `atm_cash`): `8`

## 4. Failure Gallery & Near-OOS Acceptance Discrepancy

- **Gallery count:** Historical `v5` contains **`12` OOF examples** across **`6` families**
  (`2` per family), including confident wrong auto-routes, same-queue confusions, and
  short/underspecified rows. The updated `error_analysis.py` builder additionally runs a bounded
  inverted-index char 3-gram Jaccard scan (`df <= 250`, threshold `>= 0.80`) over the `1,831` OOF
  errors and appends the top near-duplicate pair using hashed pair references (verified in
  `error_taxonomy.v6_candidate.json`, SHA-256 `ae806cb4...592f`: **`14`** gallery entries, adding
  exact normalized duplicate pair `[75ab9b66337d]` — `pending_top_up -> top_up_failed`
  (`AGENT_ASSIST`, `p1=0.353`) vs `pending_top_up -> top_up_reverted` (`AUTO_ROUTE`, `p1=0.417`),
  zero raw text emitted).
- **Near-duplicate scan findings (`1,831` `R3` OOF errors):** **`3` exact normalized duplicate
  groups** and **`45` near-duplicate pairs** with char 3-gram Jaccard `>= 0.80` (two exact pairs
  share both true and predicted intents; one exact pair shares true intent with different predicted
  intents; top non-exact pair Jaccard = `0.9638`).
- **Honest discrepancy on "near-OOS miss":** Issue #5 lists *"near-OOS miss"* inside the
  embedded gallery alongside OOF-only rules. Because `error_taxonomy.json` must contain
  **in-distribution `train_fit` OOF errors only** and `probe_eval` remains **sealed until
  post-freeze**, `near_oos_probe_companion` is explicitly recorded as `n=0, error_count=0,
  synthetic=true`. No OOF near-OOS example is fabricated and `probe_eval` is not unsealed.
  Post-freeze companion procedure: once `oos_bakeoff.py` scores sealed `probe_eval`, emit near-OOS
  misses in a separate synthetic companion artifact (`eval_summary.oos` + companion list, zero
  mixing into `train_fit` OOF records).

## 5. Exploratory Virtual-Card Top-3 Review Rule (`REJECTED`)

Motivated by `virtual_card_not_working` having `0/37` top-1 accuracy while appearing in top-3 on
`31/37` (`83.8%`) R3 OOF rows, a single predefined inference-time rule rerouted `AUTO_ROUTE`
predictions to `AGENT_ASSIST` when top-1 was one of `{getting_virtual_card,
get_disposable_virtual_card, disposable_card_limits}` and `virtual_card_not_working` appeared in
positions 2–3 (ground truth used exclusively for scoring):

- Wrong automatic queue assignments prevented: **`30`** (`264 → 234`; `32 → 2` on target intent)
- Additional agent reviews required: **`228`** (`986 → 1,214`)
- Correct-queue automatic routes deferred: **`198`** (`162` correct-intent)
- Reviews per prevented error: **`7.60`** (vs `6.0` break-even under `3.0 / 0.5` weights)
- Primary cost impact: **`+24.0` additional cost units** (`2,126.0 → 2,150.0`, worse in `4/5` folds)
- **Decision:** **`REJECTED`** under existing cost assumptions. No policy was changed and no
  measured human-review success is claimed. Post-hoc analysis caveats apply (rule was formulated
  after inspecting `train_fit` OOF errors).

## 6. Verification & Post-Freeze Remaining Items

- **Automated tests:** `ml/tests/test_issue5_robustness.py`,
  `ml/tests/test_issue5_error_fixes.py`, `ml/tests/test_taxonomy_folds.py`,
  `ml/tests/test_oos_bakeoff_hardening.py`, and `ml/tests/test_error_analysis_cli.py`.
- **Remaining post-freeze:** run `ml/src/oos_bakeoff.py` on sealed `probe_eval`, run stress-slice
  inference evaluation, emit final `eval_summary.oos`, and record near-OOS misses as a separate
  synthetic companion artifact. Owner scope confirmation recorded on PR #54
  (`https://github.com/ivory-26/intent4shell/pull/54#issuecomment-8074020735`): uniform
  `synthetic_authored_draft` tag accepted, OOF-only taxonomy with `near_oos_probe_companion` at
  `n=0` accepted, and pre-freeze merge timing accepted (`probe_eval` and `test` stay sealed).
