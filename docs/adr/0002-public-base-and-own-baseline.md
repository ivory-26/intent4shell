# ADR-0002: Public DistilBERT base and our own Rung 0 baseline

**Status:** accepted (2026-12-24)

## Context
The original IntentFit overview said an organiser would supply a task-specific DistilBERT
checkpoint, label mapping, splits, and baseline results. The organiser's later clarification
(2026-12-24) superseded this: only public `distilbert/distilbert-base-uncased` and
`PolyAI/banking77` are provided; teams fine-tune themselves; no organiser weights, splits, or
baseline scores will be distributed.

## Decision
Train from the public pretrained DistilBERT base on the public BANKING77 training portion. Define
**Rung 0 baseline** as our own vanilla fine-tune (AdamW 2e-5, linear schedule no warmup, 3 epochs,
batch 32, max_length 128, seed 42; no LLRD, label smoothing, R-Drop, class weights, or
augmentation). Every candidate rung starts from the pretrained base (no chaining). Remove every
stand-in/organizer-swap concept from configs, paths, UI, and docs.

## Alternatives considered
- Keep a stand-in/organizer swap abstraction for a checkpoint that will never arrive — dead
  complexity and misleading docs.
- Use the raw pretrained model zero-shot as baseline — it has an untrained classification head,
  so this is not a meaningful comparator.

## Consequences
- We own the EDA, split manifest, baseline training, and model card.
- "Baseline vs tuned" is fair by construction (same data, split, preprocessing, seed, epoch
  budget), but we must actually train and document Rung 0 before any comparison claims.
- No external asset dependency blocks training; the full runway is available on Kaggle T4 x2.
