# IntentFit Domain Glossary

The shared language for the fintech support-routing domain used by this project. Definitions
describe meaning, not implementation. Where several words compete, use the bolded term.

## Support domain

**Intent**:
One of 77 supported customer-support reasons in BANKING77 (for example, `card_swallowed`).
_Avoid_: category, topic, label class (use those only for generic ML discussion).

**Support queue**:
An operational team that owns a group of intents end to end; there are eight (for example,
ATM & Cash). A queue is the destination of routing, not a single intent.

**Risk tier**:
The operational cost class of a queue: HIGH, MEDIUM, or LOW. HIGH queues (Fraud & Card
Security, Account Access & Security) carry the strictest automation floors.
_Avoid_: priority (that implies urgency, not misroute cost).

**Routing decision**:
The three-way outcome for a message: auto-route, agent assist, or human escalate.
_Avoid_: prediction (the model predicts an intent; the router makes a routing decision).

**Route action**:
The canonical value of a routing decision — `AUTO_ROUTE`, `AGENT_ASSIST`, or
`HUMAN_ESCALATE`. `AUTO_ROUTE` sends the ticket to a queue without review; `AGENT_ASSIST`
offers Top-3 candidates and a recommendation to a specialist; `HUMAN_ESCALATE` requires human
review before any queue assignment.

**Review recommendation**:
The routing decision presented to support staff in plain language (no review, suggested
review, mandatory review). It is the same three-way outcome as route action, not a fourth
outcome.

**Needs review**:
True when the route action is `AGENT_ASSIST` or `HUMAN_ESCALATE`; false for `AUTO_ROUTE`.

**Reason code**:
A stable machine-readable token explaining which rule produced a routing decision (for
example, OOS flagged, cross-queue conflict, below a tier floor). Reason codes are not free text.

**Triage**:
The single-message surface where a support agent or evaluator submits fresh text and sees the
predicted intent, calibrated confidence, and review recommendation with supporting signals.
_Avoid_: playground, demo input.

**Batch intake**:
Submitting many messages (CSV/JSON upload or paste) for routing, scoring when labels exist,
and downloading predictions.

**Event-day input**:
Message data supplied by organizers during the evaluation window. It is scored for inference
only and is never used for training, calibration, or threshold selection.

**Error taxonomy**:
The structured classification of model failures (for example, semantic overlap, informal
phrasing, out-of-scope misroute) computed from out-of-fold examples.

**Failure gallery**:
A curated set of out-of-fold error examples with their signals, predicted intent, true intent,
and failure family. It is evidence, not cherry-picked exceptions.

## Uncertainty and signals

**Calibrated confidence**:
A probability for the top-1 intent that has been mapped through a temperature fitted on
out-of-fold predictions, so that saying "80%" is right about 80% of the time.
_Avoid_: score, certainty, raw confidence.

**Raw confidence (raw softmax)**:
The uncalibrated top-1 softmax probability of a model before temperature scaling. It is
labelled explicitly whenever shown for the baseline.

**Temperature scaling**:
A single-parameter calibration method that divides logits by a positive temperature fitted to
minimize negative log-likelihood on out-of-fold predictions.

**Top-1 / Top-2 / Top-3**:
The one, two, or three intents with the highest predicted probabilities for a message.

**Margin**:
The difference between the top-1 and top-2 probabilities. A small margin means two intents are
close competitors.

**Normalized entropy**:
The Shannon entropy of the 77-class probability distribution divided by the natural log of 77,
in [0, 1]. High values mean the mass is spread across many intents.

**Energy score**:
A scalar derived from the logits of a message that tends to be larger for messages that do
not belong to any supported intent. It is an out-of-scope guardrail signal, not a probability.

**Out-of-scope (OOS)**:
A message that does not meaningfully match any of the 77 supported intents (for example,
unrelated small talk or unsupported financial topics). OOS is not a 78th intent; it is a
routing guardrail outcome.

**OOS probe**:
A labelled, source-tagged evaluation set of synthetic messages that are out of scope (far and
near domain), used to measure detector quality. It is never training or calibration data for
the classifier.

**Cross-queue dual-intent conflict**:
When the top two predicted intents belong to different support queues and their probabilities
are close enough that the router will not choose a single queue automatically.

**Baseline (Rung 0)**:
Our own vanilla fine-tune of the public pre-trained DistilBERT model on the training-fit split
with a fixed, standard recipe and no calibration or regularization tricks. It is the only
comparison baseline; there are no organiser-supplied baseline scores.

**Tuned model**:
The model produced by the selected recipe and training rung after calibration and threshold
fitting. It is a single DistilBERT-family checkpoint, not an ensemble of model families.

**Rung**:
One step of the controlled fine-tuning ladder (Rung 0 vanilla baseline, Rungs 1–4 adding
LLRD/cosine/label smoothing, R-Drop, class weighting, and train-only noise augmentation).
Rung 5 (SupCon) is not run.

**Validation split (`val`)**:
A stratified 10% slice carved from the BANKING77 training portion, used only for selection
decisions such as fold/soup choice, epoch choice, the ONNX parity gate, and preset sanity.

**Training-fit split (`train_fit`)**:
The remaining 90% of the BANKING77 training portion, used for the five-fold out-of-fold
procedure that fits calibration, thresholds, and error analysis.

**Out-of-fold (OOF) prediction**:
A prediction for a training-fit example made by a model that never saw that example in
training. OOF predictions are the only data used to fit temperature, energy quantiles, and
routing thresholds.

**Sealed test split**:
The official BANKING77 test portion (3,080 rows). It is held untouched for one reporting pass
after the model and policy are frozen; it never informs selection, calibration, or thresholds.

**LOFO calibration (leave-one-fold-out)**:
A procedure for calibrating an averaged model (soup) on out-of-fold predictions by scoring
each held-out fold with the model built without that fold.

**Uniform soup**:
The checkpoint produced by averaging the weights of the five fold models. It is a single model
at inference time.

**Greedy soup**:
A checkpoint built by greedily adding fold models to an average only when it improves
validation performance. It is benchmarked and shipped only under the tie rule.

**Noise augmentation**:
Lightweight, label-preserving perturbations (typos, contractions, dropped punctuation) applied
only to training rows and only within the training portion of each fold. It is documented with
before/after examples.

**Synthetic stress probe**:
A source-tagged set of handcrafted and offline-LLM-generated messages covering typos, slang,
dual intent, and out-of-scope text, used for directional robustness reporting only.

**Slice**:
A named subgroup of evaluation examples (for example, typo/slang, short text, high-risk tier)
for which metrics are reported separately.

**Provenance**:
The recorded origin and role of data or a result — public dataset, synthetic probe, event-day
input, measured or projected — needed to interpret a claim.

**Cost unit**:
One unit of expected operational cost, defined for this project as one unnecessary agent
touch (about four minutes of specialist time). Cost matrix weights are assumptions, not
measured finance figures.

**Expected cost**:
The average cost per message under a stated cost matrix and routing policy, computed from
predicted actions and outcomes. It is reported with sensitivity ranges.

**CM-TO (cost-matrix threshold optimization)**:
Fitting routing thresholds on OOF predictions to minimize expected cost (formerly called
"Option B").
_Avoid_: Option B.

**NL-DW (noisy-label downweighting)**:
A gated, human-inspected experiment that lowers the loss weight of suspected mislabelled
training rows without deleting them (formerly called "Option B").
_Avoid_: Option B.

**Auto-route precision**:
Among messages the router auto-routes, the fraction routed to a queue consistent with the
true intent's queue (or exact intent where stated). Reported with its coverage.

**Coverage**:
The fraction of messages on which the policy takes an automatic action rather than escalating
or asking for assistance.

**Risk–coverage curve**:
A plot of selective performance (accuracy or precision) as coverage is varied by a confidence
signal. AURC/E-AURC summarize the curve.

**ECE (expected calibration error)**:
A binned average gap between predicted confidence and observed accuracy across confidence
bins. It is reported for raw and calibrated models on the stated split.

**Brier score**:
The mean squared error of predicted probabilities against one-hot truth (multiclass, summed
over classes, unscaled in [0, 2]).

**Paired bootstrap confidence interval**:
A resampling interval computed by resampling evaluation rows and recomputing a metric
difference between two models on the same rows, preserving pairing.

**McNemar test**:
A paired significance test comparing whether two models are right or wrong on the same
examples, reported alongside confidence intervals for the delta.
