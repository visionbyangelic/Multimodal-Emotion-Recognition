# EmotiWave 🌊 — Robust Multimodal Emotion Recognition

**v1 — clean rebuild from scratch (27 Nov 2026).** The v0 build is
preserved untouched in `../v0/` (audited at commit f44da10). This
folder is the new main build. Nothing in v1 is copied from v0.

## Corrections — 27 November 2026

A re-audit of v0 found errors in its results and descriptions. They
are not carried into v1; v1 is written from the corrected
specification instead. Summary of what was wrong in v0:

1. The Notebook 2 training loss went negative because training fed
   raw emotion intensities (range 0–3) as targets to
   `BCEWithLogitsLoss`, not because of class weights or
   overconfidence. The loss after ~epoch 34 was not a valid training
   objective. v1 trains on binarised targets only (present iff
   intensity > 0) and asserts loss ≥ 0 every epoch.
2. The "Learned Modality Importance" heatmap in Notebook 2 was
   plotted from random numbers, not measured from the model. It is
   gone, and Finding #5 is retracted. v1 makes no attention claim
   it has not measured.
3. The missing-modality ablation was run on the final epoch-53
   model, never on the saved best checkpoint (epoch 38). No test
   number exists for the best v0 model. v1 evaluates only a
   checkpoint loaded from disk.
4. The v0 test evaluation never cleaned NaN feature values, while
   training and validation did. The reported test macro-F1 of 0.0808
   is an artefact of that evaluation, below the trivial always-Happy
   baseline (0.1262). v1 sanitises at the source and counts NaNs per
   split.
5. The v0 architecture diagram showed a 151-token sequence; the code
   mean-pooled each modality to a single token before the
   Transformer, so it attended over 4 tokens. v1.0 keeps that
   4-token model and calls it a mean-pooled Transformer.
6. Class weighting was never tested in Notebook 1 (unweighted
   CrossEntropyLoss). The headline claim that weighting "fails" is
   withdrawn; v1 tests weighting properly (train-split `pos_weight`).

The v0 headline validation numbers (0.2739 and 0.3011) are validation
numbers, not test results, and are not quoted as v1 results.

## What v1 does

One shared multi-label task (6 emotions, present iff intensity > 0),
one shared video-grouped stratified split (speaker IDs are not
recoverable from the MOSEI files used, so no speaker-independence
claim), sanitisation at the source, best-checkpoint evaluation on
test, per-class thresholds tuned on validation only, always-Happy
baseline + bootstrap CIs + per-class reports, 3 seeds for the
flagship number. CMU-MOSEI primary; SAMSEMO (English subset,
zero-shot) as the cross-dataset evaluation, MELD parked as a later
optional check; MIME access requested in parallel (never gates v1).

## Results — corrected re-run, 27 November 2026

Run on a Kaggle GPU notebook (T4 x2), 3 seeds, best checkpoint only.
Full tables in `results/v1_results.md`; ablation in
`results/ablation.md`. The run notebook is public:
https://www.kaggle.com/code/nerdyalgorithm/emotiwave-v1-data-prep
(Version 5; the per-seed JSON reports live there — Version 4's
downloadable Output holds the same numbers, pre-fix files without
the recorded seed key).

**Flagship test macro-F1: 0.6400 ± 0.0141** (mean ± std over 3
seeds, test n = 361 videos), against an always-Happy baseline of
0.1535 and always-negative 0.0000 on the same test set. v0's
Notebook 2 scored 0.0808 on its own test set, below its 0.1262
baseline — the P0 fix (sanitised test path, binarised BCE,
best-checkpoint evaluation) is what moved the number.

| seed | checkpoint epoch | test macro-F1 | 95% CI |
|------|------------------|--------------|--------|
| 42 | 19 | 0.6251 | [0.5942, 0.6543] |
| 7 | 24 | 0.6418 | [0.6112, 0.6692] |
| 123 | 38 | 0.6531 | [0.6235, 0.6801] |

Best validation macro-F1: 0.6666 / 0.6686 / 0.6717. Loss stayed
≥ 0 every epoch in all 3 seeds (min epoch losses 0.5434 / 0.5428 /
0.5315); 0 NaN batches skipped.

Per-class test F1 (mean over 3 seeds): Happy 0.9262 ± 0.0015
(support 308), Sad 0.7157 ± 0.0108 (192), Anger 0.6362 ± 0.0184
(150), Surprise 0.5096 ± 0.0128 (114), Disgust 0.4956 ± 0.0247
(98), Fear 0.5567 ± 0.0242 (144).

Read with the disclosures, not without them: thresholds were tuned
per seed on validation only (no single "the" threshold set — Happy
0.10–0.15, Sad 0.20–0.25, Anger 0.25–0.35, Surprise 0.25–0.45,
Disgust 0.35–0.45, Fear 0.35–0.50); validation was used both for
checkpoint selection and threshold tuning on the same 370-video
set, and the validation–test gap is 0.019–0.042 per seed; Happy's
0.9262 is prevalence-driven (308 of 361 test videos carry Happy);
the split is video-grouped, not speaker-grouped; ±0.0141 is the
3-seed sample standard deviation, not a confidence interval for
the mean.

Missing-modality ablation (same task, split and checkpoints;
dropped modalities simulated by zeroed features): full model
0.6400; visual only 0.5586; text only 0.5248; text+visual 0.5922;
text+audio 0.5730; audio+visual 0.4411; audio only 0.3398. Visual
alone carries the most single-modality signal, audio alone the
least, no subset matches the full model. Text alone varies the
most across seeds (0.4049 / 0.5900 / 0.5794), so its mean is the
least certain estimate. See `results/ablation.md`.

## Layout

```
v1/
  README.md                  this file
  requirements.txt           pinned versions
  configs/config.yaml        all hyperparameters, seeds, paths
  src/emotiwave/
    labels.py                task definition (binarise rule, SDK order)
    data.py                  load .csd, nanmean pool, sanitise at source
    splits.py                one shared grouped stratified split
    model.py                 MeanPooledTransformer + PackedBiLSTM baseline
    train.py                 binarised BCE, best-checkpoint saving
    thresholds.py            per-class thresholds, validation only
    baselines.py             always-Happy / always-negative
    evaluate.py              best-checkpoint eval, per-class report, bootstrap CIs
  scripts/
    prepare_data.py          fetch, verify, NaN audit, label census, split
    train.py                 train one seed
    evaluate.py              test eval (+ 7-config ablation with --ablate)
    report.py                combine per-seed reports
  tests/                     numpy-only tests run on any machine (no torch)
  results/
    v1_results.md            flagship + per-class tables (regenerated)
    ablation.md              7-config missing-modality ablation
  docs/                      DATA_AND_COMPUTE.md, CORRECTIONS_APPLIED.md
  V1_PLAN.md                 design, decisions, run order
```

## How to run

```bash
pip install -r requirements.txt
python scripts/prepare_data.py --data-dir data/raw --out data/processed
python scripts/train.py --config configs/config.yaml --seed 42 --data data/processed --out runs/seed42
python scripts/train.py --config configs/config.yaml --seed 7  --data data/processed --out runs/seed7
python scripts/train.py --config configs/config.yaml --seed 123 --data data/processed --out runs/seed123
python scripts/evaluate.py --checkpoint runs/seed42/best.pt --data data/processed --out runs/seed42/test_report.json --ablate
python scripts/report.py --reports runs/seed42/test_report.json runs/seed7/test_report.json runs/seed123/test_report.json --out results/v1_results.md
```

Recommended run environment: Kaggle GPU notebook or Colab T4 (see
`docs/DATA_AND_COMPUTE.md`). This VM has no torch and no GPU; the
numpy-only tests run here, the training run does not.

## Data

CMU-MOSEI (Zadeh et al. 2018), 23,453 segments, 1,000 speakers.
Features: GloVe 300-d (text), COVAREP 74-d (audio), FACET 35-d
(visual, Transformer stream) / OpenFace 713-d (visual, LSTM stream).
Practical source: public HF mirror `reeha-parkar/cmu-mosei-comp-seq`
(unofficial mirror; original links down; v0 used Kaggle id 6294994).
Label order `[sentiment, happy, sad, anger, surprise, disgust, fear]`,
sentiment dropped. See `docs/DATA_AND_COMPUTE.md` for provenance.

## Limitations (stated in advance)

- No speaker-independence claim unless a video→speaker mapping is
  recovered (see `scripts/prepare_data.py`).
- The 4-token model has no temporal attention; the 151-token variant
  is a config flag, ablated only after the corrected 4-token number.
- "Missing modality" in v1.0 is a zeroed-feature simulation (the
  dropped modality still enters as a bias token); true token-dropping
  is v1.1.
- No interpretability claim beyond measured attention/attribution.
