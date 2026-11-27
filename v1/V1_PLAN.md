# EmotiWave v1 — plan (built from scratch, 27 Nov 2026)

Status: SKELETON ONLY. Nothing here has been pushed to GitHub or run on
the data. The v1 folder on GitHub holds only a placeholder README; this
skeleton is the draft of what goes into it.

Sources (read, not copied): `../p0_diagnosis.md` (esp. §8, the exact
5-step fix), `../public_record_corrections.md` (29 corrections A0–A28),
`../final_plan.md`, `../dataset_check.md`, `../audit_nb1_lstm.md`,
`../audit_nb2_transformer.md`. No code was copied from the v0 notebooks
and none of their files were opened, run or imported while writing this.

## The question v1 answers

Does a corrected multimodal model beat a trivial baseline on CMU-MOSEI
emotion recognition, and does its missing-modality robustness survive a
correct evaluation? The v0 numbers cannot answer that: the test
evaluation was broken (NaN poisoning), the loss was broken (raw
intensities as BCE targets), and the ablation tested the wrong
checkpoint. v1 exists to produce one trustworthy test number.

## Success criterion (judged by the result)

- Corrected test macro-F1, best checkpoint, clearly above the
  always-Happy baseline (0.1262 on the v0 test set; recomputed on the
  v1 test set) — with a per-class report and bootstrap CIs, not a
  single headline number.
- The 7-configuration ablation reported with absolute F1s alongside
  any retention percentage, on the best checkpoint, on sanitised data.
- If the corrected test number is still at/below the baseline, that is
  reported as the result — it means the model has learned nothing
  useful, and v1 says so instead of hiding it.

## Design decisions (each traces to a v0 defect)

1. **One shared multi-label task.** Six emotions, order
   `[Happy, Sad, Anger, Surprise, Disgust, Fear]` (SDK order
   `[sentiment, happy, sad, anger, surprise, disgust, fear]`,
   sentiment dropped). Present iff intensity > 0 — the SDK's own rule,
   stated in the code and the README. No argmax, no single-label
   collapse anywhere. All-zero (neutral) segments are counted and kept
   as all-negative multi-label examples, never silently mapped to
   Happy. (`src/emotiwave/labels.py`)
2. **One shared split.** Speaker-grouped first, video-grouped fallback
   (see open question Q1 below), approximately stratified for
   multi-label, fixed seed, sorted ids so the split is reproducible.
   `pos_weight` computed on the training split only. The same split
   feeds the Transformer and the LSTM baseline. (`splits.py`)
3. **Sanitisation at the source.** `nanmean` in temporal pooling and
   `nan_to_num` in the dataset, so every consumer — train, val, test,
   ablation — sees clean data. NaN/inf counts are printed and saved
   per modality and per split. A test feeds a NaN-poisoned sample and
   asserts the output is finite. (`data.py`, `tests/test_sanitise.py`)
4. **Binarised BCE targets.** Training loss is `BCEWithLogitsLoss`
   on `(y > 0).float()`. The run asserts loss ≥ 0 every epoch and
   logs (never silently skips) any NaN batch. (`train.py`,
   `tests/test_loss.py`)
5. **Best checkpoint only, on test.** The best-validation checkpoint
   is saved and explicitly reloaded before any test evaluation,
   ablation or figure. Test is evaluated once per seed. No test number
   is quoted for a checkpoint that was never evaluated.
   (`train.py`, `evaluate.py`)
6. **Thresholds tuned on validation only.** Per-class thresholds
   chosen on the validation set (max per-class F1); the chosen
   thresholds are reported. 0.5 is the starting point, never the
   unexamined default. (`thresholds.py`)
7. **Measurement discipline.** Always-Happy and always-negative
   baselines on the same test set; per-class precision/recall/F1/
   support as text + JSON (never image-only); bootstrap CIs (2,000
   resamples, fixed seed) on test macro-F1 and per-class F1; 3 seeds
   (42, 7, 123) for the flagship number, mean ± std. (`evaluate.py`,
   `baselines.py`)
8. **Honest architecture naming.** v1.0 keeps the 4-token
   mean-pooled Transformer and calls it that — a mean-pooled
   modality-level fusion model, not a sequence model. The 151-token
   sequence variant (positional encodings + attention mask) exists
   behind a config flag and is ablated only after the corrected
   4-token number exists. No cross-attention is claimed: it is
   self-attention over 4 tokens. The random-Dirichlet "modality
   importance" figure is gone; any future attribution must be
   measured (real CLS attention or gradient attribution), and a
   global average is not presented as a finding. (`model.py`)
9. **Missing modality, honestly simulated.** v1.0 ablation zeroes
   features as v0 did, but the docs and code say what that is: a
   zeroed-feature simulation in which the dropped modality still
   enters as a constant bias token. True token-dropping with an
   attention mask is the v1.1 variant. (`model.py`, `evaluate.py`)
10. **The LSTM is a baseline, not a second project.** NB1's
    Bi-LSTM is rebuilt in the same codebase on the same data module
    and split, with `pack_padded_sequence` (no reading representations
    off zero padding) and the missing-modality ablation it was named
    for actually run. Both models share task, split, thresholds and
    reporting, so a comparison between them is finally a controlled
    one. (`model.py`)

## What v1.0 does NOT do (deferred, on purpose)

- Focal loss / contrastive / SMOTE — not until plain weighting is
  actually tested (v1 tests it: the Transformer uses train-split
  `pos_weight`; the "weighting fails" claim is treated as untested).
- Full temporal rebuild as the default — see decision 8.
- SAMSEMO / MELD / MIME as training data — SAMSEMO (English
  subset, zero-shot) is the cross-dataset evaluation; MELD is
  parked as a later optional check; MIME access is requested in
  parallel and never gates v1.
- Any interpretability claim beyond measured attention/attribution.

## Datasets

- Primary: CMU-MOSEI, 23,453 segments / 3,292-video aligned
  intersection (same intersection as v0, recomputed and counted).
  Provenance: Kaggle mirror id 6294994 in v0; practical route for v1
  is the public Hugging Face mirror
  `reeha-parkar/cmu-mosei-comp-seq` (same `.csd` files; original
  download links down; cite Zadeh et al. 2018). See
  `DATA_AND_COMPUTE.md`.
- Cross-dataset check: SAMSEMO (English subset, zero-shot — train
  on MOSEI, evaluate on SAMSEMO without retraining or threshold
  tuning on SAMSEMO), same 6 Ekman emotions, multi-label. The
  adapter is a separate `prepare_samsemo.py` (not the MOSEI .csd
  loader); Neutral maps to all-zero, Other-labelled samples are
  excluded from the six-class evaluation; splits are grouped by
  source video/speaker. Framed as a robustness evaluation, not a
  SAMSEMO leaderboard attempt. MELD (`declare-lab/MELD`, public,
  GPL-3.0) is parked as a later optional out-of-domain check.
- MIME (`hhhpkjh/MIME`, gated EULA, academic only): request in
  parallel, use only as an external missing-modality test set if
  approved. Does not gate v1.
- Skipped as replacements: MER2024/2025, IEMOCAP (see
  `../dataset_check.md`).

## Run order

1. `scripts/prepare_data.py` — fetch + verify `.csd` checksums,
   build the processed `.npz`, print the NaN audit and the label
   census (per-class positives, all-zero count, ties).
2. `scripts/train.py --seed 42` (then 7, 123) — train, save best
   checkpoint + config + metrics JSON.
3. `scripts/evaluate.py --checkpoint runs/.../best.pt` — best
   checkpoint on test, per-class report, baselines, bootstrap CIs.
4. `scripts/ablate.py` — 7 configurations on the best checkpoint.
5. `scripts/report.py` — emit the results report (numbers replace
   the v0 sections; nothing is quoted without its CI and baseline).
6. Panel review (Gemini + ChatGPT, ChatGPT main; Claude left alone),
   then push v1 to GitHub. Figshare correction stays held until the
   preprint text is actually read (API returned 403 while drafting).

## Open questions (blockers, not details)

- **Q1 — speaker IDs.** v0's `.csd` files are keyed by video id.
  If a video→speaker mapping is recoverable from the MOSEI metadata,
  the split is speaker-grouped. If it is not recoverable, the split
  is video-grouped and the README says exactly that — v1 never
  claims "speaker-independent" without the mapping. `prepare_data.py`
  must print which one it achieved.
- **Q2 — the 23,453 vs 3,292 gap.** v1 counts and reports why the
  aligned intersection is 3,292 videos (which files drop which ids).
- **Q3 — NaN prevalence.** The exact poisoned fraction per split
  comes from `prepare_data.py`, not from the diagnosis estimate.

## File layout

See `README.md` in this folder. Every module states which v0 defect
it fixes in its docstring.
