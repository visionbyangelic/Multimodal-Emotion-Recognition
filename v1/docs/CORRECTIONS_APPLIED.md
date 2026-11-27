# How the 29 v0 corrections (A0–A28) land in v1

Source: `../public_record_corrections.md`. v1 is written fresh, so
most corrections land as "not carried over" rather than as edits to
old text. Each item below says which.

- **A0 (dated corrections section):** applied — see the Corrections
  section at the top of v1 `README.md`.
- **A1 (drop "Interpretable Fusion" from the title):** applied — v1
  title has no interpretability claim.
- **A2 ("Paper" badge → "Preprint"):** applied in the v1 README
  (Figshare record is a preprint, doi 10.6084/m9.figshare.31567024).
- **A3 (ablation true only for NB2):** not carried over — v1 runs
  the ablation on BOTH models from the shared data module.
- **A4/A11 (NB2 filename has a space):** not applicable — v1 has
  no notebooks; the code lives in `src/emotiwave/`.
- **A5 (label order Fear/Disgust):** applied — `labels.py` uses SDK
  order and raises on a wrong-shaped label vector.
- **A6 (class distribution table mixes NB1 counts with NB2
  weights):** not carried over — v1 reports the multi-label census
  from `prepare_data.py` (per-class positives, all-zero count) and
  never mixes the two framings.
- **A7 (NB1 parameter counts overstated):** not carried over —
  `scripts/train.py` prints the parameter count from the model.
- **A8/A9 (class weights "failed" in NB1 — never tested):**
  applied — v1 tests train-split `pos_weight` and treats the old
  claim as untested.
- **A10 (attention "~33%", 6-epoch run):** not carried over — no
  such claim exists in v1; the LSTM gets a fair run with a longer
  patience.
- **A12 (151-token diagram vs 4-token code):** applied — the model
  is named `MeanPooledTransformer` and documented as 4 tokens; the
  151-token variant is a flagged experiment, not the default.
- **A13 (patience 15 not 5; sanitisation train/val only):**
  applied — config says patience 15 (scheduler patience 5) and
  sanitisation lives at the source (`data.py`).
- **A14 (epoch-53 row mislabelled):** not carried over — v1 logs
  every epoch to `history.json`; no hand-copied log table exists.
- **A15 (negative-loss explanation retracted):** applied —
  `train.py` asserts loss ≥ 0 and the README states the intensity
  cause.
- **A16 (ablation on wrong checkpoint + unsanitised test data):**
  applied — `evaluate.py` loads the best checkpoint from disk and
  the ablation runs on sanitised data, with absolute F1s.
- **A17 ("why audio-only fails" speculation):** not carried over —
  v1 reports the ablation numbers and revisits explanations only
  after the corrected re-run.
- **A18/A19/A24 (cross-notebook comparison invalid):** applied by
  construction — one shared task, split, thresholds and reporting
  for both models, so any comparison is controlled.
- **A20/A21 (Findings #2/#3 withdrawn):** not carried over — the
  retention percentages will be recomputed on the corrected run and
  quoted only with absolute F1s.
- **A22 (Finding #4 rewritten):** applied — see A8/A9; SMOTE on
  sequential features stays dropped.
- **A23 (Finding #5 retracted, random heatmap):** applied — the
  figure is gone; no attention claim without a measurement.
- **A25 (engineering-challenges table):** applied in substance —
  NaN handling is counted and reported (`prepare_data.py`), not
  asserted; the attention-collapse claim is not repeated.
- **A26 (no requirements.txt/lockfile):** applied —
  `requirements.txt` (pinned) + `pip freeze` recorded per run.
- **A27 (wrong cell ranges):** not applicable — no notebooks.
- **A28 (GPU attribution):** applied in substance — the run
  environment and GPU are recorded in each run's config/metrics,
  not asserted in prose.

## Figshare

The Figshare correction-note draft (`../public_record_corrections.md`
§B) is NOT applied here. It stays held until the preprint text is
actually read — the Figshare API returned 403 while drafting, so the
note must be checked sentence by sentence against the preprint
before issuing. Nothing in this skeleton touches Figshare.
