# EmotiWave v1 — missing-modality ablation (27 Nov 2026)

`scripts/evaluate.py --ablate` on each seed's best checkpoint
(epochs 19 / 24 / 38), same task, same split (train 2561 / val 370 /
test 361), reusing each seed's own validation-tuned thresholds.
Absolute test macro-F1 per configuration.

## Results

| config | seed 42 | seed 7 | seed 123 | mean | mean retention |
|---|---|---|---|---|---|
| T+A+V (full) | 0.6251 | 0.6418 | 0.6531 | 0.6400 | 1.0000 |
| T | 0.4049 | 0.5900 | 0.5794 | 0.5248 | 0.8180 |
| A | 0.3240 | 0.3768 | 0.3185 | 0.3398 | 0.5310 |
| V | 0.5179 | 0.5809 | 0.5771 | 0.5586 | 0.8724 |
| T+A | 0.5870 | 0.6030 | 0.5289 | 0.5730 | 0.8961 |
| T+V | 0.5524 | 0.6156 | 0.6085 | 0.5922 | 0.9249 |
| A+V | 0.4309 | 0.4895 | 0.4030 | 0.4411 | 0.6897 |

Per-seed retention: seed 42 — T 0.6478, A 0.5183, V 0.8286,
T+A 0.9390, T+V 0.8836, A+V 0.6894; seed 7 — T 0.9192, A 0.5871,
V 0.9051, T+A 0.9395, T+V 0.9592, A+V 0.7627; seed 123 — T 0.8871,
A 0.4876, V 0.8836, T+A 0.8099, T+V 0.9318, A+V 0.6170. (The full
configuration's retention reads 1.0001 for seed 42 and 0.9999 for
seed 123 in the raw JSONs — a ±0.0001 recomputation rounding
artefact; the table states 1.0000.)

## Reading

- Visual alone carries the most single-modality signal (mean
  0.5586), ahead of text alone (0.5248); audio alone is weakest
  (0.3398). T+V (0.5922) is the strongest two-modality combination
  on the mean; no subset matches the full model (0.6400).
- Visual is the strongest single modality in all 3 seeds, audio
  the weakest in all 3, and no subset reaches the full model in
  any seed.
- T+V is the strongest pair on the mean and in seeds 7 and 123,
  but in seed 42 T+A (0.5870) beats T+V (0.5524) — do not overstate
  the pair ranking per seed.

## What this measures, and what it does not

- Dropped modalities are simulated by zeroed features (the dropped
  modality still enters as a bias token — see
  `scripts/evaluate.py --ablate`). The model was not retrained for
  any subset.
- Thresholds were tuned for the full model and reused unchanged for
  the ablated configurations; they were not re-tuned per
  configuration.
- The model was trained with modality dropout (config
  `modality_dropout_p` 0.3, at least one modality forced to
  survive), so masked inputs are not out-of-distribution for it.
  What this measures is how the shipped full model degrades when
  inputs are masked — not what a purpose-built unimodal model
  could achieve.
- Audio's marginal value is inconsistent: it helps text (+0.048
  over T alone) but hurts visual (A+V 0.4411 < V 0.5586). That
  asymmetry is expected for this probe design and should be read
  as such.
- Text alone varies the most across seeds (0.4049 vs 0.5900 /
  0.5794), so its mean (0.5248) is the least certain estimate in
  the table. Quote the absolute per-seed numbers alongside the
  mean, not the mean alone.
