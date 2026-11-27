# EmotiWave v1 — results (corrected re-run)

Seeds: 3. Flagship test macro-F1: 0.6400 +- 0.0141 (mean +- std over seeds).

| seed | checkpoint epoch | test macro-F1 | 95% CI | always-Happy baseline |
|------|------------------|--------------|--------|-----------------------|
| 42 | 19 | 0.6251 | [0.5942, 0.6543] | 0.15346287992027904 |
| 7 | 24 | 0.6418 | [0.6112, 0.6692] | 0.15346287992027904 |
| 123 | 38 | 0.6531 | [0.6235, 0.6801] | 0.15346287992027904 |

## Per-class test F1 (mean over seeds)

| emotion | mean F1 | std | support |
|---------|---------|-----|---------|
| Happy | 0.9262 | 0.0015 | 308 |
| Sad | 0.7157 | 0.0108 | 192 |
| Anger | 0.6362 | 0.0184 | 150 |
| Surprise | 0.5096 | 0.0128 | 114 |
| Disgust | 0.4956 | 0.0247 | 98 |
| Fear | 0.5567 | 0.0242 | 144 |

## Validation-tuned thresholds (per seed)

Tuned on the validation set only; the test set was never used for tuning. The flagship number is a mean over three separately tuned models, not one fixed threshold set.

- seed 42: Happy 0.15, Sad 0.25, Anger 0.35, Surprise 0.35, Disgust 0.45, Fear 0.5
- seed 7: Happy 0.15, Sad 0.2, Anger 0.25, Surprise 0.45, Disgust 0.35, Fear 0.35
- seed 123: Happy 0.1, Sad 0.2, Anger 0.3, Surprise 0.25, Disgust 0.4, Fear 0.35

Split is video-grouped (train 2561 / val 370 / test 361), not speaker-grouped: no speaker-independence claim. The per-seed JSON reports hold the full per-class tables, precision/recall, hamming loss and bootstrap CIs.
