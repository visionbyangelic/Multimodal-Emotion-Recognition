# EmotiWave v1 - results (corrected re-run)

Seeds: 3. Flagship test macro-F1: 0.6342 +- 0.0063 (mean +- std over seeds).

| seed | checkpoint epoch | test macro-F1 | 95% CI | always-Happy baseline |
|------|------------------|--------------|--------|-----------------------|
| 42 | 22 | 0.6401 | [0.6111, 0.6671] | 0.15346287992027904 |
| 7 | 28 | 0.6275 | [0.5971, 0.6545] | 0.15346287992027904 |
| 123 | 24 | 0.6349 | [0.6047, 0.6627] | 0.15346287992027904 |

## Per-class test F1 (mean over seeds)

| emotion | mean F1 | std | support |
|---------|---------|-----|---------|
| Happy | 0.9220 | 0.0013 | 308 |
| Sad | 0.6982 | 0.0116 | 192 |
| Anger | 0.6227 | 0.0124 | 150 |
| Surprise | 0.5215 | 0.0085 | 114 |
| Disgust | 0.4907 | 0.0158 | 98 |
| Fear | 0.5496 | 0.0291 | 144 |

## Validation-tuned thresholds (per seed)

Tuned on the validation set only; the test set was never used for tuning. The flagship number is a mean over three separately tuned models, not one fixed threshold set.

- seed 42: Happy 0.1, Sad 0.35, Anger 0.4, Surprise 0.3, Disgust 0.3, Fear 0.4
- seed 7: Happy 0.05, Sad 0.2, Anger 0.2, Surprise 0.3, Disgust 0.3, Fear 0.45
- seed 123: Happy 0.1, Sad 0.25, Anger 0.35, Surprise 0.35, Disgust 0.35, Fear 0.4

Split is video-grouped (train 2561 / val 370 / test 361), not speaker-grouped: no speaker-independence claim. The per-seed JSON reports hold the full per-class tables, precision/recall, hamming loss and bootstrap CIs.
