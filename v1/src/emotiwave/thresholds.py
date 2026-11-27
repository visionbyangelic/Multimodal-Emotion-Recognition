"""Per-class threshold tuning — on validation only.

v0 defect (diagnosis §4): a fixed 0.5 threshold under pos_weight
up to 12.72 fires Surprise at a true probability of 7%, so the
reported F1s were threshold artefacts as much as model quality.
v1 tunes one threshold per emotion on the VALIDATION set (max
per-class F1, grid 0.05–0.95) and reports the chosen thresholds.
Test data is never used to pick a threshold.
"""

import numpy as np


def f1_at_threshold(y_true, scores, threshold):
    pred = (scores >= threshold).astype(int)
    tp = int(((pred == 1) & (y_true == 1)).sum())
    fp = int(((pred == 1) & (y_true == 0)).sum())
    fn = int(((pred == 0) & (y_true == 1)).sum())
    if tp + fp == 0 or tp + fn == 0:
        return 0.0
    precision = tp / (tp + fp)
    recall = tp / (tp + fn)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def tune_thresholds(y_val, scores_val, grid=None):
    """Return (thresholds, val_f1s): one threshold per emotion."""
    if grid is None:
        grid = np.round(np.arange(0.05, 0.96, 0.05), 2)
    thresholds, f1s = [], []
    for j in range(y_val.shape[1]):
        best_t, best_f1 = 0.5, -1.0
        for t in grid:
            f1 = f1_at_threshold(y_val[:, j], scores_val[:, j], float(t))
            if f1 > best_f1:
                best_t, best_f1 = float(t), f1
        thresholds.append(best_t)
        f1s.append(best_f1)
    return np.array(thresholds), np.array(f1s)


def apply_thresholds(scores, thresholds):
    return (scores >= np.asarray(thresholds)[None, :]).astype(int)
