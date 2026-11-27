"""Evaluation for v1 — best checkpoint only, with uncertainty.

v0 defects fixed here: the ablation evaluated the final epoch-53
model, never the best checkpoint; the only test metric was one
macro-F1 with no per-class report, no baseline and no CI; the
confusion matrices existed only as a PNG. v1:

- evaluates ONLY a checkpoint that was explicitly loaded from disk
  (the caller passes the path; there is no "whatever weights happen
  to be in memory" path);
- prints the full per-class report as text AND saves it as JSON;
- reports always-Happy / always-negative baselines on the same set;
- bootstraps CIs (2,000 resamples, fixed seed) on test macro-F1 and
  per-class F1;
- quotes ablation retention ONLY alongside absolute F1s.
"""

import json

import numpy as np

from .baselines import baseline_report, macro_f1, per_class_f1
from .labels import EMOTIONS
from .thresholds import apply_thresholds


def per_class_report(y_true, y_pred):
    """Text-ready per-class report: precision/recall/F1/support."""
    rows = []
    for j, name in enumerate(EMOTIONS):
        tp = int(((y_pred[:, j] == 1) & (y_true[:, j] == 1)).sum())
        fp = int(((y_pred[:, j] == 1) & (y_true[:, j] == 0)).sum())
        fn = int(((y_pred[:, j] == 0) & (y_true[:, j] == 1)).sum())
        support = int(y_true[:, j].sum())
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        )
        rows.append(
            {
                "emotion": name, "precision": round(precision, 4),
                "recall": round(recall, 4), "f1": round(f1, 4),
                "support": support,
                "tp": tp, "fp": fp, "fn": fn,
            }
        )
    return rows


def hamming_loss(y_true, y_pred):
    return float((y_true != y_pred).mean())


def bootstrap_ci(y_true, y_pred, n_resamples=2000, seed=20261127):
    """Bootstrap 95% CIs for macro-F1 and per-class F1.

    Resamples TEST rows with replacement. Returns
    {macro_f1: [lo, hi], per_class: {emotion: [lo, hi]}}.
    """
    rng = np.random.default_rng(seed)
    n = y_true.shape[0]
    macros, per_class = [], [[] for _ in range(y_true.shape[1])]
    for _ in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        f1s = per_class_f1(y_true[idx], y_pred[idx])
        macros.append(f1s.mean())
        for j in range(len(f1s)):
            per_class[j].append(f1s[j])
    lo_hi = lambda a: [round(float(np.percentile(a, 2.5)), 4),
                       round(float(np.percentile(a, 97.5)), 4)]
    return {
        "macro_f1": lo_hi(macros),
        "per_class": {EMOTIONS[j]: lo_hi(per_class[j]) for j in range(len(EMOTIONS))},
    }


def full_report(y_true, scores, thresholds, split_name="test"):
    """The one evaluation entry point. y_true is binarised, scores
    are sigmoids, thresholds come from validation only."""
    y_pred = apply_thresholds(scores, thresholds)
    report = {
        "split": split_name,
        "n": int(y_true.shape[0]),
        "thresholds": {EMOTIONS[j]: float(thresholds[j]) for j in range(6)},
        "macro_f1": round(macro_f1(y_true, y_pred), 4),
        "per_class": per_class_report(y_true, y_pred),
        "hamming_loss": round(hamming_loss(y_true, y_pred), 4),
        "baselines": baseline_report(y_true),
        "bootstrap_ci_95": bootstrap_ci(y_true, y_pred),
    }
    return report


def save_report(report, path):
    with open(path, "w") as f:
        json.dump(report, f, indent=2)
