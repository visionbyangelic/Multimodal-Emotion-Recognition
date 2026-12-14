"""Metrics, thresholds and the acceptance comparison.

Rules I keep from v1 because they are what make a number honest:
thresholds are tuned on validation only, never on test; the test
set is read once, with the best checkpoint loaded from disk; every
headline number sits next to the always-Happy floor on the same
set; bootstrap intervals come from resampling test rows.
"""

import numpy as np

from .labels import EMOTIONS


def per_class_f1(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    out = []
    for j in range(y_true.shape[1]):
        tp = int(((y_pred[:, j] == 1) & (y_true[:, j] == 1)).sum())
        fp = int(((y_pred[:, j] == 1) & (y_true[:, j] == 0)).sum())
        fn = int(((y_pred[:, j] == 0) & (y_true[:, j] == 1)).sum())
        if tp == 0:
            out.append(0.0)
        else:
            p = tp / (tp + fp)
            r = tp / (tp + fn)
            out.append(2 * p * r / (p + r))
    return np.array(out)


def macro_f1(y_true, y_pred):
    return float(per_class_f1(y_true, y_pred).mean())


def _f1_at(y_true_col, scores_col, threshold):
    pred = (scores_col >= threshold).astype(int)
    tp = int(((pred == 1) & (y_true_col == 1)).sum())
    fp = int(((pred == 1) & (y_true_col == 0)).sum())
    fn = int(((pred == 0) & (y_true_col == 1)).sum())
    if tp == 0:
        return 0.0
    p = tp / (tp + fp)
    r = tp / (tp + fn)
    return 2 * p * r / (p + r)


def tune_thresholds(y_val, scores_val, grid=None):
    """One threshold per class, chosen on validation only."""
    if grid is None:
        grid = np.round(np.arange(0.05, 0.96, 0.05), 2)
    thresholds, f1s = [], []
    for j in range(y_val.shape[1]):
        best_t, best_f1 = 0.5, -1.0
        for t in grid:
            f1 = _f1_at(y_val[:, j], scores_val[:, j], float(t))
            if f1 > best_f1:
                best_t, best_f1 = float(t), f1
        thresholds.append(best_t)
        f1s.append(best_f1)
    return np.array(thresholds), np.array(f1s)


def apply_thresholds(scores, thresholds):
    return (scores >= np.asarray(thresholds)[None, :]).astype(int)


def bootstrap_macro_f1(y_true, y_pred, resamples=2000,
                       seed=20261127):
    """Percentile interval for macro-F1 from resampling test rows.

    Same resample count and seed as v1, so intervals are computed
    the same way across versions.
    """
    rng = np.random.default_rng(seed)
    n = y_true.shape[0]
    values = []
    for _ in range(resamples):
        idx = rng.integers(0, n, n)
        values.append(macro_f1(y_true[idx], y_pred[idx]))
    lo, hi = np.percentile(values, [2.5, 97.5])
    return float(lo), float(hi)


def always_happy(y_true):
    """Predict Happy for everything, nothing else. The floor."""
    pred = np.zeros_like(np.asarray(y_true))
    pred[:, 0] = 1
    return pred


def evaluate_scores(y_true, scores, thresholds,
                    resamples=2000, seed=20261127):
    """Full test report from scores and validation thresholds."""
    y_true = np.asarray(y_true)
    pred = apply_thresholds(scores, thresholds)
    per_class = per_class_f1(y_true, pred)
    lo, hi = bootstrap_macro_f1(y_true, pred, resamples, seed)
    return {
        "n": int(y_true.shape[0]),
        "macro_f1": float(per_class.mean()),
        "bootstrap_ci_95": [lo, hi],
        "per_class_f1": {e: float(per_class[i])
                         for i, e in enumerate(EMOTIONS)},
        "supports": {e: int(y_true[:, i].sum())
                     for i, e in enumerate(EMOTIONS)},
        "thresholds": {e: float(thresholds[i])
                       for i, e in enumerate(EMOTIONS)},
        "hamming_loss": float((pred != y_true).mean()),
        "always_happy_macro_f1": macro_f1(y_true, always_happy(y_true)),
        "always_negative_macro_f1": macro_f1(
            y_true, np.zeros_like(y_true)),
    }


def acceptance(control_results, combined_results):
    """The pre-registered comparison: combined vs control, paired
    by seed on the same 1,709 MOSEI test segments.

    Better means all three: mean paired gain at least 0.02, no seed
    worse than -0.005, and no emotion's mean F1 down by more than
    0.03. The bar does not move after the numbers exist. A gain
    between 0 and 0.02 is no meaningful improvement, not a win.
    """
    seeds = sorted(control_results)
    if seeds != sorted(combined_results):
        raise ValueError("control and combined seeds do not match")
    gains = {s: combined_results[s]["macro_f1"]
             - control_results[s]["macro_f1"] for s in seeds}
    mean_gain = float(np.mean(list(gains.values())))
    worst_seed = float(min(gains.values()))
    per_emotion = {}
    for e in EMOTIONS:
        control_mean = np.mean(
            [control_results[s]["per_class_f1"][e] for s in seeds])
        combined_mean = np.mean(
            [combined_results[s]["per_class_f1"][e] for s in seeds])
        per_emotion[e] = float(combined_mean - control_mean)
    worst_emotion = float(min(per_emotion.values()))
    checks = {
        "mean_paired_gain_at_least_0.02": mean_gain >= 0.02,
        "no_seed_worse_than_-0.005": worst_seed > -0.005,
        "no_emotion_down_more_than_0.03": worst_emotion > -0.03,
    }
    return {
        "seeds": seeds,
        "paired_gains": {str(s): float(gains[s]) for s in seeds},
        "mean_paired_gain": mean_gain,
        "worst_seed_gain": worst_seed,
        "per_emotion_mean_change": per_emotion,
        "worst_emotion_change": worst_emotion,
        "checks": checks,
        "accepted": bool(all(checks.values())),
        "control_mean_macro_f1": float(np.mean(
            [control_results[s]["macro_f1"] for s in seeds])),
        "combined_mean_macro_f1": float(np.mean(
            [combined_results[s]["macro_f1"] for s in seeds])),
    }
