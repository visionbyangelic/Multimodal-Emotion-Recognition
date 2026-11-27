"""Trivial baselines — every v1 number is reported next to these.

v0 defect: no baselines were reported anywhere, so 0.0808 looked
like a result when it was below the always-Happy floor (0.1262).
v1 never quotes a model number without its baselines on the same
test set.
"""

import numpy as np


def per_class_f1(y_true, y_pred):
    """Per-class F1 (zero_division=0), returned as an array of 6."""
    out = []
    for j in range(y_true.shape[1]):
        tp = int(((y_pred[:, j] == 1) & (y_true[:, j] == 1)).sum())
        fp = int(((y_pred[:, j] == 1) & (y_true[:, j] == 0)).sum())
        fn = int(((y_pred[:, j] == 0) & (y_true[:, j] == 1)).sum())
        if tp == 0:
            out.append(0.0)
        else:
            p, r = tp / (tp + fp), tp / (tp + fn)
            out.append(2 * p * r / (p + r))
    return np.array(out)


def macro_f1(y_true, y_pred):
    return float(per_class_f1(y_true, y_pred).mean())


def always_happy(y_true):
    """Predict Happy for every sample, nothing else. The floor any
    model must beat to have learned anything useful."""
    pred = np.zeros_like(y_true)
    pred[:, 0] = 1
    return pred


def always_negative(y_true):
    return np.zeros_like(y_true)


def baseline_report(y_true):
    return {
        "always_happy_macro_f1": macro_f1(y_true, always_happy(y_true)),
        "always_negative_macro_f1": macro_f1(y_true, always_negative(y_true)),
    }
