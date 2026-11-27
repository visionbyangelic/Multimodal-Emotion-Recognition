"""v1 loss test — BCE on binarised targets is provably >= 0.

v0 defect (diagnosis §3): BCEWithLogitsLoss on raw intensities in
[0, 3] went negative (y=1.3333, logit 10 -> -3.33). With binarised
targets the loss is >= 0 for every logit and every pos_weight.
This test reproduces the exact BCEWithLogitsLoss formula in numpy
(no torch needed) over logits [-20, 20] and the v0 pos_weights.
"""

import numpy as np


def bce_with_logits(logit, y, pos_weight=1.0):
    # Exact BCEWithLogitsLoss per-element formula:
    #   w*y*softplus(-x) + (1-y)*softplus(x), softplus(z) = log(1+exp(z)).
    return (pos_weight * y * np.logaddexp(0, -logit)
            + (1 - y) * np.logaddexp(0, logit))


def test_binarised_loss_never_negative():
    logits = np.linspace(-20, 20, 401)
    for w in [0.64, 3.54, 4.57, 12.72, 10.63, 7.95]:
        for y in [0.0, 1.0]:
            assert (bce_with_logits(logits, y, w) >= -1e-9).all()


def test_raw_intensity_loss_goes_negative():
    # The v0 bug, pinned as a regression test: y > 1 CAN go negative.
    assert bce_with_logits(np.array([10.0]), 1.3333, 12.72)[0] < 0


if __name__ == "__main__":
    test_binarised_loss_never_negative()
    test_raw_intensity_loss_goes_negative()
    print("test_loss: PASS")
