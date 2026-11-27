"""v1 baseline test — the floor every model number is judged against.

Sanity check against the diagnosis §7 numbers: on the v0 test set
(supports Happy 201, Sad 64, Anger 51, Surprise 30, Disgust 25,
Fear 39; n=330) the always-Happy macro-F1 is 0.1262 and the v0
model's 0.0808 was BELOW it. If this test fails, the baseline code
is wrong and no v1 number can be trusted.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from emotiwave.baselines import always_happy, macro_f1


def test_always_happy_reconstructs_01262():
    supports = [201, 64, 51, 30, 25, 39]
    rng = np.random.default_rng(0)
    y = np.zeros((330, 6), dtype=int)
    start = 0
    for j, s in enumerate(supports):
        # Build a label matrix with the v0 test supports (overlap
        # ignored here — always-Happy F1 depends only on Happy).
        y[start:start + s, j] = 1
        start += 0  # supports overlap in reality; Happy column is what matters
    y[:, 0] = 0
    y[:201, 0] = 1
    f1 = macro_f1(y, always_happy(y))
    assert abs(f1 - 0.1262) < 0.001, f"always-Happy macro-F1 {f1}, expected 0.1262"


if __name__ == "__main__":
    test_always_happy_reconstructs_01262()
    print("test_baselines: PASS")
