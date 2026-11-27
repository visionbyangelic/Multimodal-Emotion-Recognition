"""v1 sanitisation tests — the diagnosis §2 regression test.

One NaN frame anywhere in a sample used to poison the whole sample's
logits to NaN, and (NaN > 0.5) is False, so the sample was predicted
all-zero. These tests fail on the v0 behaviour (np.mean pooling, no
sanitisation in the test path) and pass on v1.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from emotiwave.data import count_nan_inf, nanmean_pool, sanitise


def test_one_nan_frame_does_not_poison_the_sample():
    rng = np.random.default_rng(0)
    feats = rng.normal(size=(120, 74)).astype(np.float32)
    feats[57, 10] = np.nan  # a single corrupted frame
    pooled = nanmean_pool(feats, n_steps=50)
    assert np.isfinite(pooled).all(), "a single NaN frame poisoned a pooled bin"
    clean, n_nan, n_inf = sanitise(pooled)
    assert np.isfinite(clean).all()
    assert n_nan == 0  # nanmean already absorbed it; sanitise is the safety net


def test_sanitise_replaces_nan_inf_and_counts_them():
    a = np.array([[1.0, np.nan], [np.inf, -np.inf]], dtype=np.float32)
    clean, n_nan, n_inf = sanitise(a)
    assert (n_nan, n_inf) == (1, 2)
    assert np.isfinite(clean).all()
    assert clean[0, 0] == 1.0


def test_nan_counts_are_reported():
    assert count_nan_inf(np.array([1.0, np.nan, np.inf])) == (1, 1, 3)


if __name__ == "__main__":
    test_one_nan_frame_does_not_poison_the_sample()
    test_sanitise_replaces_nan_inf_and_counts_them()
    test_nan_counts_are_reported()
    print("test_sanitise: PASS")
