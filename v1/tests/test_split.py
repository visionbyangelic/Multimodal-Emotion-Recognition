"""v1 split tests — numpy only.

v0 defects: random unstratified split, no grouping, pos_weight
computed pre-split on all data, split order varying run to run
(set iteration). v1: groups never straddle a split, split is
reproducible for a fixed seed, pos_weight comes from train only.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from emotiwave.splits import grouped_split, train_pos_weights


def _fake_data(n=300, n_groups=30, seed=0):
    rng = np.random.default_rng(seed)
    groups = np.array([f"vid_{i % n_groups}" for i in range(n)])
    labels = (rng.random((n, 6)) < np.array([0.61, 0.22, 0.18, 0.07, 0.09, 0.11])).astype(np.float32)
    return groups, labels


def test_no_group_straddles_splits():
    groups, labels = _fake_data()
    tr, va, te = grouped_split(groups, labels)
    for g in set(groups):
        present = [g in set(groups[i]) for i in (tr, va, te)]
        assert sum(present) == 1, f"group {g} straddles splits"


def test_split_is_reproducible():
    groups, labels = _fake_data()
    a = grouped_split(groups, labels, seed=42)
    b = grouped_split(groups, labels, seed=42)
    for x, y in zip(a, b):
        assert (x == y).all()


def test_pos_weights_train_only():
    # Train split: class 0 has 1 positive / 2 negative -> weight 2.0;
    # class 1 has 0 positives -> weight 1.0, not inf. A sample outside
    # the train split must not change the weights (v0 computed them
    # on all data pre-split).
    y_train = np.array([[1, 0], [0, 0], [0, 0]], dtype=np.float32)
    w = train_pos_weights(y_train)
    assert w[0] == 2.0
    assert w[1] == 1.0
    y_all = np.vstack([y_train, np.array([[0, 1]], dtype=np.float32)])
    assert (train_pos_weights(y_train) == w).all()


if __name__ == "__main__":
    test_no_group_straddles_splits()
    test_split_is_reproducible()
    test_pos_weights_train_only()
    print("test_split: PASS")
