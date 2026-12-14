"""Seeding tests: the model must be built after the seed is set.

The defect this catches is the one found in v2a: the seed was set
inside the training loop, after the model had already been built,
so starting weights were never seed-controlled and re-running a
seed did not reproduce the same starting model. Here build_model
seeds first, then builds. These tests check that contract directly
on the v2b model.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import torch

from emotiwave_v2b.train import build_model

CONFIG = {"model": {"d_model": 256, "nhead": 8, "num_layers": 4,
                    "dropout": 0.3, "modality_dropout_p": 0.3,
                    "n_classes": 6}}


def _same_weights(a, b):
    sa, sb = a.state_dict(), b.state_dict()
    assert sa.keys() == sb.keys(), "state dict keys differ"
    return all(torch.equal(sa[k], sb[k]) for k in sa)


def test_same_seed_same_starting_weights():
    first = build_model(CONFIG, 42)
    second = build_model(CONFIG, 42)
    assert _same_weights(first, second), \
        "same seed gave different starting weights"


def test_different_seed_different_starting_weights():
    first = build_model(CONFIG, 42)
    second = build_model(CONFIG, 7)
    assert not _same_weights(first, second), \
        "different seeds gave identical starting weights"


if __name__ == "__main__":
    test_same_seed_same_starting_weights()
    test_different_seed_different_starting_weights()
    print("test_seeding: PASS")
