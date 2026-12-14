"""Seeding tests - the model must be built after the seed is set.

The defect this catches: the seed was set inside run_training,
after the model had already been built in scripts/train.py, so the
model's starting weights were never seed-controlled and re-running
the same seed did not reproduce the same starting model. The fix is
to seed before building the model (scripts/train.py), with
run_training seeding again before the training loop.

These tests check the contract directly: building the same model
twice after seeding with the same seed gives identical starting
weights, and different seeds give different starting weights. They
check both model classes, because the defect was in the shared
training path, not in one model.

These tests need torch, so they cannot execute on a machine without
it (like the dev VM). Running this file there prints a clear SKIP and
exits 0; it never pretends to pass. On Kaggle (torch available) the
tests run for real.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from emotiwave.model import MeanPooledTransformer, SequenceTransformer
    from emotiwave.train import seed_everything
    _TORCH = True
else:
    _TORCH = False


def _require_torch():
    if not _TORCH:
        raise RuntimeError(
            "torch is required for the seeding tests - run on Kaggle")


def _same_weights(a, b):
    sa, sb = a.state_dict(), b.state_dict()
    assert sa.keys() == sb.keys(), "state dict keys differ between builds"
    return all(torch.equal(sa[k], sb[k]) for k in sa)


def test_same_seed_same_starting_weights():
    """Building after seeding with the same seed must give identical
    starting weights. This is the property the old code lacked: the
    seed was set after the build, so two runs with the same seed
    started from different weights."""
    _require_torch()
    for cls in (MeanPooledTransformer, SequenceTransformer):
        seed_everything(42)
        first = cls()
        seed_everything(42)
        second = cls()
        assert _same_weights(first, second), \
            f"{cls.__name__}: same seed gave different starting weights"


def test_different_seed_different_starting_weights():
    """Different seeds must give different starting weights. If they
    did not, the seed would not be controlling the build at all."""
    _require_torch()
    for cls in (MeanPooledTransformer, SequenceTransformer):
        seed_everything(42)
        first = cls()
        seed_everything(7)
        second = cls()
        assert not _same_weights(first, second), \
            f"{cls.__name__}: different seeds gave identical starting weights"


if __name__ == "__main__":
    if not _TORCH:
        # This machine has no torch (like the dev VM): the tests cannot
        # execute here. Say so plainly and exit 0 - never pretend to pass.
        print("test_seeding: SKIP - torch is not installed on this "
              "machine; run on Kaggle")
    else:
        test_same_seed_same_starting_weights()
        test_different_seed_different_starting_weights()
        print("test_seeding: PASS")
