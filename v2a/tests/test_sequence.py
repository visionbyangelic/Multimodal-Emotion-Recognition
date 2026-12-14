"""v2a sequence-model tests - the temporal-structure guard.

The one thing these tests exist to catch: a positional-encoding bug
that silently turns SequenceTransformer back into a mean-pooler.
Shuffling time bins must change the sequence model's output (it uses
order) but leave the mean-pooled model's output unchanged (it does
not). If the shuffle test fails, no sequence run is trusted - see
v2a_design.md Lever 1. The drop-mask tests exist to catch the other
silent failure: a dropped modality's tokens being zeroed (v1's
simulation) instead of masked out of attention entirely.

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
    from emotiwave.model import (
        MeanPooledTransformer, SequenceTransformer, count_parameters,
    )
    _TORCH = True
else:
    _TORCH = False


def _require_torch():
    if not _TORCH:
        raise RuntimeError(
            "torch is required for the sequence tests - run on Kaggle")


def _inputs(seed=0, batch=2):
    torch.manual_seed(seed)
    text = torch.randn(batch, 50, 300)
    audio = torch.randn(batch, 50, 74)
    visual = torch.randn(batch, 50, 35)
    return text, audio, visual


def test_output_shapes():
    _require_torch()
    model = SequenceTransformer()
    model.eval()
    text, audio, visual = _inputs()
    with torch.no_grad():
        out = model(text, audio, visual)
    assert out.shape == (2, 6), f"expected (2, 6), got {tuple(out.shape)}"
    assert torch.isfinite(out).all(), "non-finite logits"
    # Same input twice in eval mode (dropout off) -> same output.
    with torch.no_grad():
        out2 = model(text, audio, visual)
    assert torch.allclose(out, out2)
    # Capacity check: the sequence model is the mean-pooled model
    # plus exactly the 3 modality-type embeddings (3 x 256). Any
    # other difference means a projector or head changed size.
    assert count_parameters(SequenceTransformer()) == \
        count_parameters(MeanPooledTransformer()) + 768


def test_temporal_sensitivity():
    """Shuffling time bins within each modality must change the
    sequence model's output (it uses order) but leave the
    mean-pooled model's output unchanged (it averages over time).

    If the sequence output does not move, the positional encodings
    are broken and the 'temporal' model is a mean-pooler in disguise
    - no sequence run is trusted until this passes."""
    _require_torch()
    text, audio, visual = _inputs()
    perm = torch.arange(49, -1, -1)  # reversed order: a real shuffle, not the identity
    seq = SequenceTransformer()
    seq.eval()
    mean = MeanPooledTransformer()
    mean.eval()
    with torch.no_grad():
        out_seq = seq(text, audio, visual)
        out_seq_shuf = seq(text[:, perm], audio[:, perm], visual[:, perm])
        out_mean = mean(text, audio, visual)
        out_mean_shuf = mean(text[:, perm], audio[:, perm], visual[:, perm])
    # The sequence model uses order: the shuffle must move its output
    # well beyond float noise.
    assert not torch.allclose(out_seq, out_seq_shuf), \
        "shuffling time bins did not change the sequence model's output - positional encodings are broken"
    assert (out_seq - out_seq_shuf).abs().max() > 1e-4
    # The mean-pooled model averages over time, so order cannot
    # matter. (atol absorbs float reduction-order noise only.)
    assert torch.allclose(out_mean, out_mean_shuf, atol=1e-5), \
        "shuffling time bins changed the mean-pooled model's output - it should be order-invariant"


def test_drop_mask_drops_tokens():
    """A dropped modality's tokens are MASKED, not zeroed: the output
    must not depend on the dropped modality's raw values at all.
    (v1 zeroed dropped features, so the dropped modality still
    entered as a bias token; this model must not.)"""
    _require_torch()
    model = SequenceTransformer()
    model.eval()
    text, audio, visual = _inputs()
    mask = torch.tensor([[True, False, False], [True, False, False]])
    with torch.no_grad():
        out = model(text, audio, visual, drop_mask=mask)
        # Garbage in the dropped modalities must not move the output:
        # masked tokens never reach the [CLS] representation.
        out_garbage = model(text, audio * 100.0 + 50.0,
                            visual * 100.0 + 50.0, drop_mask=mask)
        # Dropping must change the output versus the full model.
        out_full = model(text, audio, visual)
    assert torch.allclose(out, out_garbage, atol=1e-5), \
        "dropped modality's values leaked into the output - tokens are not really masked"
    assert not torch.allclose(out, out_full), \
        "dropping two modalities did not change the output"


def test_drop_mask_all_present_matches_no_mask():
    _require_torch()
    model = SequenceTransformer()
    model.eval()
    text, audio, visual = _inputs()
    mask = torch.ones(2, 3, dtype=torch.bool)
    with torch.no_grad():
        out = model(text, audio, visual)
        out_masked = model(text, audio, visual, drop_mask=mask)
    assert out_masked.shape == (2, 6)
    assert torch.allclose(out, out_masked, atol=1e-6), \
        "an all-present drop_mask must not change the output"


if __name__ == "__main__":
    if not _TORCH:
        # This machine has no torch (like the dev VM): the tests cannot
        # execute here. Say so plainly and exit 0 - never pretend to pass.
        print("test_sequence: SKIP - torch is not installed on this "
              "machine; run on Kaggle")
    else:
        test_output_shapes()
        test_temporal_sensitivity()
        test_drop_mask_drops_tokens()
        test_drop_mask_all_present_matches_no_mask()
        print("test_sequence: PASS")
