"""Diagnosis probes: modality selection must mean what it says.

Three checks, run before any probe training:
1. In eval mode, changing an excluded modality's input cannot
   change the logits. If it could, a text_only probe would not be
   text only.
2. In train mode with modality dropout on, a single-modality model
   still gets its one signal: the dropout rescue picks among
   included modalities only.
3. A bad modality name is rejected at construction, not silently
   treated as an empty model.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import torch

from emotiwave_v2b.model import NativeMeanPooledTransformer


def _batch(seed=0):
    g = torch.Generator().manual_seed(seed)
    return {
        "text": torch.randn(4, 50, 768, generator=g),
        "audio": torch.rand(4, 32, 1, 128, 32, generator=g) * 100,
        "vision": torch.randn(4, 16, 3, 48, 48, generator=g),
        "text_len": torch.tensor([10, 50, 3, 25]),
        "spec_len": torch.tensor([5, 32, 2, 9]),
        "imgs_len": torch.tensor([16, 0, 4, 16]),
    }


def main():
    torch.manual_seed(42)
    model = NativeMeanPooledTransformer(modalities=["text"])
    model.eval()
    batch = _batch()
    with torch.no_grad():
        before = model.forward_batch(batch)
        changed = dict(batch)
        changed["audio"] = batch["audio"] * 1000 + 7
        changed["vision"] = batch["vision"] * -5 + 3
        after = model.forward_batch(changed)
    assert torch.allclose(before, after, atol=1e-6), (
        "excluded modality changed the logits")
    print("excluded modalities cannot change logits: PASS")

    # Train mode, dropout p=0.3, text only: repeated forwards must
    # keep using the text signal, so changing the text must change
    # the logits every time. If the rescue could zero the text
    # token, some draws would ignore the change.
    model.train()
    other = dict(batch)
    other["text"] = batch["text"] + 1.0
    for trial in range(20):
        torch.manual_seed(trial)
        a = model.forward_batch(batch)
        torch.manual_seed(trial)
        b = model.forward_batch(other)
        assert not torch.allclose(a, b, atol=1e-6), (
            "trial %d: text signal was dropped" % trial)
    print("single-modality dropout rescue keeps the signal: PASS")

    try:
        NativeMeanPooledTransformer(modalities=["text", "smell"])
    except ValueError:
        print("bad modality name rejected: PASS")
    else:
        raise AssertionError("bad modality name was accepted")
    print("test_modalities: PASS")


if __name__ == "__main__":
    main()
