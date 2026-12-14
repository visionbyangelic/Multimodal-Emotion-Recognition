"""Masking tests: padding must not change the prediction.

Text rows past text_len are pad-token hidden states, audio slots
past spec_len are zero padding, vision crops past imgs_len are
padding. If any of them leak into the pooled token, short clips
get classified partly by their padding. These tests fill the
padding with large values and require the logits to be unchanged
in eval mode. They also check the no-face case (imgs_len 0) and
the empty-text guard produce finite logits, not NaNs.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import torch

from emotiwave_v2b.train import build_model

CONFIG = {"model": {"d_model": 256, "nhead": 8, "num_layers": 4,
                    "dropout": 0.3, "modality_dropout_p": 0.3,
                    "n_classes": 6}}


def _batch(seed=0):
    g = torch.Generator().manual_seed(seed)
    return {
        "text": torch.randn(4, 50, 768, generator=g),
        "audio": torch.rand(4, 32, 1, 128, 32, generator=g) * 100,
        "vision": torch.randn(4, 16, 3, 48, 48, generator=g),
        "text_len": torch.tensor([10, 50, 1, 25]),
        "spec_len": torch.tensor([5, 32, 2, 9]),
        "imgs_len": torch.tensor([3, 16, 0, 8]),
    }


def _logits(model, batch):
    model.eval()
    with torch.no_grad():
        return model.forward_batch(batch)


def test_padding_does_not_change_logits():
    model = build_model(CONFIG, 42)
    batch = _batch()
    base = _logits(model, batch)
    dirty = {k: (v.clone() if torch.is_tensor(v) else v)
             for k, v in batch.items()}
    for i in range(4):
        dirty["text"][i, batch["text_len"][i]:] = 999.0
        dirty["audio"][i, batch["spec_len"][i]:] = 99999.0
        dirty["vision"][i, batch["imgs_len"][i]:] = 999.0
    changed = _logits(model, dirty)
    assert torch.allclose(base, changed, atol=1e-5), \
        "padding leaked into the prediction: max diff %.6f" \
        % (base - changed).abs().max().item()


def test_zero_lengths_stay_finite():
    model = build_model(CONFIG, 42)
    batch = _batch()
    batch["text_len"] = torch.zeros(4, dtype=torch.long)
    batch["spec_len"] = torch.zeros(4, dtype=torch.long)
    batch["imgs_len"] = torch.zeros(4, dtype=torch.long)
    logits = _logits(model, batch)
    assert torch.isfinite(logits).all(), "non-finite logits at len 0"


if __name__ == "__main__":
    test_padding_does_not_change_logits()
    test_zero_lengths_stay_finite()
    print("test_masking: PASS")
