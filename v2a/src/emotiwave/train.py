"""Training loop for v1.

v0 defects fixed here:
- BCE was fed raw intensities: loss went negative and rewarded
  infinite logits. v1 trains on BINARISED targets only, and asserts
  loss >= 0 every epoch (binarised BCE is provably >= 0).
- NaN batches were silently skipped (`if torch.isnan(loss): continue`
  with no counter and an unchanged denominator). v1 counts skipped
  batches, logs them, and never silently drops them from the average.
- The best checkpoint was saved but never reloaded. v1 saves the
  best checkpoint with its config + metrics, and evaluation loads it
  from disk - there is no in-memory-weights evaluation path.
- Only the split was seeded. v1 seeds random, numpy and torch, and
  records every seed in the run's metrics.
- The seed must be set BEFORE the model is built: the model's
  starting weights are drawn when it is constructed, so seeding
  after that leaves the initial weights unseeded and the same seed
  will not reproduce the same starting model. scripts/train.py
  seeds first, then builds the model; run_training seeds again
  before the training loop, so the training draws start from the
  seed regardless of how many draws the build consumed.
"""

import json
import random

import numpy as np
import torch
import torch.nn as nn

from .labels import EMOTIONS


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def train_one_epoch(model, loader, optimiser, criterion, device):
    model.train()
    total_loss, n_batches, n_skipped = 0.0, 0, 0
    for text, audio, visual, y in loader:
        text, audio, visual, y = (
            text.to(device), audio.to(device), visual.to(device), y.to(device),
        )
        optimiser.zero_grad()
        logits = model(text, audio, visual)
        loss = criterion(logits, y)
        if torch.isnan(loss):
            # Counted and logged, never silently skipped.
            n_skipped += 1
            continue
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimiser.step()
        total_loss += float(loss.item())
        n_batches += 1
    mean_loss = total_loss / max(n_batches, 1)
    # Binarised BCE is provably >= 0. If this fires, the targets are
    # not binarised - stop, do not train on.
    assert mean_loss >= -1e-6, f"train loss went negative ({mean_loss}); targets are not binarised"
    return mean_loss, n_skipped


@torch.no_grad()
def predict_scores(model, loader, device):
    """Return (sigmoid scores, binarised labels) for a loader."""
    model.eval()
    scores, labels = [], []
    for text, audio, visual, y in loader:
        logits = model(
            text.to(device), audio.to(device), visual.to(device)
        )
        scores.append(torch.sigmoid(logits).cpu().numpy())
        labels.append(y.numpy())
    return np.concatenate(scores), np.concatenate(labels)


def save_checkpoint(model, optimiser, epoch, val_macro_f1, config, path):
    torch.save(
        {
            "state_dict": model.state_dict(),
            "epoch": epoch,
            "val_macro_f1": val_macro_f1,
            "config": config,
        },
        path,
    )


def load_checkpoint(model, path, device):
    """Load a checkpoint from DISK. Every test evaluation goes through
    this function - there is no evaluation of in-memory weights."""
    blob = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(blob["state_dict"])
    return blob


def run_training(model, train_loader, val_loader, config, device, out_dir):
    """Train with early stopping (patience 15, best on val macro-F1).
    Returns the path of the saved best checkpoint. Thresholds are
    tuned separately, on validation only (see thresholds.py)."""
    from .thresholds import tune_thresholds

    # Re-seed before the training loop. The model must already have
    # been built after seeding (see the module note and
    # scripts/train.py); this second seeding makes the shuffle and
    # dropout draws start from the seed, independent of the draws
    # the model build consumed. It does not fix an unseeded build.
    seed_everything(config["seed"])
    optimiser = torch.optim.AdamW(
        model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"]
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimiser, mode="max", patience=5, factor=0.5
    )
    criterion = nn.BCEWithLogitsLoss(pos_weight=config["pos_weight"].to(device))
    best_f1, best_epoch, patience = -1.0, -1, 0
    best_path = f"{out_dir}/best.pt"
    history = []
    for epoch in range(1, config["epochs"] + 1):
        loss, skipped = train_one_epoch(
            model, train_loader, optimiser, criterion, device
        )
        scores, y_val = predict_scores(model, val_loader, device)
        thresholds, _ = tune_thresholds(y_val, scores)
        from .thresholds import apply_thresholds
        from .baselines import macro_f1

        val_f1 = macro_f1(y_val, apply_thresholds(scores, thresholds))
        scheduler.step(val_f1)
        history.append(
            {"epoch": epoch, "loss": round(loss, 4), "val_macro_f1": round(val_f1, 4),
             "skipped_nan_batches": skipped}
        )
        if val_f1 > best_f1:
            best_f1, best_epoch, patience = val_f1, epoch, 0
            save_checkpoint(model, optimiser, epoch, val_f1, config, best_path)
        else:
            patience += 1
            if patience >= 15:
                break
    with open(f"{out_dir}/history.json", "w") as f:
        json.dump(
            {"best_epoch": best_epoch, "best_val_macro_f1": best_f1,
             "history": history, "emotions": EMOTIONS},
            f, indent=2,
        )
    return best_path, best_f1, best_epoch
