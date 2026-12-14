"""Training and evaluation loop for v2b.

The seeding contract, learned the hard way in v2a: the seed is set
BEFORE the model is built, because starting weights are drawn at
construction time. Seeding only inside the training loop leaves the
initial weights unseeded and the same seed stops reproducing the
same starting model. build_model() below seeds first, then builds;
train_run() seeds again before the loop so shuffle and dropout
draws start from the seed. tests/test_seeding.py checks the
contract directly.

Other rules kept from v1: binarised BCE targets only, so the loss
is provably non-negative and I assert it; best checkpoint chosen on
MOSEI validation macro-F1 and saved to disk; evaluation loads that
checkpoint from disk (there is no in-memory-weights evaluation
path); thresholds tuned on MOSEI validation only, for both
configurations, so the control and combined runs are compared
under identical rules.
"""

import json
import os
import random

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import ConcatDataset, DataLoader

from .data import collate
from .metrics import (apply_thresholds, evaluate_scores, macro_f1,
                      tune_thresholds)
from .model import NativeMeanPooledTransformer, count_parameters


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_model(config, seed):
    """Seed first, then build. This order is the whole point."""
    seed_everything(seed)
    model = NativeMeanPooledTransformer(**config["model"])
    return model


def make_loader(dataset, batch_size, shuffle, seed, num_workers):
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset, batch_size=batch_size, shuffle=shuffle,
        collate_fn=collate, num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        generator=generator if shuffle else None)


@torch.no_grad()
def predict_scores(model, dataset, device, batch_size=64,
                   num_workers=2):
    """Sigmoid scores and labels for a split, in dataset order."""
    model.eval()
    loader = make_loader(dataset, batch_size, False, 0, num_workers)
    scores, labels = [], []
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        with torch.autocast(device_type=device.type,
                            enabled=device.type == "cuda"):
            logits = model.forward_batch(batch)
        scores.append(torch.sigmoid(logits.float()).cpu().numpy())
        labels.append(batch["label"].cpu().numpy())
    return np.concatenate(scores), np.concatenate(labels)


def _train_one_epoch(model, loader, optimiser, criterion, device,
                     scaler, grad_clip):
    model.train()
    total_loss, n_batches, n_skipped = 0.0, 0, 0
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        optimiser.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type,
                            enabled=device.type == "cuda"):
            logits = model.forward_batch(batch)
            loss = criterion(logits.float(), batch["label"])
        if not torch.isfinite(loss):
            # Counted and recorded, never silently dropped from the
            # average. A run with skipped batches says so in its
            # history file.
            n_skipped += 1
            continue
        scaler.scale(loss).backward()
        scaler.unscale_(optimiser)
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        scaler.step(optimiser)
        scaler.update()
        total_loss += float(loss.item())
        n_batches += 1
    if n_batches == 0:
        raise RuntimeError("every batch in the epoch was non-finite")
    mean_loss = total_loss / n_batches
    # Binarised BCE cannot go below zero. If this fires, the targets
    # are not binarised and the run must stop, not train on.
    assert mean_loss >= -1e-6, (
        "train loss went negative (%.6f); targets are not binarised"
        % mean_loss)
    return mean_loss, n_skipped


def train_run(config, seed, train_datasets, val_dataset, out_dir,
              device, num_workers=2):
    """Train one seed. Returns (best_checkpoint_path, history dict).

    train_datasets is a list (one entry for the control, MOSEI plus
    MELD for the combined run). Validation is always MOSEI val, for
    both configurations: model selection must not reward fitting
    MELD at MOSEI's expense, because the acceptance test is on
    MOSEI test segments.
    """
    os.makedirs(out_dir, exist_ok=True)
    train_cfg = config["train"]
    model = build_model(config, seed).to(device)
    # Re-seed so the training draws start from the seed regardless
    # of how many draws the model build consumed.
    seed_everything(seed)
    train_data = (train_datasets[0] if len(train_datasets) == 1
                  else ConcatDataset(train_datasets))
    train_loader = make_loader(
        train_data, train_cfg["batch_size"], True, seed, num_workers)
    optimiser = torch.optim.AdamW(
        model.parameters(), lr=train_cfg["lr"],
        weight_decay=train_cfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimiser, mode="max",
        patience=train_cfg["scheduler_patience"], factor=0.5)
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(config["pos_weights"],
                                dtype=torch.float32, device=device))
    scaler = torch.amp.GradScaler(
        "cuda", enabled=device.type == "cuda")
    best_f1, best_epoch, patience = -1.0, -1, 0
    best_path = os.path.join(out_dir, "best.pt")
    history = []
    for epoch in range(1, train_cfg["epochs"] + 1):
        loss, skipped = _train_one_epoch(
            model, train_loader, optimiser, criterion, device,
            scaler, train_cfg["grad_clip"])
        val_scores, y_val = predict_scores(
            model, val_dataset, device, train_cfg["batch_size"],
            num_workers)
        thresholds, _ = tune_thresholds(y_val, val_scores)
        val_f1 = macro_f1(
            y_val, apply_thresholds(val_scores, thresholds))
        scheduler.step(val_f1)
        history.append({
            "epoch": epoch, "train_loss": round(loss, 4),
            "val_macro_f1": round(val_f1, 4),
            "skipped_nonfinite_batches": skipped,
            "lr": optimiser.param_groups[0]["lr"],
        })
        print("epoch %d  loss %.4f  val macro-F1 %.4f%s"
              % (epoch, loss, val_f1,
                 "  (best)" if val_f1 > best_f1 else ""), flush=True)
        if val_f1 > best_f1:
            best_f1, best_epoch, patience = val_f1, epoch, 0
            torch.save({
                "state_dict": model.state_dict(),
                "epoch": epoch,
                "val_macro_f1": val_f1,
                "seed": seed,
                "config": config,
            }, best_path)
        else:
            patience += 1
            if patience >= train_cfg["early_stopping_patience"]:
                print("early stop at epoch %d" % epoch, flush=True)
                break
    record = {
        "seed": seed,
        "best_epoch": best_epoch,
        "best_val_macro_f1": best_f1,
        "parameters": count_parameters(model),
        "history": history,
    }
    with open(os.path.join(out_dir, "history.json"), "w") as f:
        json.dump(record, f, indent=2)
    with open(os.path.join(out_dir, "run_config.json"), "w") as f:
        json.dump(config, f, indent=2)
    return best_path, record


def load_best(checkpoint_path, device):
    """Build the model from the checkpoint's own config and load the
    weights from disk. The config travels with the checkpoint so an
    evaluation can never use a different architecture by accident."""
    blob = torch.load(checkpoint_path, map_location=device,
                      weights_only=False)
    model = NativeMeanPooledTransformer(**blob["config"]["model"])
    model.load_state_dict(blob["state_dict"])
    model.to(device)
    model.eval()
    return model, blob


def evaluate_checkpoint(checkpoint_path, val_dataset, test_dataset,
                        device, num_workers=2):
    """Thresholds from MOSEI validation, then one read of the test
    split. Returns the full report dict."""
    model, blob = load_best(checkpoint_path, device)
    config = blob["config"]
    batch_size = config["train"]["batch_size"]
    val_scores, y_val = predict_scores(
        model, val_dataset, device, batch_size, num_workers)
    thresholds, val_f1s = tune_thresholds(y_val, val_scores)
    test_scores, y_test = predict_scores(
        model, test_dataset, device, batch_size, num_workers)
    report = evaluate_scores(
        y_test, test_scores, thresholds,
        resamples=config["eval"]["bootstrap_resamples"],
        seed=config["eval"]["bootstrap_seed"])
    report.update({
        "seed": blob["seed"],
        "checkpoint_epoch": blob["epoch"],
        "best_val_macro_f1_at_selection": blob["val_macro_f1"],
        "val_macro_f1_with_final_thresholds": float(val_f1s.mean()),
        "config_name": config["name"],
    })
    return report
