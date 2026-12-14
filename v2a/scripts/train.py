"""Train one seed - the v1 model (default) or the v2a sequence model
(--model sequence, configs/config_v2a.yaml).

Usage: python scripts/train.py --config configs/config.yaml --seed 42 \
         --data data/processed --out runs/seed42
Saves best.pt (best-validation checkpoint, loaded from disk by every
later evaluation), history.json, and a copy of the config.
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--model", default="transformer",
                        choices=["transformer", "lstm", "sequence"])
    args = parser.parse_args()

    import numpy as np
    import torch
    import yaml
    from torch.utils.data import DataLoader, TensorDataset

    from emotiwave.model import (
        MeanPooledTransformer, PackedBiLSTM, SequenceTransformer,
        count_parameters,
    )
    from emotiwave.train import run_training, seed_everything

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    with open(os.path.join(args.data, "split.json")) as f:
        split = json.load(f)
    data = np.load(os.path.join(args.data, "mosei_v1.npz"))
    n = len(data["video_ids"])
    text = np.stack([data[f"text_{i}"] for i in range(n)])
    audio = np.stack([data[f"audio_{i}"] for i in range(n)])
    visual = np.stack([data[f"visual_{i}"] for i in range(n)])
    labels = data["labels"]

    def make_loader(idx):
        ds = TensorDataset(
            torch.tensor(text[idx]), torch.tensor(audio[idx]),
            torch.tensor(visual[idx]), torch.tensor(labels[idx]),
        )
        return DataLoader(ds, batch_size=cfg["train"]["batch_size"], shuffle=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    # Seed BEFORE building the model. The seed controls the model's
    # starting weights, so seeding after the model is built leaves
    # the initial weights unseeded: re-running the same seed would
    # not reproduce the same starting model. run_training seeds
    # again before the training loop, so the shuffle and dropout
    # draws start from the seed too, independent of how many draws
    # the model build consumed.
    seed_everything(args.seed)
    # "sequence" is the v2a model (configs/config_v2a.yaml). The
    # "transformer" branch is the v1 flagship path, unchanged.
    if args.model == "sequence":
        model = SequenceTransformer().to(device)
    elif args.model == "lstm":
        model = PackedBiLSTM().to(device)
    else:  # "transformer"
        model = MeanPooledTransformer().to(device)
    print(f"model {args.model}: {count_parameters(model):,} parameters "
          f"(printed from the model, not hand-counted)")
    train_cfg = {
        "seed": args.seed, "model": args.model,
        "lr": cfg["train"]["lr"],
        "weight_decay": cfg["train"]["weight_decay"],
        "epochs": cfg["train"]["epochs"],
        "pos_weight": torch.tensor(split["pos_weights"], dtype=torch.float32),
    }
    os.makedirs(args.out, exist_ok=True)
    best_path, best_f1, best_epoch = run_training(
        model, make_loader(split["train"]), make_loader(split["val"]),
        train_cfg, device, args.out,
    )
    with open(os.path.join(args.out, "config.json"), "w") as f:
        json.dump({"seed": args.seed, "model": args.model,
                   "best_epoch": best_epoch, "best_val_macro_f1": best_f1,
                   "config_file": args.config}, f, indent=2)
    print(f"best checkpoint: {best_path} (epoch {best_epoch}, "
          f"val macro-F1 {best_f1:.4f})")


if __name__ == "__main__":
    main()
