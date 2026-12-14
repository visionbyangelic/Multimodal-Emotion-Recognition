"""Evaluate a checkpoint on test - best checkpoint only (v1 or v2a).

The checkpoint is LOADED FROM DISK before any test number is
computed. There is no evaluation of in-memory weights.

Usage: python scripts/evaluate.py --checkpoint runs/seed42/best.pt \
         --data data/processed --out runs/seed42/test_report.json
Also runs the 7-configuration ablation when --ablate is passed.
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--ablate", action="store_true")
    args = parser.parse_args()

    import numpy as np
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    from emotiwave.evaluate import full_report, save_report
    from emotiwave.model import (
        MeanPooledTransformer, PackedBiLSTM, SequenceTransformer,
    )
    from emotiwave.thresholds import tune_thresholds
    from emotiwave.train import load_checkpoint, predict_scores

    with open(os.path.join(args.data, "split.json")) as f:
        split = json.load(f)
    data = np.load(os.path.join(args.data, "mosei_v1.npz"))
    n = len(data["video_ids"])
    text = np.stack([data[f"text_{i}"] for i in range(n)])
    audio = np.stack([data[f"audio_{i}"] for i in range(n)])
    visual = np.stack([data[f"visual_{i}"] for i in range(n)])
    labels = data["labels"]

    def make_loader(idx, shuffle=False):
        ds = TensorDataset(
            torch.tensor(text[idx]), torch.tensor(audio[idx]),
            torch.tensor(visual[idx]), torch.tensor(labels[idx]),
        )
        return DataLoader(ds, batch_size=64, shuffle=shuffle)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    blob = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model_kind = blob["config"].get("model", "transformer") \
        if isinstance(blob.get("config"), dict) else "transformer"
    # "sequence" is the v2a model. The "transformer" branch is the v1
    # flagship path, unchanged; "lstm" is the v1 baseline.
    if model_kind == "sequence":
        model = SequenceTransformer().to(device)
    elif model_kind == "lstm":
        model = PackedBiLSTM().to(device)
    else:  # "transformer" and any legacy value
        model = MeanPooledTransformer().to(device)
    load_checkpoint(model, args.checkpoint, device)
    print(f"evaluating checkpoint from epoch {blob['epoch']} "
          f"(val macro-F1 {blob['val_macro_f1']:.4f}) - loaded from disk")

    val_scores, y_val = predict_scores(model, make_loader(split["val"]), device)
    thresholds, _ = tune_thresholds(y_val, val_scores)
    print(f"thresholds tuned on validation only: {thresholds}")
    test_scores, y_test = predict_scores(model, make_loader(split["test"]), device)
    report = full_report(y_test, test_scores, thresholds, split_name="test")
    report["checkpoint"] = args.checkpoint
    report["checkpoint_epoch"] = blob["epoch"]
    # Record which seed this report belongs to, from the checkpoint's
    # saved config (train.py stores it there). report.py needs it to
    # label its table correctly - the checkpoint epoch is not the seed,
    # and confusing the two is how the v1_results.md table was
    # mislabelled in the Version 4 Kaggle run.
    cfg = blob.get("config") if isinstance(blob, dict) else None
    if isinstance(cfg, dict) and "seed" in cfg:
        report["seed"] = cfg["seed"]
    save_report(report, args.out)
    print(f"TEST macro-F1 {report['macro_f1']} "
          f"95% CI {report['bootstrap_ci_95']['macro_f1']} "
          f"(always-Happy baseline "
          f"{report['baselines']['always_happy_macro_f1']})")
    for row in report["per_class"]:
        print(f"  {row['emotion']:9s} P {row['precision']:.3f} "
              f"R {row['recall']:.3f} F1 {row['f1']:.3f} "
              f"(support {row['support']})")

    if args.ablate:
        from emotiwave.baselines import macro_f1
        from emotiwave.thresholds import apply_thresholds

        configs = {
            "T+A+V": [True, True, True], "T": [True, False, False],
            "A": [False, True, False], "V": [False, False, True],
            "T+A": [True, True, False], "T+V": [True, False, True],
            "A+V": [False, True, True],
        }
        full = report["macro_f1"]
        ablation = {}
        for name, keep in configs.items():
            # Zeroed-feature simulation, documented as such in V1_PLAN:
            # the dropped modality still enters as a bias token.
            import torch as _t

            mask = _t.tensor(keep, dtype=_t.bool)
            scores = []
            model.eval()
            with _t.no_grad():
                for t, a, v, _ in make_loader(split["test"]):
                    logits = model(t.to(device), a.to(device), v.to(device),
                                   drop_mask=mask.unsqueeze(0).expand(t.size(0), 3).to(device))
                    scores.append(_t.sigmoid(logits).cpu().numpy())
            scores = np.concatenate(scores)
            f1 = macro_f1(y_test, apply_thresholds(scores, thresholds))
            ablation[name] = {"macro_f1": round(float(f1), 4),
                              "retention_vs_full": round(float(f1) / full, 4)
                              if full else None}
            print(f"  ablation {name}: F1 {f1:.4f} "
                  f"(retention {ablation[name]['retention_vs_full']})")
        with open(args.out.replace(".json", "_ablation.json"), "w") as f:
            json.dump(ablation, f, indent=2)


if __name__ == "__main__":
    main()
