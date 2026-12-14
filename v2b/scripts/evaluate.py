"""Evaluate one saved v2b checkpoint.

Thresholds are tuned on MOSEI validation only, then the MOSEI test
split is read once. With --secondary, the same checkpoint and the
same thresholds are also reported on MELD test as a secondary
check. MELD numbers never feed back into selection or thresholds.
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import torch

from emotiwave_v2b.data import FeatureSplit
from emotiwave_v2b.train import evaluate_checkpoint, load_best, \
    predict_scores
from emotiwave_v2b.metrics import evaluate_scores, tune_thresholds
from train import load_config, open_split


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--secondary", action="store_true",
                        help="also report MELD test (secondary)")
    parser.add_argument("--num-workers", type=int, default=2)
    args = parser.parse_args()

    config = load_config(args.config)
    cache_dir = args.cache_dir or os.path.join(
        os.path.dirname(os.path.abspath(args.out)), "feature_cache")
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu")
    val_dataset = open_split(args.data_dir, cache_dir,
                             config["val_source"])
    test_dataset = open_split(args.data_dir, cache_dir,
                              config["test_source"])
    report = evaluate_checkpoint(
        args.checkpoint, val_dataset, test_dataset, device,
        num_workers=args.num_workers)

    if args.secondary:
        model, blob = load_best(args.checkpoint, device)
        batch_size = blob["config"]["train"]["batch_size"]
        val_scores, y_val = predict_scores(
            model, val_dataset, device, batch_size, args.num_workers)
        thresholds, _ = tune_thresholds(y_val, val_scores)
        meld_test = open_split(args.data_dir, cache_dir,
                               config["secondary_test_source"])
        scores, y = predict_scores(
            model, meld_test, device, batch_size, args.num_workers)
        report["secondary_meld_test"] = evaluate_scores(
            y, scores, thresholds,
            resamples=config["eval"]["bootstrap_resamples"],
            seed=config["eval"]["bootstrap_seed"])

    os.makedirs(os.path.dirname(os.path.abspath(args.out)),
                exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(report, f, indent=2)
    print("%s seed %d  MOSEI test macro-F1 %.4f  CI [%.4f, %.4f]  "
          "always-Happy %.4f"
          % (report["config_name"], report["seed"],
             report["macro_f1"], report["bootstrap_ci_95"][0],
             report["bootstrap_ci_95"][1],
             report["always_happy_macro_f1"]), flush=True)
    if args.secondary:
        print("secondary MELD test macro-F1 %.4f"
              % report["secondary_meld_test"]["macro_f1"], flush=True)


if __name__ == "__main__":
    main()
