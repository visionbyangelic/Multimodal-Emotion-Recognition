"""Video-level aggregation of existing checkpoints, no new training.

The v1 flagship was scored per video (361 test videos, pooled
features). The v2b runs were scored per segment (1,709 test
segments, native features). Those two numbers cannot be compared
directly, and part of the gap between them may be the scoring unit
alone: a segment label is noisier than a video label, and averaging
segment probabilities over a video is a different, easier decision.

This script measures that part without any new training. For each
checkpoint it dumps MOSEI validation and test segment
probabilities, averages them per group_id (the video), tunes
thresholds on the aggregated validation videos, and scores the
aggregated test videos against any-positive-per-video labels. It
also reproduces the segment-level score from the same probabilities
as a sanity check: if that does not match the recorded result,
the aggregation numbers cannot be trusted either.

First used on the control checkpoints in the diagnosis (video mean
0.6380). The follow-ups run it on the combined checkpoints too,
exploratory and post-hoc: the segment-level NOT ACCEPTED verdict
was defined before the runs and does not move whatever this shows.

Usage on Kaggle, with the private features dataset attached and the
checkpoints in the code dataset:
  python scripts/aggregate_videos.py \
      --data-dir /kaggle/input/.../emotiwave-v2b-native-features \
      --cache-dir /tmp/feature_cache \
      --checkpoints checkpoints/combined_seed42_best.pt \
                    checkpoints/combined_seed7_best.pt \
                    checkpoints/combined_seed123_best.pt \
      --out results/video_aggregation_combined.json
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import torch

from emotiwave_v2b.metrics import evaluate_scores, tune_thresholds
from emotiwave_v2b.train import load_best, predict_scores
from train import open_split


def aggregate_by_video(scores, labels, group_ids):
    """Mean probability per video; label is any-positive per video.

    Order is first appearance in the split, so the output is stable
    and the video count can be checked against the split record.
    """
    order = []
    rows = {}
    for i, gid in enumerate(group_ids):
        if gid not in rows:
            rows[gid] = []
            order.append(gid)
        rows[gid].append(i)
    agg_scores = np.stack(
        [scores[rows[g]].mean(axis=0) for g in order])
    agg_labels = np.stack(
        [labels[rows[g]].max(axis=0) for g in order])
    return agg_scores, agg_labels, order


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--cache-dir", default="/tmp/feature_cache")
    parser.add_argument("--checkpoints", nargs="+", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--num-workers", type=int, default=2)
    args = parser.parse_args()

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu")
    val_ds = open_split(args.data_dir, args.cache_dir, "mosei_val")
    test_ds = open_split(args.data_dir, args.cache_dir, "mosei_test")
    val_groups = val_ds.group_ids()
    test_groups = test_ds.group_ids()
    print("val %d segments / %d videos; test %d segments / %d videos"
          % (len(val_ds), len(set(val_groups)),
             len(test_ds), len(set(test_groups))), flush=True)

    per_seed = {}
    for ckpt in args.checkpoints:
        model, blob = load_best(ckpt, device)
        config = blob["config"]
        batch_size = config["train"]["batch_size"]
        val_scores, y_val = predict_scores(
            model, val_ds, device, batch_size, args.num_workers)
        test_scores, y_test = predict_scores(
            model, test_ds, device, batch_size, args.num_workers)

        # Sanity check first: segment-level score from these exact
        # probabilities, thresholds from segment validation, the
        # same protocol as the recorded control evaluation.
        seg_thresholds, _ = tune_thresholds(y_val, val_scores)
        segment = evaluate_scores(
            y_test, test_scores, seg_thresholds,
            resamples=config["eval"]["bootstrap_resamples"],
            seed=config["eval"]["bootstrap_seed"])

        # Then the aggregation: mean probability per video,
        # thresholds tuned on aggregated validation videos only.
        agg_val_scores, agg_y_val, _ = aggregate_by_video(
            val_scores, y_val, val_groups)
        agg_test_scores, agg_y_test, _ = aggregate_by_video(
            test_scores, y_test, test_groups)
        agg_thresholds, _ = tune_thresholds(
            agg_y_val, agg_val_scores)
        video = evaluate_scores(
            agg_y_test, agg_test_scores, agg_thresholds,
            resamples=config["eval"]["bootstrap_resamples"],
            seed=config["eval"]["bootstrap_seed"])

        seed = int(blob["seed"])
        per_seed[str(seed)] = {
            "checkpoint": os.path.basename(ckpt),
            "segment_level": segment,
            "video_level": video,
            "n_val_videos": int(agg_y_val.shape[0]),
            "n_test_videos": int(agg_y_test.shape[0]),
        }
        print("seed %d  segment macro-F1 %.4f  video macro-F1 %.4f  "
              "video always-Happy %.4f"
              % (seed, segment["macro_f1"], video["macro_f1"],
                 video["always_happy_macro_f1"]), flush=True)

    report = {
        "per_seed": per_seed,
        "segment_mean_macro_f1": float(np.mean(
            [v["segment_level"]["macro_f1"]
             for v in per_seed.values()])),
        "video_mean_macro_f1": float(np.mean(
            [v["video_level"]["macro_f1"]
             for v in per_seed.values()])),
        "note": ("Same checkpoints, same probabilities. The only "
                 "change is the scoring unit: mean segment "
                 "probability per video, any-positive video labels, "
                 "thresholds from aggregated validation videos."),
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)),
                exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(report, f, indent=2)
    print("segment mean %.4f  video mean %.4f"
          % (report["segment_mean_macro_f1"],
             report["video_mean_macro_f1"]), flush=True)


if __name__ == "__main__":
    main()
