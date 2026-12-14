"""Local smoke test for the diagnosis code paths. Not a probe run.

Reuses the pilot conversion from smoke_test.py, then proves the new
paths execute: a text_only config trains and evaluates, the
inverse pos_weight mode computes, and the video aggregation script
runs end to end on a checkpoint with group_ids present. The pilot
has no group_ids, so the smoke split invents video ids (four
segments per video); the aggregation numbers mean nothing, only
the code path is being proven.
"""

import json
import os
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import torch

from emotiwave_v2b.data import FeatureSplit, pos_weights
from emotiwave_v2b.train import evaluate_checkpoint, train_run
from smoke_test import convert_pilot
from train import load_config

HERE = os.path.dirname(__file__)


def main():
    device = torch.device("cpu")
    with tempfile.TemporaryDirectory() as tmp:
        paths = convert_pilot(tmp)
        # Add invented group_ids so aggregation has videos to group.
        for name, path in paths.items():
            z = dict(np.load(path))
            n = z["label_v1"].shape[0]
            z["group_ids"] = np.array(
                ["video%03d" % (i // 4) for i in range(n)])
            z["clip_ids"] = np.array(
                ["clip%03d" % i for i in range(n)])
            np.savez(path, **z)
        cache = os.path.join(tmp, "cache")
        train_ds = FeatureSplit(paths["mosei_train"], cache)
        val_ds = FeatureSplit(paths["mosei_val"], cache)
        test_ds = FeatureSplit(paths["mosei_test"], cache)
        print("group_ids ok:", val_ds.group_ids()[:3])

        # Inverse weighting mode computes and differs from sqrt.
        labels = [train_ds.labels()]
        w_inv = pos_weights(labels, mode="inverse")
        w_sqrt = pos_weights(labels, mode="sqrt")
        assert np.allclose(w_sqrt, np.sqrt(w_inv), atol=1e-5)
        print("pos_weight inverse ok:", [round(float(w), 3)
                                         for w in w_inv])

        # Text-only probe config, tiny and fast.
        config = load_config(os.path.join(
            HERE, "..", "configs", "text_only.yaml"))
        config["train"].update({"epochs": 2, "batch_size": 8,
                                "early_stopping_patience": 5})
        config["eval"]["bootstrap_resamples"] = 50
        config["pos_weights"] = [float(w) for w in w_sqrt]
        out_dir = os.path.join(tmp, "runs", "text_only_seed42")
        best_path, record = train_run(
            config, 42, [train_ds], val_ds, out_dir, device,
            num_workers=0)
        report = evaluate_checkpoint(
            best_path, val_ds, test_ds, device, num_workers=0)
        print("text_only smoke macro-F1 %.4f (meaningless, pilot)"
              % report["macro_f1"])

        # Aggregation script end to end on that checkpoint. It
        # reads mosei_val/mosei_test from a data dir, so point it
        # at the converted pilot folder.
        agg_out = os.path.join(tmp, "video_aggregation.json")
        subprocess.run(
            [sys.executable,
             os.path.join(HERE, "aggregate_videos.py"),
             "--data-dir", tmp, "--cache-dir", cache,
             "--checkpoints", best_path,
             "--out", agg_out, "--num-workers", "0"],
            check=True)
        agg = json.load(open(agg_out))
        print("aggregation smoke segment %.4f video %.4f"
              % (agg["segment_mean_macro_f1"],
                 agg["video_mean_macro_f1"]))
    print("SMOKE DIAGNOSIS PASS")


if __name__ == "__main__":
    main()
