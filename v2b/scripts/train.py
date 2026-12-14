"""Train one v2b run (one configuration, one seed).

Usage on Kaggle, with the private features dataset attached:
  python scripts/train.py --config configs/control.yaml --seed 42 \
      --data-dir /kaggle/input/emotiwave-v2b-native-features \
      --out-dir runs/control_seed42

The seed is set before the model is built (see train.build_model).
This script only trains and selects on MOSEI validation. It never
reads the test split; scripts/evaluate.py does that, once, from
the saved best checkpoint.
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import torch
import yaml

from emotiwave_v2b.data import FeatureSplit, census, pos_weights
from emotiwave_v2b.train import train_run


def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)


def open_split(data_dir, cache_dir, source):
    return FeatureSplit(
        os.path.join(data_dir, source + ".npz"), cache_dir, source)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--cache-dir", default=None,
                        help="where unpacked .npy files live; "
                             "defaults to <out-dir>/../feature_cache")
    parser.add_argument("--epochs", type=int, default=None,
                        help="override for smoke runs only")
    parser.add_argument("--num-workers", type=int, default=2)
    args = parser.parse_args()

    config = load_config(args.config)
    if args.epochs is not None:
        config["train"]["epochs"] = args.epochs
    cache_dir = args.cache_dir or os.path.join(
        os.path.dirname(os.path.abspath(args.out_dir)), "feature_cache")
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu")
    print("config %s  seed %d  device %s"
          % (config["name"], args.seed, device), flush=True)

    train_datasets = [open_split(args.data_dir, cache_dir, s)
                      for s in config["train_sources"]]
    val_dataset = open_split(args.data_dir, cache_dir,
                             config["val_source"])
    for ds in train_datasets + [val_dataset]:
        print(ds.name, json.dumps(census(ds.labels())), flush=True)

    weights = pos_weights([ds.labels() for ds in train_datasets],
                          mode=config["pos_weight_mode"])
    config["pos_weights"] = [float(w) for w in weights]
    print("pos_weights (%s): %s"
          % (config["pos_weight_mode"],
             [round(w, 4) for w in config["pos_weights"]]), flush=True)

    best_path, record = train_run(
        config, args.seed, train_datasets, val_dataset,
        args.out_dir, device, num_workers=args.num_workers)
    print("best checkpoint %s  epoch %d  val macro-F1 %.4f"
          % (best_path, record["best_epoch"],
             record["best_val_macro_f1"]), flush=True)


if __name__ == "__main__":
    main()
