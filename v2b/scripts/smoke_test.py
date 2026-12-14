"""Local smoke test on the pilot features. Not a training run.

The pilot file (data/pilot/pilot_features.npz, 103 clips) used the
pre-correction conventions: audio in dB in [-80, 0] and vision as
float in [0, 1]. The final features store raw mel power and uint8
pixels. This script converts a copy of the pilot into the final
format in a temp folder, then proves the real loader, model,
training loop, checkpoint save/load, threshold tuning, evaluation
and acceptance code all execute. Numbers here mean nothing; the
pilot is tiny and mixed. Only the code paths are being proven.

Conversion, smoke only: vision float x 255 to uint8; audio dB back
to power with 10 ** (dB / 10), scaled by 1000 to sit in the raw
power range the final features have.
"""

import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import torch

from emotiwave_v2b.data import FeatureSplit, census, pos_weights
from emotiwave_v2b.metrics import acceptance
from emotiwave_v2b.model import count_parameters
from emotiwave_v2b.train import build_model, evaluate_checkpoint, \
    load_best, train_run
from train import load_config

PILOT = os.path.join(os.path.dirname(__file__), "..", "..",
                     "data", "pilot", "pilot_features.npz")


def convert_pilot(tmp):
    z = np.load(PILOT)
    n = z["label_v1"].shape[0]
    arrays = {
        "text": z["text"].astype(np.float32),
        "audio": (np.power(10.0, z["audio"] / 10.0) * 1000.0
                  ).astype(np.float32),
        "vision": np.round(z["vision"] * 255).astype(np.uint8),
        "text_lens": z["text_lens"], "spec_lens": z["spec_lens"],
        "imgs_lens": z["imgs_lens"],
        "label_v1": z["label_v1"], "label_samsemo": z["label_samsemo"],
    }
    # Deterministic split of the 103 pilot clips. Sizes only need
    # to exercise the code; they carry no meaning.
    rng = np.random.default_rng(42)
    order = rng.permutation(n)
    splits = {"mosei_train": order[:64], "mosei_val": order[64:84],
              "mosei_test": order[84:]}
    paths = {}
    for name, idx in splits.items():
        path = os.path.join(tmp, name + ".npz")
        np.savez(path, **{k: v[idx] for k, v in arrays.items()})
        paths[name] = path
        print("converted %s: %d clips" % (name, len(idx)))
    return paths


def main():
    device = torch.device("cpu")
    config = load_config(os.path.join(
        os.path.dirname(__file__), "..", "configs", "control.yaml"))
    # Small and fast for the smoke run; the real config is untouched.
    config["train"].update({"epochs": 2, "batch_size": 8,
                            "early_stopping_patience": 5})
    config["eval"]["bootstrap_resamples"] = 50

    with tempfile.TemporaryDirectory() as tmp:
        paths = convert_pilot(tmp)
        cache = os.path.join(tmp, "cache")
        train_ds = FeatureSplit(paths["mosei_train"], cache)
        val_ds = FeatureSplit(paths["mosei_val"], cache)
        test_ds = FeatureSplit(paths["mosei_test"], cache)
        print("loader OK:", train_ds.name, len(train_ds),
              json.dumps(census(train_ds.labels())))

        example = train_ds[0]
        print("example shapes:",
              {k: tuple(v.shape) for k, v in example.items()
               if torch.is_tensor(v) and v.ndim > 0})

        weights = pos_weights([train_ds.labels()],
                              mode=config["pos_weight_mode"])
        config["pos_weights"] = [float(w) for w in weights]
        print("pos_weights:", [round(w, 4)
                               for w in config["pos_weights"]])

        model = build_model(config, 42)
        print("parameters:", count_parameters(model))
        model.eval()
        with torch.no_grad():
            from emotiwave_v2b.data import collate
            batch = collate([train_ds[i] for i in range(4)])
            logits = model.forward_batch(batch)
        print("forward logits shape:", tuple(logits.shape),
              "finite:", bool(torch.isfinite(logits).all()))
        assert logits.shape == (4, 6)
        assert torch.isfinite(logits).all()

        out_dir = os.path.join(tmp, "run")
        best_path, record = train_run(
            config, 42, [train_ds], val_ds, out_dir, device,
            num_workers=0)
        print("training OK: best epoch", record["best_epoch"],
              "val macro-F1 %.4f" % record["best_val_macro_f1"],
              "losses", [h["train_loss"] for h in record["history"]])
        assert all(h["train_loss"] >= 0 for h in record["history"])

        loaded, blob = load_best(best_path, device)
        print("checkpoint reload OK: epoch", blob["epoch"],
              "seed", blob["seed"])

        report = evaluate_checkpoint(
            best_path, val_ds, test_ds, device, num_workers=0)
        print("evaluation OK: test macro-F1 %.4f CI [%.4f, %.4f] "
              "always-Happy %.4f thresholds %s"
              % (report["macro_f1"], report["bootstrap_ci_95"][0],
                 report["bootstrap_ci_95"][1],
                 report["always_happy_macro_f1"],
                 {k: round(v, 2)
                  for k, v in report["thresholds"].items()}))

        # Acceptance code path on the smoke report paired with
        # itself: gain must be exactly zero and not accepted.
        verdict = acceptance({42: report}, {42: report})
        print("acceptance path OK: mean gain %.4f accepted %s"
              % (verdict["mean_paired_gain"], verdict["accepted"]))
        assert verdict["mean_paired_gain"] == 0.0
        assert not verdict["accepted"]

    print("SMOKE TEST PASS")


if __name__ == "__main__":
    main()
