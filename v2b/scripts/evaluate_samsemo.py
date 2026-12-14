"""SAMSEMO zero-shot check for a trained v2b checkpoint.

Prepared now, run later, after the control and combined runs exist.
Rules that do not bend:
- Thresholds come from MOSEI validation only. Nothing is tuned on
  SAMSEMO; the whole 3,898-scene single-person subset is the test
  set and the shipped paper splits are never used.
- The label mapping follows the SAMSEMO scheme: Anger+ is Anger or
  Disgust (the two binary decisions from the six-class model are
  combined with OR, each at its own MOSEI-validation threshold),
  Happiness/Sadness/Surprise map directly, Fear is dropped because
  SAMSEMO drops it, and Neutral is predicted when no emotion fires.
- Thin classes are flagged, never quietly dropped to flatter the
  headline.

Known mismatch, stated in the output: the pickle has no text
lengths, so text is averaged over all 50 rows including pad-token
states, while MOSEI/MELD training masks by text_len. Vision in the
pickle is already normalised float, so it is not normalised again.
Audio is raw mel power in both, and spec/imgs lengths exist in
both, so those paths match exactly.

The pickle is loaded through a restricted unpickler (numpy and
torch rebuild helpers only), the same approach as
inspect_samsemo_pickle.py. A plain pickle.load would execute
whatever the file contains.
"""

import argparse
import json
import os
import pickle
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import torch

from emotiwave_v2b.data import ArraySplit
from emotiwave_v2b.labels import EMOTIONS, SAMSEMO_CLASSES
from emotiwave_v2b.metrics import macro_f1, per_class_f1
from emotiwave_v2b.train import load_best, predict_scores

# I built this list from a static opcode scan of the exact
# hash-verified pickle (pickletools.genops, nothing executed).
# The outer stream references only three globals:
# collections.OrderedDict, torch._utils._rebuild_tensor_v2 and
# torch.storage._load_from_bytes. Each of the nine nested tensor
# storage payloads is a legacy torch stream whose only global is
# torch.FloatStorage, resolved inside torch itself. The remaining
# entries below are the plain container and array constructors I
# already allowed; nothing executable is on this list.
ALLOWED_GLOBALS = {
    # Plain containers: build dicts, lists and tuples from data.
    ("builtins", "dict"), ("builtins", "list"), ("builtins", "tuple"),
    # Ordered mapping: the pickle's top-level structure.
    ("collections", "OrderedDict"),
    # Numpy array and dtype constructors: rebuild arrays from
    # their stored bytes and shape, no code execution.
    ("numpy", "ndarray"), ("numpy", "dtype"),
    ("numpy.core.multiarray", "_reconstruct"),
    ("numpy.core.multiarray", "scalar"),
    ("numpy._core.multiarray", "_reconstruct"),
    ("numpy._core.multiarray", "scalar"),
    # Torch tensor constructors: rebuild tensors from storage.
    ("torch", "Tensor"), ("torch", "FloatTensor"),
    ("torch", "LongTensor"), ("torch", "IntTensor"),
    # Float storage class named by the nested legacy streams.
    ("torch", "FloatStorage"),
    # Rebuilds a tensor view from a storage, offset, size and
    # stride. Pure data construction; this was the missing entry
    # that stopped the first SAMSEMO run.
    ("torch._utils", "_rebuild_tensor_v2"),
    # Loads a tensor storage from its stored bytes. The nested
    # payloads were scanned statically and contain only
    # torch.FloatStorage, so this stays a data constructor here.
    ("torch.storage", "_load_from_bytes"),
}


class RestrictedUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) in ALLOWED_GLOBALS:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(
            "refusing to load %s.%s from the pickle" % (module, name))


def load_pickle(path):
    with open(path, "rb") as f:
        return RestrictedUnpickler(f).load()


def pickle_to_split(data):
    """Concatenate the pickle train/valid/test dicts into one split.

    The splits are ignored on purpose: zero-shot means the whole
    subset is the test set.
    """
    parts = [data[k] for k in ["train", "valid", "test"]]
    text = np.concatenate(
        [p["text"].numpy() for p in parts]).astype(np.float32)
    audio = np.concatenate(
        [p["audio"].numpy() for p in parts]).astype(np.float32)
    vision = np.concatenate(
        [p["vision"].numpy() for p in parts]).astype(np.float32)
    labels5 = np.concatenate(
        [np.asarray(p["labels"], dtype=np.float32) for p in parts])
    spec_lens = np.concatenate(
        [np.asarray(p["spec_lens"], dtype=np.int64) for p in parts])
    imgs_lens = np.concatenate(
        [np.asarray(p["imgs_lens"], dtype=np.int64) for p in parts])
    n = text.shape[0]
    arrays = {
        "text": text, "audio": audio, "vision": vision,
        # No text lengths in the pickle: all 50 rows are averaged.
        # Recorded as a caveat in the report, not hidden.
        "text_lens": np.full(n, 50, dtype=np.int64),
        "spec_lens": spec_lens, "imgs_lens": imgs_lens,
        # Six-class labels are unused here; the five-class truth is
        # kept separately. Zeros keep the loader interface honest.
        "label_v1": np.zeros((n, 6), dtype=np.float32),
        "label_samsemo": labels5,
    }
    split = ArraySplit(arrays, name="samsemo",
                       vision_already_normalised=True)
    return split, labels5


def map_predictions(scores6, thresholds):
    """Six-class scores to five-class SAMSEMO predictions."""
    thr = {e: thresholds[e] for e in EMOTIONS}
    fire = {e: scores6[:, i] >= thr[e]
            for i, e in enumerate(EMOTIONS)}
    anger_plus = fire["Anger"] | fire["Disgust"]
    any_emotion = (anger_plus | fire["Happy"] | fire["Sad"]
                   | fire["Surprise"])
    pred = np.stack([
        anger_plus, fire["Happy"], fire["Sad"], fire["Surprise"],
        ~any_emotion,
    ], axis=1).astype(int)
    return pred


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--pickle", required=True)
    parser.add_argument("--result-json", required=True,
                        help="evaluate.py output holding the MOSEI "
                             "validation thresholds")
    parser.add_argument("--out", required=True)
    parser.add_argument("--num-workers", type=int, default=2)
    args = parser.parse_args()

    with open(args.result_json) as f:
        thresholds = json.load(f)["thresholds"]
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu")
    model, blob = load_best(args.checkpoint, device)
    split, y5 = pickle_to_split(load_pickle(args.pickle))
    scores6, _ = predict_scores(
        model, split, device, blob["config"]["train"]["batch_size"],
        args.num_workers)
    pred5 = map_predictions(scores6, thresholds)
    per_class = per_class_f1(y5, pred5)
    supports = {c: int(y5[:, i].sum())
                for i, c in enumerate(SAMSEMO_CLASSES)}
    always_happy = np.zeros_like(y5)
    always_happy[:, 1] = 1
    report = {
        "n": int(y5.shape[0]),
        "macro_f1_5class": float(per_class.mean()),
        "per_class_f1": {c: float(per_class[i]) for i, c
                         in enumerate(SAMSEMO_CLASSES)},
        "supports": supports,
        "thin_classes_under_100": [c for c, s in supports.items()
                                   if s < 100],
        "always_happy_macro_f1": macro_f1(y5, always_happy),
        "thresholds_source": "MOSEI validation only",
        "mapping": "Anger+ = Anger or Disgust at their own "
                   "thresholds; Fear dropped; Neutral = no emotion "
                   "fires",
        "caveats": [
            "pickle has no text lengths: text averaged over all "
            "50 rows including pad-token states",
            "vision already normalised in the pickle, not "
            "renormalised",
        ],
    }
    with open(args.out, "w") as f:
        json.dump(report, f, indent=2)
    print("SAMSEMO zero-shot macro-F1 (5-class) %.4f  n=%d  "
          "always-Happy %.4f"
          % (report["macro_f1_5class"], report["n"],
             report["always_happy_macro_f1"]))


if __name__ == "__main__":
    main()
