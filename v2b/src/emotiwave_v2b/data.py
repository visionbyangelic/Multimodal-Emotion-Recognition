"""Loader for the v2b native features.

Feature contract (verified at extraction, 10-12 Dec 2026):
- text   float32 [n, 50, 768]    mBERT last hidden state. The model
  ran on padded sequences, so rows past text_len are pad-token hidden
  states, not zeros. They must be masked out by text_lens, never
  averaged in.
- audio  float32 [n, 32, 1, 128, 32]  raw mel power, not dB.
  Slots past spec_lens are zero padding and are masked out.
- vision uint8   [n, 16, 3, 48, 48]   raw face-crop pixels. At load
  I scale to [0, 1] and apply the same channel normalisation the
  SAMSEMO pickle uses, so training and the SAMSEMO check see vision
  in the same space. Crops past imgs_lens are masked out; a clip
  with imgs_len 0 has no usable face and gets a zero vision token.
- label_v1      [n, 6]  Happy/Sad/Anger/Surprise/Disgust/Fear.
- label_samsemo [n, 5]  Anger+/Happiness/Sadness/Surprise/Neutral.

The .npz files are several GB each. Loading one whole into RAM next
to the others is how the extraction session ran out of memory, so I
unpack each .npz once into a cache folder of .npy files and memory
map them. Only the batch being trained on is copied into RAM.
"""

import os
import zipfile

import numpy as np
import torch
from torch.utils.data import Dataset

from .labels import EMOTIONS

# Channel statistics measured from the SAMSEMO pickle vision tensor
# during the extraction comparison. Using the same numbers here is
# what makes the MOSEI/MELD crops and the SAMSEMO crops comparable.
VISION_MEAN = np.array([0.602, 0.466, 0.453], dtype=np.float32)
VISION_STD = np.array([0.176, 0.170, 0.167], dtype=np.float32)

EXPECTED_SHAPES = {
    "text": (50, 768),
    "audio": (32, 1, 128, 32),
    "vision": (16, 3, 48, 48),
    "label_v1": (6,),
    "label_samsemo": (5,),
}
LENGTH_KEYS = ["text_lens", "spec_lens", "imgs_lens"]


def _unpack_npz(npz_path, cache_dir):
    """Unpack an .npz into cache_dir/<stem>/*.npy once, then reuse."""
    stem = os.path.splitext(os.path.basename(npz_path))[0]
    out_dir = os.path.join(cache_dir, stem)
    marker = os.path.join(out_dir, ".complete")
    if not os.path.exists(marker):
        os.makedirs(out_dir, exist_ok=True)
        with zipfile.ZipFile(npz_path) as zf:
            zf.extractall(out_dir)
        with open(marker, "w") as f:
            f.write("unpacked from %s\n" % npz_path)
    return out_dir


def _check(name, arrays):
    n = arrays["label_v1"].shape[0]
    for key, tail in EXPECTED_SHAPES.items():
        shape = arrays[key].shape
        if shape[0] != n or tuple(shape[1:]) != tail:
            raise ValueError(
                "%s: %s has shape %s, expected (%d, %s)"
                % (name, key, shape, n, tail))
    if arrays["vision"].dtype != np.uint8:
        raise ValueError(
            "%s: vision dtype is %s, expected uint8 raw pixels. "
            "The pilot file stored float vision in [0, 1]; the final "
            "features store uint8. Convert before loading, do not "
            "silently reinterpret." % (name, arrays["vision"].dtype))
    for key in LENGTH_KEYS:
        lens = arrays[key]
        if lens.shape != (n,):
            raise ValueError("%s: %s has shape %s, expected (%d,)"
                             % (name, key, lens.shape, n))
    labels = arrays["label_v1"]
    if not np.isin(np.unique(labels), [0, 1]).all():
        raise ValueError("%s: label_v1 is not binary" % name)
    return n


class FeatureSplit(Dataset):
    """One split of native features, memory mapped from disk."""

    def __init__(self, npz_path, cache_dir, name=None):
        self.name = name or os.path.splitext(
            os.path.basename(npz_path))[0]
        folder = _unpack_npz(npz_path, cache_dir)
        self.arrays = {}
        for key in list(EXPECTED_SHAPES) + LENGTH_KEYS:
            self.arrays[key] = np.load(
                os.path.join(folder, key + ".npy"), mmap_mode="r")
        self.n = _check(self.name, self.arrays)
        # Identity columns, when the feature file carries them. The
        # diagnosis aggregation groups segments back into videos by
        # group_id; training itself never reads these.
        self._group_ids = None
        group_path = os.path.join(folder, "group_ids.npy")
        if os.path.exists(group_path):
            self._group_ids = np.load(group_path)
            if self._group_ids.shape != (self.n,):
                raise ValueError(
                    "%s: group_ids has shape %s, expected (%d,)"
                    % (self.name, self._group_ids.shape, self.n))

    def __len__(self):
        return self.n

    def labels(self):
        return np.asarray(self.arrays["label_v1"], dtype=np.float32)

    def group_ids(self):
        """Video id per segment, in dataset order."""
        if self._group_ids is None:
            raise ValueError(
                "%s: feature file has no group_ids" % self.name)
        return [str(g) for g in self._group_ids]

    def __getitem__(self, idx):
        a = self.arrays
        # Vision: uint8 pixels to normalised float, per channel.
        vision = np.asarray(a["vision"][idx], dtype=np.float32) / 255.0
        vision = (vision - VISION_MEAN[None, :, None, None]) \
            / VISION_STD[None, :, None, None]
        return {
            "text": torch.from_numpy(
                np.array(a["text"][idx], dtype=np.float32)),
            "audio": torch.from_numpy(
                np.array(a["audio"][idx], dtype=np.float32)),
            "vision": torch.from_numpy(np.ascontiguousarray(vision)),
            "text_len": int(a["text_lens"][idx]),
            "spec_len": int(a["spec_lens"][idx]),
            "imgs_len": int(a["imgs_lens"][idx]),
            "label": torch.from_numpy(
                np.array(a["label_v1"][idx], dtype=np.float32)),
        }


class ArraySplit(Dataset):
    """In-memory split with the same interface.

    Used for the SAMSEMO check, where the pickle already holds
    normalised float vision (so vision_already_normalised=True and
    the normalisation must not be applied a second time), and for
    smoke tests on small converted samples.
    """

    def __init__(self, arrays, name="arrays",
                 vision_already_normalised=False):
        self.name = name
        self.arrays = arrays
        self.vision_already_normalised = vision_already_normalised
        self.n = arrays["label_v1"].shape[0]

    def __len__(self):
        return self.n

    def labels(self):
        return np.asarray(self.arrays["label_v1"], dtype=np.float32)

    def __getitem__(self, idx):
        a = self.arrays
        vision = np.asarray(a["vision"][idx], dtype=np.float32)
        if not self.vision_already_normalised:
            vision = vision / 255.0
            vision = (vision - VISION_MEAN[None, :, None, None]) \
                / VISION_STD[None, :, None, None]
        return {
            "text": torch.from_numpy(
                np.array(a["text"][idx], dtype=np.float32)),
            "audio": torch.from_numpy(
                np.array(a["audio"][idx], dtype=np.float32)),
            "vision": torch.from_numpy(np.ascontiguousarray(vision)),
            "text_len": int(a["text_lens"][idx]),
            "spec_len": int(a["spec_lens"][idx]),
            "imgs_len": int(a["imgs_lens"][idx]),
            "label": torch.from_numpy(
                np.array(a["label_v1"][idx], dtype=np.float32)),
        }


def collate(batch):
    """Stack a list of examples into one batch dict."""
    out = {}
    for key in ["text", "audio", "vision", "label"]:
        out[key] = torch.stack([b[key] for b in batch])
    for key in ["text_len", "spec_len", "imgs_len"]:
        out[key] = torch.tensor([b[key] for b in batch], dtype=torch.long)
    return out


def census(labels):
    """Per-class positives and the all-zero count for a label matrix."""
    y = np.asarray(labels)
    return {
        "n": int(y.shape[0]),
        "positives": {e: int(y[:, i].sum())
                      for i, e in enumerate(EMOTIONS)},
        "all_zero": int((y.sum(axis=1) == 0).sum()),
        "multi_label": int((y.sum(axis=1) > 1).sum()),
    }


def pos_weights(label_matrices, mode="sqrt"):
    """BCE pos_weight from the training labels only.

    I use sqrt(neg / pos) per class, the same rule for both
    configurations. Full inverse weighting (neg / pos, as in v1)
    would give Disgust and Fear weights around 14 to 16 in the
    combined set, because MELD neutral rows and single-label rows
    inflate the negative count; that overcorrects and buys recall
    with precision. No weighting at all would let Happy dominate.
    The square root is the tempered middle, and the per-class
    thresholds tuned on validation absorb the remaining calibration
    shift. The choice is recorded here so it is not retuned after
    seeing results.
    """
    y = np.concatenate(label_matrices, axis=0)
    pos = y.sum(axis=0).astype(np.float64)
    neg = y.shape[0] - pos
    if (pos == 0).any():
        raise ValueError("a class has no positives in training labels")
    ratio = neg / pos
    if mode == "sqrt":
        weights = np.sqrt(ratio)
    elif mode == "inverse":
        weights = ratio
    elif mode == "none":
        weights = np.ones_like(ratio)
    else:
        raise ValueError("unknown pos_weight mode: %s" % mode)
    return weights.astype(np.float32)


def read_member(npz_path, key):
    """Read one small array (labels or lengths) straight from an .npz
    without unpacking the whole file. For exploration cells."""
    with np.load(npz_path) as z:
        return z[key]
