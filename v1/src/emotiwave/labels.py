"""Label semantics for v1 — the single most important fix in the rebuild.

v0 defect (audit NB1 §4.1, audit NB2 §4, diagnosis §3): MOSEI labels
are continuous multi-label intensities in [0, 3]. NB1 collapsed them
with argmax + CrossEntropy (silently labelling all-zero segments
Happy); NB2 trained BCE on the raw intensities (loss went negative).
v1 uses ONE rule everywhere: present iff intensity > 0.

Order: the CMU SDK order is [sentiment, happy, sad, anger, surprise,
disgust, fear]. v0's README swapped Fear/Disgust (correction A5); the
code order was correct. v1 keeps SDK order and drops sentiment.
"""

import numpy as np

EMOTIONS = ["Happy", "Sad", "Anger", "Surprise", "Disgust", "Fear"]
# Indices of the six emotions in the SDK's 7-column label vector.
SDK_EMOTION_COLUMNS = [1, 2, 3, 4, 5, 6]


def binarise(intensities):
    """Present iff intensity > 0. Works on arrays of any shape."""
    return (np.asarray(intensities, dtype=np.float32) > 0).astype(np.float32)


def extract_emotion_intensities(sdk_labels):
    """Take the 6 emotion columns out of an SDK [sentiment, 6 emotions]
    label vector, in SDK order. Raises if the shape is wrong instead of
    silently slicing the wrong columns (v0 assumed the order)."""
    labels = np.asarray(sdk_labels, dtype=np.float32)
    if labels.shape[-1] != 7:
        raise ValueError(
            f"expected SDK labels with 7 columns, got shape {labels.shape}"
        )
    return labels[..., SDK_EMOTION_COLUMNS]


def label_census(binary_labels):
    """Count what the labels actually contain — the error budget v0
    never computed. Returns per-class positives, the all-zero count
    (neutral segments: valid all-negative examples, never Happy),
    and the multi-label-active count."""
    y = np.asarray(binary_labels)
    if y.ndim != 2 or y.shape[1] != len(EMOTIONS):
        raise ValueError(f"expected (n, 6) binary labels, got {y.shape}")
    positives = {e: int(y[:, i].sum()) for i, e in enumerate(EMOTIONS)}
    all_zero = int((y.sum(axis=1) == 0).sum())
    multi_active = int((y.sum(axis=1) > 1).sum())
    return {
        "n": int(y.shape[0]),
        "positives": positives,
        "all_zero_segments": all_zero,
        "multi_label_active_segments": multi_active,
    }
