"""v1 label tests — numpy only, runnable on this VM.

Covers the P0 fix: present iff intensity > 0, SDK order, and the
all-zero census v0 never computed.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from emotiwave.labels import EMOTIONS, binarise, extract_emotion_intensities, label_census


def test_binarise_rule():
    assert binarise(np.array([0.0, 0.33, 1.3333, 3.0])).tolist() == [0.0, 1.0, 1.0, 1.0]
    # The v0 bug, as a regression test: raw intensities must NEVER
    # reach the loss. Binarised targets are only 0/1.
    assert set(np.unique(binarise(np.array([0.0, 0.6667, 1.3333, 2.0])))) <= {0.0, 1.0}


def test_sdk_order():
    assert EMOTIONS == ["Happy", "Sad", "Anger", "Surprise", "Disgust", "Fear"]
    sdk = np.array([0.5, 1.0, 0.0, 0.0, 0.0, 0.0, 2.0])  # sentiment .5, Happy 1, Fear 2
    out = extract_emotion_intensities(sdk)
    assert out.tolist() == [1.0, 0.0, 0.0, 0.0, 0.0, 2.0]


def test_all_zero_segments_are_counted_not_happy():
    y = np.array([[0, 0, 0, 0, 0, 0], [1, 0, 0, 0, 0, 0], [1, 1, 0, 0, 0, 0]],
                 dtype=np.float32)
    census = label_census(y)
    assert census["all_zero_segments"] == 1
    assert census["multi_label_active_segments"] == 1
    assert census["positives"]["Happy"] == 2


if __name__ == "__main__":
    test_binarise_rule()
    test_sdk_order()
    test_all_zero_segments_are_counted_not_happy()
    print("test_labels: PASS")
