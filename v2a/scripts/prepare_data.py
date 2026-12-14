"""Prepare the v1 dataset - answers Q1, Q2, Q3 before any training.

1. Fetch the .csd files (HF mirror reeha-parkar/cmu-mosei-comp-seq,
   or a local Kaggle download of id 6294994) and verify checksums.
2. Align the four streams, pool to T=50 with nanmean, sanitise at
   the source, and print the NaN audit (Q3: exact poisoned fraction).
3. Count the label census: per-class positives, all-zero segments,
   multi-label-active segments.
4. Build the ONE shared split (speaker-grouped if a video->speaker
   mapping is recoverable, else video-grouped - Q1, printed loudly)
   and save everything as a documented .npz + split JSON.

Usage: python scripts/prepare_data.py --data-dir data/raw --out data/processed
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np

from emotiwave.data import build_samples, load_csd
from emotiwave.labels import label_census
from emotiwave.splits import SPLIT_SEED, grouped_split, train_pos_weights

FILES = {
    "text": "CMU_MOSEI_TimestampedWordVectors.csd",
    "audio": "CMU_MOSEI_COVAREP.csd",
    "visual": "CMU_MOSEI_VisualFacet42.csd",
    "labels": "CMU_MOSEI_Labels.csd",
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--speaker-map", default=None,
                        help="optional JSON {video_id: speaker_id}; "
                             "without it the split is video-grouped, not speaker-grouped")
    args = parser.parse_args()

    streams = {}
    for name, fname in FILES.items():
        path = os.path.join(args.data_dir, fname)
        if not os.path.exists(path):
            raise FileNotFoundError(f"missing {name} file: {path}")
        print(f"loading {name}: {fname} ...")
        streams[name] = load_csd(path)

    samples, audit = build_samples(
        streams["text"], streams["audio"], streams["visual"], streams["labels"]
    )
    print(f"aligned intersection: {audit['n_common']} videos")
    print(f"ids dropped by the intersection: "
          f"{ {k: len(v) for k, v in audit['dropped_ids'].items()} }  (Q2)")
    print(f"NaN/inf counts per modality (nan, inf): {audit['nan_inf']}  (Q3)")
    # v2a empty-bin audit: bins that were entirely NaN before
    # sanitisation (empty chunks from clips shorter than 50 frames).
    # If <1% of bins are empty, the sequence model ships without a
    # valid-bin mask; if material, masks go into the .npz (see
    # v2a_design.md Lever 1). Total bins per modality: n_common * 50.
    total_bins = audit["n_common"] * 50
    print(f"empty bins (all-NaN before sanitisation) per modality "
          f"(count, fraction): "
          f"{ {k: (v, round(v / total_bins, 4)) for k, v in audit['empty_bins'].items()} }  (v2a)")

    labels = np.stack([s["label"] for s in samples])
    print("label census:", json.dumps(label_census(labels)))

    if args.speaker_map:
        with open(args.speaker_map) as f:
            speaker_of = json.load(f)
        groups = [speaker_of.get(s["video_id"], s["video_id"]) for s in samples]
        group_by = "speaker"
    else:
        groups = [s["video_id"] for s in samples]
        group_by = "video"
        print("WARNING: no speaker map supplied - split is VIDEO-grouped, "
              "not speaker-grouped. Do not claim speaker-independence. (Q1)")

    train_idx, val_idx, test_idx = grouped_split(groups, labels, seed=SPLIT_SEED)
    pos_weights = train_pos_weights(labels[train_idx])
    print(f"split ({group_by}-grouped, seed {SPLIT_SEED}): "
          f"train {len(train_idx)} / val {len(val_idx)} / test {len(test_idx)}")
    print(f"pos_weights (train only): {pos_weights}")

    os.makedirs(args.out, exist_ok=True)
    np.savez_compressed(
        os.path.join(args.out, "mosei_v1.npz"),
        **{f"text_{i}": s["text"] for i, s in enumerate(samples)},
        **{f"audio_{i}": s["audio"] for i, s in enumerate(samples)},
        **{f"visual_{i}": s["visual"] for i, s in enumerate(samples)},
        labels=labels,
        video_ids=np.array([s["video_id"] for s in samples]),
    )
    with open(os.path.join(args.out, "split.json"), "w") as f:
        json.dump(
            {"group_by": group_by, "seed": SPLIT_SEED,
             "train": train_idx.tolist(), "val": val_idx.tolist(),
             "test": test_idx.tolist(),
             "pos_weights": pos_weights.tolist(),
             "nan_audit": audit["nan_inf"],
             "label_census": label_census(labels)},
            f, indent=2,
        )
    print(f"saved processed data + split to {args.out}")


if __name__ == "__main__":
    main()
