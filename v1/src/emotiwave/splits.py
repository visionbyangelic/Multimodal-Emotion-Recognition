"""One shared split for v1.

v0 defects (audit NB1 §3.8, audit NB2 §6.8–6.10): random unstratified
splits, no speaker/video grouping, `pos_weight` computed on all data
pre-split (mild leakage), and split order varying run to run because
a set was iterated. v1:

- groups by speaker if a video->speaker mapping is supplied, else by
  video id (prepare_data.py prints which one it achieved; the README
  never claims speaker-independence without the mapping);
- stratifies approximately for multi-label data (greedy iterative
  stratification on the label powerset, implemented in numpy so it
  runs without sklearn);
- uses sorted ids and a fixed seed, so the split is reproducible;
- computes pos_weight on the TRAIN split only.
"""

import numpy as np

SPLIT_SEED = 42


def grouped_split(groups, labels, ratios=(0.8, 0.1, 0.1), seed=SPLIT_SEED):
    """Split sample indices by group (speaker or video id).

    Groups never straddle a split boundary. Within groups, assignment
    is greedy: groups are dealt largest-first to the split furthest
    below its target share of multi-label positives, which gives an
    approximately stratified multi-label split without sklearn.
    Returns (train_idx, val_idx, test_idx) as sorted numpy arrays.
    """
    rng = np.random.default_rng(seed)
    labels = np.asarray(labels, dtype=np.float32)
    unique_groups = sorted(set(groups))
    # Largest groups first (stable order inside equal sizes).
    group_items = []
    for g in unique_groups:
        idx = np.where(np.asarray(groups) == g)[0]
        group_items.append((g, idx))
    group_items.sort(key=lambda t: (-len(t[1]), t[0]))
    targets = np.array(ratios, dtype=float)
    targets = targets / targets.sum()
    assigned = [[] for _ in range(3)]
    assigned_pos = np.zeros((3, labels.shape[1]))
    total_pos = labels.sum(axis=0).astype(float)
    for _, idx in group_items:
        # Score each split by how far below its target share of
        # positives it is; deal the group to the neediest split,
        # with a small random tie-break so the split is not purely
        # deterministic in group order.
        shares = np.where(
            total_pos > 0, assigned_pos / np.maximum(total_pos, 1), 0.0
        )
        deficit = targets[:, None] - shares
        score = deficit.mean(axis=1) + rng.normal(0, 1e-6, size=3)
        chosen = int(np.argmax(score))
        assigned[chosen].extend(idx.tolist())
        assigned_pos[chosen] += labels[idx].sum(axis=0)
    return tuple(np.array(sorted(a), dtype=int) for a in assigned)


def train_pos_weights(train_labels):
    """Inverse-frequency pos_weight from the TRAIN split only.

    v0 computed these on all 3,292 samples pre-split. Returns a
    float32 array of length 6, in EMOTIONS order.
    """
    y = np.asarray(train_labels, dtype=np.float32)
    pos = y.sum(axis=0)
    neg = y.shape[0] - pos
    with np.errstate(divide="ignore", invalid="ignore"):
        weights = np.where(pos > 0, neg / np.maximum(pos, 1), 1.0)
    return weights.astype(np.float32)
