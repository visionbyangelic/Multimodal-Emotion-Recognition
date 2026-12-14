"""Data loading and sanitisation for v1.

v0 defect (diagnosis §2): `sanitize_batch` was called on train and
validation batches only. The test/ablation path saw raw features, so
one NaN frame poisoned a whole sample's logits to NaN and the sample
was predicted all-zero. v1 sanitises AT THE SOURCE, once, so every
consumer sees clean data:

- temporal pooling uses nanmean (a single NaN frame must not poison
  a whole time bin);
- the dataset applies nan_to_num when a sample is loaded;
- NaN/inf counts are recorded per modality and per split and printed
  by prepare_data.py - the prevalence is on the record, not assumed.

Only numpy is imported at module level. h5py and torch are imported
lazily inside the functions that need them, so the pure helpers and
their tests run on a machine without torch (like this VM).
"""

import numpy as np

from .labels import binarise, extract_emotion_intensities

MODALITIES = ("text", "audio", "visual")


def count_nan_inf(array):
    """Return (n_nan, n_inf, n_total) for an array. Never silent."""
    a = np.asarray(array)
    return int(np.isnan(a).sum()), int(np.isinf(a).sum()), int(a.size)


def nanmean_pool(features, n_steps=50):
    """Pool a (time, dim) feature array to (n_steps, dim) with nanmean.

    v0 used np.mean: one NaN frame made the whole bin NaN. nanmean
    ignores the bad frame; a bin that is entirely NaN stays NaN and is
    caught by sanitise() below, with the count recorded.
    """
    feats = np.asarray(features, dtype=np.float32)
    if feats.ndim != 2:
        raise ValueError(f"expected (time, dim), got {feats.shape}")
    n_time = feats.shape[0]
    if n_time == 0:
        raise ValueError("empty feature sequence")
    # Split the time axis into n_steps near-equal bins.
    edges = np.linspace(0, n_time, n_steps + 1).astype(int)
    pooled = np.empty((n_steps, feats.shape[1]), dtype=np.float32)
    for i in range(n_steps):
        chunk = feats[edges[i]:edges[i + 1]]
        if chunk.shape[0] == 0:
            pooled[i] = np.nan
        else:
            with np.errstate(invalid="ignore"):
                pooled[i] = np.nanmean(chunk, axis=0)
    return pooled


def sanitise(array, name="features"):
    """Replace NaN/inf with 0.0 and return (cleaned, n_nan, n_inf).

    This is the single sanitisation point. It runs on every sample,
    in every split, in every evaluation path - there is no second
    code path that can forget it.
    """
    a = np.asarray(array, dtype=np.float32)
    n_nan, n_inf, _ = count_nan_inf(a)
    clean = np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0)
    if not np.isfinite(clean).all():
        raise ValueError(f"non-finite values survived sanitise() in {name}")
    return clean, n_nan, n_inf


def _csd_data_group(f):
    """Find the group holding per-video data in a .csd file.

    The skeleton assumed a top-level ``data`` group, but the real
    MOSEI .csd files nest it under the feature name, e.g.
    ``glove_vectors/data/<video_id>/features`` (roots: glove_vectors,
    COVAREP, FACET 4.2, All Labels). Kaggle data prep (27 Nov 2026)
    hit exactly this as KeyError "object 'data' doesn't exist".
    Accept both layouts: a top-level ``data`` group, or a single
    top-level group containing one.
    """
    if "data" in f:
        return f["data"]
    for key in f.keys():
        group = f[key]
        if hasattr(group, "keys") and "data" in group:
            return group["data"]
    raise KeyError("object 'data' doesn't exist (no top-level data group, and no top-level group contains one)")


def load_csd(path):
    """Load one .csd (HDF5) computational sequence file.

    Returns {video_id: array}. Importing h5py here (not at module
    level) keeps the rest of this module usable without it.
    """
    import h5py

    out = {}
    with h5py.File(path, "r") as f:
        data = _csd_data_group(f)
        for video_id in data.keys():
            group = data[video_id]
            # .csd layout: data/<video_id>/features (and /intervals).
            features = group["features"][()]
            out[video_id] = np.asarray(features, dtype=np.float32)
    return out


def build_samples(text, audio, visual, labels):
    """Align the four streams on their shared video ids (sorted, so the
    order is reproducible - v0 iterated a set, and split order varied
    run to run) and pool each modality to T=50 with nanmean.

    Returns (samples, audit) where samples is a list of dicts with
    sanitised, pooled arrays and a BINARISED label vector, and audit
    records ids dropped by the intersection plus NaN counts.
    """
    common = sorted(set(text) & set(audio) & set(visual) & set(labels))
    dropped = {
        "text_only": sorted(set(text) - set(common)),
        "audio_only": sorted(set(audio) - set(common)),
        "visual_only": sorted(set(visual) - set(common)),
        "labels_only": sorted(set(labels) - set(common)),
    }
    samples, audit_nan = [], {"text": [0, 0], "audio": [0, 0], "visual": [0, 0]}
    # v2a empty-bin audit: a pooled bin that is entirely NaN before
    # sanitisation came from an empty chunk (the clip had fewer frames
    # than 50 bins for that modality). It is sanitised to 0 and is
    # indistinguishable from a real zero feature - the sequence model
    # needs to know how many such bins exist before deciding whether
    # it needs a valid-bin mask. Counted here, printed by
    # prepare_data.py; no mask is stored unless the audit says the
    # fraction is material (>=1% of bins, see v2a_design.md Lever 1).
    empty_bins = {"text": 0, "audio": 0, "visual": 0}
    for vid in common:
        entry = {"video_id": vid}
        for name, store in (("text", text), ("audio", audio), ("visual", visual)):
            pooled = nanmean_pool(store[vid], n_steps=50)
            empty_bins[name] += int(np.isnan(pooled).all(axis=1).sum())
            clean, n_nan, n_inf = sanitise(pooled, f"{vid}/{name}")
            audit_nan[name][0] += n_nan
            audit_nan[name][1] += n_inf
            entry[name] = clean
        intensities = extract_emotion_intensities(labels[vid])
        # Labels are (time, 7) in the .csd files: average over time,
        # as v0 did, but counted and documented here (see V1_PLAN Q2).
        if intensities.ndim == 2:
            intensities = intensities.mean(axis=0)
        entry["label"] = binarise(intensities)
        entry["label_intensity"] = intensities.astype(np.float32)
        samples.append(entry)
    audit = {"n_common": len(common), "dropped_ids": dropped, "nan_inf": audit_nan,
             "empty_bins": empty_bins}
    return samples, audit
