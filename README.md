# EmotiWave: multimodal emotion recognition

EmotiWave reads three signals from a video clip, the words, the
voice, and the face, and predicts which of six emotions are present:
Happy, Sad, Anger, Surprise, Disgust, and Fear. It is multi-label,
so a clip can carry more than one emotion at once. The main dataset
is CMU-MOSEI (Zadeh et al. 2018), opinion videos labelled per
segment. The long-term direction is a live platform where the model
reads text, voice calls, and video calls; this repository is the
research behind it.

## Why there are four version folders

Each folder is one completed stage of the project, kept as it was.
Nothing was overwritten, because the honest record of what I tried,
what worked, and what did not is part of the result. Read in order,
they tell one story: a broken first build, a careful rebuild, then
two controlled attempts to beat it that did not meet the bar I set
in advance.

| folder | question it asked | headline result | verdict |
|--------|-------------------|-----------------|---------|
| `v0/` | Can I build this at all? | test macro-F1 0.0808, below the always-Happy baseline of 0.1262 | Broken. An audit found data leakage in the splits, a NaN-poisoned test path, and results reported from the wrong checkpoint. Kept as the record of where this started. |
| `v1/` | What does a careful rebuild score? | test macro-F1 **0.6400** (mean of three seeds, 361 whole videos) | The flagship. Video-grouped splits, pooled pre-extracted features, modality dropout, thresholds tuned on validation only. |
| `v2a/` | Does temporal attention beat mean pooling? | corrected mean 0.6390, paired gain -0.0010 against v1 | Not accepted. The fancier architecture did not help. |
| `v2b/` | Does more training data help? | control 0.3873 vs combined 0.3849 on test segments, paired gain -0.0024 | Not accepted. Adding MELD did not meet the bar. Features were rebuilt from raw media, and a diagnosis showed the low segment score is mostly the scoring unit: aggregated to whole videos, the control scores 0.6380, close to v1 on an indicative comparison. |

Macro-F1 here is the per-emotion F1 averaged over the six emotions,
each counting equally. It is a harsher number than the weighted F1
in most published MOSEI headlines, and the two are not comparable.
Each version folder explains its own protocol, numbers, and
limitations in its README and results files.

## What it is now

v1 remains the flagship score. v2b is the model built from features
I extracted myself, with its failure modes measured: text carries
most of the signal, audio and vision carry real signal on their
own, and neither the architecture lever nor the data lever, as I
pulled them, met the improvement bar. A zero-shot check on a third
dataset, SAMSEMO, was prepared and parked without results; that is
stated plainly in `v2b/`, not hidden.

Datasets, extracted features, and checkpoints are not in this repo;
they are held privately. MELD is GPL-3.0 and MOSEI has its own
terms, so this is research use, and a product model would need a
licence review first.

## Where to start reading

Start with `v1/README.md` for the flagship, then
`v2b/results/v2b_results.md` for the most recent experiment, its
diagnosis, and its limitations. `v0/` is there for anyone who wants
to see what the audit found and why the rebuild was necessary.
