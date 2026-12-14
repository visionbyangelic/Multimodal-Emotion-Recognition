# EmotiWave v2b: does more training data help?

v2a showed a fancier architecture did not beat v1. So v2b asks the
other question: is the data the limit? I rebuilt the features from
the raw media instead of using pre-extracted pooled streams, then
trained the same simple fusion model two ways. The control trains on
MOSEI only. The combined run trains on MOSEI plus MELD, a second
emotion dataset of acted TV dialogue. Same model, same seeds, same
validation and test segments. The only difference is the training
data, so any difference in the result is the data.

Short answer: adding MELD did not help. On MOSEI test segments the
control scored **0.3873** mean macro-F1 and the combined run
**0.3849**, a mean paired gain of **-0.0024** against a bar of
+0.02 set before the runs. **Verdict: NOT ACCEPTED**, on all three
checks. Full tables are in `results/v2b_results.md`.

That 0.3873 looks alarming next to v1's 0.6400, so read this before
judging it. v1 scored whole videos. v2b scores short segments, a
few seconds each, with noisy labels. When I averaged the same
control model's segment predictions back up to whole videos, it
scored **0.6380**, close to v1's reported number on an indicative
comparison that is not like-for-like. The scoring unit explains
much of the apparent gap; equivalence to v1 is not established. The
diagnosis is written up in the results file and `docs/DIAGNOSIS.md`.

## The features, in plain terms

For each clip I extracted three things myself:

- Text: the transcript run through multilingual BERT
  (bert-base-multilingual-uncased), up to 50 tokens, averaged over
  the real tokens only. Padding rows are masked out, because the
  model was run on padded sequences and those rows are not zeros.
- Audio: a mel spectrogram, which is a picture of how the sound's
  energy sits across frequencies over time. I stored raw mel power
  in one-second slots, up to 32, and the model takes log1p of it
  because raw power is heavy tailed. A small CNN, shared across
  slots, turns each slot into a vector; slots past the clip's length
  are masked out of the average.
- Vision: face crops found with MTCNN, up to 16 frames per clip,
  48 by 48 pixels. A small CNN, shared across crops, turns each crop
  into a vector; frames with no face contribute nothing. A clip with
  no usable face gets a zero vision token, and the model can tell
  "no face" apart from the other modalities.

Each modality becomes one token, plus a [CLS] token, and a
four-layer Transformer compares the four. That is the v1 fusion
shape kept on purpose: v2b changes the data, not the architecture.
Modality dropout during training (randomly hiding a whole modality
with probability 0.3, at least one always surviving) matches v1.
Class weighting is the square root of the usual inverse-frequency
weight, the same rule for both runs, because full inverse weighting
would overcorrect once MELD's many neutral rows inflate the negative
counts. Thresholds are tuned per emotion on MOSEI validation only,
for both runs, so selection never rewards fitting MELD at MOSEI's
expense. The config files in `configs/` are authoritative: the model
is built from the YAML values.

Neutral examples, rows with no emotion present, are kept in training
from both datasets. They teach the model when not to fire, which
matters for the live platform this is heading toward. The cost is
real: neutral is about a quarter of the combined training set, and
MELD is acted dialogue while MOSEI is opinion monologue, so the join
could hurt as well as help. That was the hypothesis under test, not
a detail to tune away.

## The data, honestly

MOSEI is CMU-MOSEI (Zadeh et al. 2018). For v1 I used pre-extracted
features from an unofficial Hugging Face mirror. For v2b I
re-acquired the original videos and cut them into the labelled
segments myself. Not every video could be recovered: the surviving
segments are train 8,260, validation 1,356, test 1,709, and 24.5% of
the test segments were lost with their videos. I state that wherever
the test number appears, because a test set missing a quarter of its
segments is not the full MOSEI test set, and the missing videos are
unlikely to be missing at random.

MELD is the Multimodal EmotionLines Dataset, distributed under
GPL-3.0; I use it for research and attribute it here. Surviving
utterances are train 9,988, dev 1,108, test 2,610. Two clips were
missing or corrupt in the official tarball (one train, one dev) and
were excluded, not fabricated. MELD labels are single-label, mapped
onto the same six emotions, with neutral becoming an all-zero row.
MELD dev was not used for selection or thresholds. MELD test is
reported as a secondary check only: the combined model scores 0.2938
there against the control's 0.1588, so MELD was learned; it just did
not transfer to MOSEI.

Datasets, extracted features and checkpoints are not in this repo.
They are held privately on Kaggle. The notebooks here are the run
records with outputs stripped; the result JSONs in `results/` are
the numbers.

## Layout

```
v2b/
  README.md                  this file
  requirements.txt           training requirements
  configs/                   control, combined, diagnosis probes
  src/emotiwave_v2b/         loader, model, metrics, training
  scripts/                   train, evaluate, compare, aggregate, probes
  tests/                     seeding, masking, modalities, unpickler
  notebooks/                 extraction, training, diagnosis, follow-ups
  docs/
    DESIGN.md                decisions made before the runs
    DIAGNOSIS.md             probe questions, stated before results
    FOLLOWUPS.md             the two cheap checks, stated before results
  results/
    v2b_results.md           verdict, diagnosis, follow-up, limitations
    training/                verdict.json and per-seed result JSONs
    diagnosis/               probe JSONs and video aggregation
    followups/               video aggregation, control and combined
```

## Parked: SAMSEMO

A zero-shot check on SAMSEMO was prepared (thresholds from MOSEI
validation only, nothing tuned on SAMSEMO) and attempted twice. Both
attempts failed on plumbing before producing numbers, once on a
restricted-loader allowlist and once on a missing output folder. I
parked it on 14 Dec 2026 rather than keep feeding it nights. The
code is here (`scripts/evaluate_samsemo.py`), the design is in
`docs/FOLLOWUPS.md`, and there are no SAMSEMO results to report. I
would rather say that plainly than leave a silent gap.

## Limitations

- The MOSEI test segments are the surviving 1,709, with 24.5%
  attrition from lost videos. Comparisons to v1's 361 whole videos
  are indicative, never paired.
- Segment labels are noisy. A short segment can carry a Sad label
  while sounding flat; the emotion often sits in the delivery.
- Three seeds, validation used for both checkpoint selection and
  threshold tuning, as in v1.
- The audio and vision CNNs train from scratch on about eight
  thousand clips. They carry real signal (see the diagnosis) but
  they are not pretrained encoders.
- Commercial use would need a licence review of both datasets
  before shipping a product model. This is research use.
