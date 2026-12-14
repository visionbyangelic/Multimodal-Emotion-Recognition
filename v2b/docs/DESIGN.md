# EmotiWave v2b training design

I am testing whether more training data helps, not whether a new
architecture helps. The temporal model in v2a did not beat v1, so
v2b keeps the fusion simple and changes the data: MOSEI and MELD
under one native-feature contract. Everything below is decided
before the runs, so the result cannot be explained away afterwards
by choices made after seeing numbers.

## The two configurations

1. **Control**: MOSEI native features only (train 8,260 segments).
2. **Combined**: MOSEI train plus MELD train (8,260 + 9,988 =
   18,248 examples).

Both use the same model, the same three seeds (42, 7, 123), the
same MOSEI validation split (1,356 segments) for early stopping,
checkpoint selection and threshold tuning, and the same MOSEI test
split (1,709 segments) read once at the end. The only difference
between the two config files is the training sources and the class
weights that follow from them. Without the control, a win could be
the new features and a loss could be MELD, and I would not know
which. MELD dev is not used for selection or thresholds, because
selection must not reward fitting MELD at MOSEI's expense when the
acceptance test is on MOSEI. MELD test (2,610 utterances) is
reported as a secondary check only: a model that wins on MOSEI
test but collapses on MELD test is a domain artefact, and I will
say so if that happens.

## Architecture

I keep the v1 fusion shape: one token per modality plus a CLS
token, a four-layer Transformer encoder (d_model 256, 8 heads,
dropout 0.3) over those four tokens, and an MLP head with six
outputs. What changes is how each modality becomes its token,
because the native features have different shapes from the v1
features:

- **Text**: masked mean of the mBERT rows up to text_len, then a
  linear projection from 768 to 256. The mask matters: the model
  ran on padded sequences during extraction, so rows past the
  length are pad-token hidden states, not zeros. An unmasked mean
  would average padding into every short transcript.
- **Audio**: log1p of the raw mel power (raw power is heavy
  tailed and reaches thousands), a small shared CNN over each
  one-second spectrogram slot, a masked mean over slots up to
  spec_len, then a projection to 256.
- **Vision**: a small shared CNN over each 48x48 face crop, a
  masked mean over crops up to imgs_len, then a projection to
  256. Crops are scaled to [0, 1] and normalised with the channel
  statistics measured from the SAMSEMO pickle, so training and
  the later SAMSEMO check see vision in the same space. A clip
  with no usable face (imgs_len 0; face rates were 0.84 to 0.90
  on MOSEI and about 0.96 on MELD) gets a zero vision token. The
  learned modality embedding still marks it as the vision token,
  so the fusion can tell "no face" apart from the other
  modalities instead of guessing.

The CNNs use GroupNorm, not BatchNorm: padded slots and crops are
still pushed through the CNN before being masked out of the mean,
and BatchNorm would let those padding images contaminate the
batch statistics. GroupNorm normalises per image, so padding
cannot affect a real slot or crop. A test fills all padding with
large values and requires the logits to be unchanged.

Modality dropout stays at p = 0.3 during training, with at least
one modality always surviving, matching the v1 protocol. The
model has about 5.67 million parameters. I am not searching over
architectures: if this design is wrong, the control run shows it
on MOSEI alone and the comparison still answers the data question.

## Labels and neutral examples

The task stays the v1 six-class multi-label task (Happy, Sad,
Anger, Surprise, Disgust, Fear) so the numbers mean the same
thing as v1's. MOSEI rows are multi-label. MELD rows start
single-label and were mapped to the same six columns, with
neutral becoming an all-zero row (4,710 of the 9,989 MELD train
utterances before the one corrupt clip was excluded).

I keep all-zero examples in training, from both sources. They are
true negatives for all six emotions: they teach the model when
not to fire, which matters for the live platform this is heading
toward and for the SAMSEMO check, where Neutral is a real class.
Dropping them would inflate false positives everywhere. The cost
is real and I accept it knowingly: neutral rows are about a
quarter of the combined training set, and MELD is acted TV
dialogue while MOSEI is opinion monologue, so the join can hurt
as well as help. That is the hypothesis being tested, not a
detail to tune away. Every example carries equal weight; I do
not upweight MOSEI rows, because a source weighting chosen now
would be one more free knob between the two configurations.

## Class weighting

BCE with pos_weight = sqrt(neg / pos) per class, computed from
each configuration's own training labels, the same rule for both.
Full inverse weighting, as in v1, would give Disgust and Fear
weights around 14 to 16 in the combined set, because neutral and
single-label MELD rows inflate the negative count; that
overcorrects and buys recall with precision. No weighting would
let Happy dominate. The square root is the tempered middle, and
the per-class thresholds tuned on validation absorb the
remaining calibration shift. Targets are binarised, so the loss
is provably non-negative, and the training loop asserts it every
epoch.

## Protocol

- Seed set before the model is built, then again before the
  training loop. The v2a defect (seed set after construction, so
  starting weights were never seed-controlled) must not recur;
  tests/test_seeding.py checks the contract directly.
- AdamW, lr 1e-4, weight decay 0.01, batch 64, grad clip 1.0,
  ReduceLROnPlateau on validation macro-F1, at most 100 epochs,
  early stopping patience 15. The lr is higher than v1's 5e-5
  because the audio and vision CNNs train from scratch; both
  configurations use the same value.
- Best checkpoint by MOSEI validation macro-F1, saved to disk.
  Evaluation loads it from disk; there is no evaluation of
  in-memory weights.
- Per-class thresholds tuned on MOSEI validation only, for both
  configurations, then the test split is read once.
- Bootstrap intervals: 2,000 resamples of test rows, seed
  20261127, the same as v1.
- Always-Happy and always-negative baselines reported on the
  same 1,709 test segments next to every headline number.
- The config file is authoritative: the model is built from the
  YAML values, and a copy of the config is saved with each run.

## Acceptance, stated plainly

The verdict is combined vs control, paired by seed, on the 1,709
surviving MOSEI test segments. Better means all three:

- mean paired gain at least +0.02,
- no seed worse than -0.005,
- no emotion's mean per-class F1 down by more than 0.03.

A mean gain between 0 and +0.02 is no meaningful improvement,
not a win. The bar does not move after the numbers exist, and no
seed is re-run to chase a better draw.

I also report both means next to v1's flagship 0.6400, with this
caveat attached every time: v1 was scored on 361 videos with
pooled .csd features, v2b on 1,709 surviving segments (24.5% of
the test segments were lost with their videos) with native
features. Different test unit, different test set, different
features. That comparison is indicative only, never paired, and
it is not the acceptance test. The control run is the clean
comparison, because it shares the test segments, the features
and the protocol with the combined run.

## SAMSEMO zero-shot check (prepared, not run)

scripts/evaluate_samsemo.py is ready but does not run until the
control and combined results exist. Thresholds come from MOSEI
validation only; nothing is tuned on SAMSEMO. Anger+ is Anger or
Disgust, each at its own threshold; Fear is dropped because
SAMSEMO drops it; Neutral is predicted when no emotion fires.
The whole 3,898-scene subset is the test set and the shipped
paper splits are never used. Thin classes are flagged in the
output, never quietly dropped. One known mismatch is recorded
in the output: the pickle has no text lengths, so text is
averaged over all 50 rows including pad-token states, while
training masks by text_len.

## Compute estimate

Training is cheap next to extraction. The control has 130 batches
per epoch, the combined run 286. With mixed precision on a T4
and the features memory mapped, I estimate roughly 10 to 25
minutes per control seed and 20 to 45 minutes per combined seed
including evaluation, depending on where early stopping lands
(v1 best epochs were 19 to 38). Six runs: about 1.5 to 3.5 GPU
hours in total, plus a few minutes the first time to unpack the
feature files into the cache. These are estimates, not promises;
the first run gets timed live and the rest planned from that.
The weekly quota had 22:51 of 30 hours remaining after the
12 Dec runs, so the full set fits in one session if the quota
state is unchanged, with room to spare.
