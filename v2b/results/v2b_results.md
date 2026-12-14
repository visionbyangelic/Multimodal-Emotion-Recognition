# EmotiWave v2b results: adding MELD did not meet the bar

Two findings, in the order they matter. First, adding MELD to
training did not improve MOSEI emotion recognition by the bar I set
in advance. Second, the control model that looked broken next to v1
scores close to v1 when its segment predictions are aggregated to
whole videos, on an indicative comparison that is not like-for-like.
The scoring unit explains much of the apparent gap; equivalence to
v1 is not established.

## The acceptance test (segment level, defined before the runs)

MOSEI test, 1,709 surviving segments. Macro-F1 is the per-emotion F1
averaged over the six emotions with each emotion counting equally.
Best checkpoint only, thresholds tuned on MOSEI validation only for
both runs. Always-Happy baseline on the same segments: 0.1273.

| seed | control (MOSEI only) | combined (MOSEI + MELD) | paired gain |
|------|----------------------|-------------------------|-------------|
| 42   | 0.3940               | 0.3808                  | -0.0133     |
| 7    | 0.3819               | 0.3812                  | -0.0007     |
| 123  | 0.3860               | 0.3928                  | +0.0068     |
| mean | **0.3873**           | **0.3849**              | **-0.0024** |

Means and paired gains are computed from full-precision values and
rounded for display, so a displayed gain can differ by 0.0001 from
the difference of the displayed scores.

Acceptance, fixed before the runs:

1. Mean paired gain at least +0.02: **-0.0024, FAIL.**
2. No seed worse than -0.005: worst seed **-0.0133, FAIL.**
3. No emotion's mean per-class F1 down more than 0.03: Disgust
   **-0.0305, FAIL.** The other changes were
   Happy -0.0021, Sad -0.0040, Anger +0.0255, Surprise +0.0022,
   Fear -0.0057.

**Verdict: NOT ACCEPTED.** A mean gain between 0 and +0.02 would
have been "no meaningful improvement", not a win. This is below
that. I do not re-run seeds hoping for a better draw, and the bar
does not move after the numbers exist.

MELD itself was learned. On MELD test (2,610 utterances, secondary
check only, same six-emotion positive-class macro-F1, thresholds
from MOSEI validation as in the main test, MELD test never used for
training, selection or thresholds), combined scored 0.2938 mean
against control 0.1588. MELD labels map onto the six emotions with
neutral as an all-zero row. Combined training clearly improves MELD
test performance; it did not deliver the required improvement on
MOSEI segments. MELD
is acted TV dialogue and MOSEI is opinion monologue, and about a
quarter of the combined training set is neutral rows. Either could
explain the non-transfer; this experiment cannot separate them, and
I will not pretend it can.

Per-seed JSONs, thresholds, per-class tables and bootstrap intervals
are in `training/`, with the machine-readable verdict in
`training/verdict.json`.

## Why the control looked broken, and why it was not

Control at 0.3873 sits far below v1's 0.6400. That comparison was
always indicative only: v1 scored 361 whole videos with pooled
pre-extracted features, v2b scores 1,709 short segments with native
features, and 24.5% of the test segments were lost with their
videos. Still, a gap that large needed explaining before I trained
anything else, so I ran a diagnosis where each probe changed exactly
one thing and answered one question stated in advance
(`../docs/DIAGNOSIS.md`). Segment-level results, same test segments:

| probe | mean macro-F1 | reading |
|-------|---------------|---------|
| control (full model) | 0.3873 | the reference |
| text only | 0.3761 | text carries most of the signal |
| audio only | 0.3162 | real signal, well above the 0.1273 floor |
| vision only | 0.3090 | real signal, well above the floor |
| full, inverse weighting (seed 42) | 0.3873 | inside control spread; weighting was not the cost |
| full, lr 3e-4, three times the default rate (seed 42) | 0.3700 | worse; raising the rate did not help this seed |
| full, no modality dropout (seed 42) | 0.3948 | a tie with control seed 42 (0.3940) |

Single-seed probes are read against control seed 42 and the control
seed spread (0.3819 to 0.3940); differences inside that spread are
not evidence. Fusion scores a little above text alone, each
modality carries predictive signal on its own, and none of the
tested protocol alternatives identified a clear explanation for the
gap. Single-seed probes cannot rule protocol choices out in
general.

The scoring unit explains much of it. The aggregation takes the
arithmetic mean of a video's segment probabilities, labels a video
positive for an emotion when at least one surviving segment is
positive, excludes videos with no surviving segments, and tunes
per-emotion thresholds on aggregated validation videos. Scoring the
276 surviving test videos that way gives **0.6380** mean (seeds
0.6263 / 0.6415 / 0.6460), close to v1's reported 0.6400. The
segment-level score reproduced from the same probabilities is
0.3873. Short segments carry noisy labels; a whole video averages
that noise down, and any-positive labels also raise prevalence as
segments aggregate, which is part of what the higher number
reflects. The comparison is indicative, not like-for-like: 276
surviving videos and any-positive labels are not v1's 361 videos
and video labels, and the surviving videos are subject to
selection bias from the lost quarter of the test segments. The
diagnostic score being close to v1's supports the scoring unit as
the main explanation for the apparent gap. It does not establish
equivalent performance.

One calibration note. The widely quoted CMU-MOSEI emotion F1
numbers around 0.71 to 0.77 that I checked are weighted F1,
dominated by the negative class for rare emotions. On these same
1,709 test segments an always-negative predictor already scores
about 0.85 weighted F1 on Fear, where weighted F1 averages the
positive and negative class F1 by support. My macro-F1 is the
positive-class F1 averaged over six emotions, a much harsher number,
and it is not comparable to those headlines.

Probe JSONs and the aggregation output are in `diagnosis/`.

## Exploratory follow-up: combined at video level

After the verdict and the diagnosis, I aggregated the combined
checkpoints at video level with exactly the control protocol. This
was chosen after seeing the segment verdict, so it is exploratory
and cannot overturn NOT ACCEPTED. Combined video-level mean is
**0.6423** against control **0.6380**, paired gains +0.0038 /
+0.0057 / +0.0037, mean **+0.0044**. Positive on each seed, and far below the +0.02 bar for meaningful
improvement.
If MELD helps at video level, the effect is small; claiming it would
need a future run with the video-level test defined in advance.
Outputs are in `followups/`.

## SAMSEMO: parked, no results

A zero-shot SAMSEMO check was prepared and attempted twice; both
attempts failed on plumbing before producing numbers. I parked it on
14 Dec 2026. There are no SAMSEMO results in this folder and I make
no cross-dataset claim.

## Limitations, plainly

- 1,709 of 2,264 MOSEI test segments survived; 24.5% were lost
  with unrecoverable videos, and train and validation lost segments
  the same way. Missingness is probably not random, so results are
  measured on a selected surviving subset, not necessarily the
  original test distribution. Speaker overlap across splits cannot
  be checked; speaker IDs are not recoverable.
- Segment labels are noisy. Happy has the highest prevalence,
  which may contribute to its stronger per-class F1 (about 0.77 at
  segment level) relative to the rare emotions (0.22 to 0.41).
- Three seeds; validation used for checkpoint selection and
  threshold tuning; audio and vision CNNs trained from scratch.
- MELD is GPL-3.0 and MOSEI has its own terms. Research use here;
  a product model would need a licence review first.

## What I take from v2 as a whole

v2a: temporal attention over pooled features did not beat mean
pooling. v2b: this combined MOSEI and MELD training setup did not
meet the predefined improvement bar on the surviving MOSEI test
segments, and rebuilding features from raw media produced a
diagnostic video-level score close to v1's reported number, with
equivalence not established. The honest summary is that neither
the architecture lever nor the data lever, as I pulled them, met
the bar I set in advance; the small exploratory video-level gain
is a measured difference below that bar, not no effect and not a
win. The features are ones I extracted myself, and the failure
modes are measured instead of guessed. The live platform is the
direction this project was heading; product readiness, robustness
and licensing are separate questions this experiment does not
settle.
