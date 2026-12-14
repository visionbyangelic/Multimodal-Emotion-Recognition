# EmotiWave v2b diagnosis: why is the control at 0.3873?

The control run (MOSEI native features only) scored a mean MOSEI
test macro-F1 of 0.3873 over seeds 42, 7 and 123, and adding MELD
did not help (0.3849, NOT ACCEPTED). The MELD question is answered.
The open question is the control itself: 0.3873 sits far below the
v1 flagship's 0.6400. That comparison is indicative only, because
v1 scored 361 whole videos with pooled .csd features and v2b scores
1,709 short segments with native features. Even so, a gap that
large needs explaining before I train anything else. Happy carries
the score at about 0.77 per-class F1 while the other five emotions
sit between 0.22 and 0.41, and validation plateaued around 0.42 to
0.43 with best epochs between 6 and 12.

I am not searching for a better model here. Each probe below
changes exactly one thing from the control configuration and
answers one stated question, written down before the results exist
so the explanation cannot be fitted afterwards. Every probe keeps
the control protocol: MOSEI train, validation and test segments,
thresholds tuned on MOSEI validation only, best checkpoint by
validation macro-F1, evaluation from the saved checkpoint.

## The probes

1. **text_only** (seeds 42, 7, 123). Does the text path alone
   match or beat the full model at 0.3873? The text token is a
   masked mean of mBERT rows, the strongest pretrained signal in
   the native features. If text alone matches the full model, the
   fusion or the two weak modalities are hurting, and the problem
   is how audio and vision join, not the data.
2. **audio_only** and **vision_only** (seeds 42, 7, 123 each). Do
   the from-scratch CNNs carry any signal above the always-Happy
   floor of 0.1273 on the same test segments? If one of them sits
   at the floor, that modality is noise in this setup and the
   fusion has been spending capacity ignoring it.
3. **full_inverse** (seed 42). Did sqrt pos_weighting cost the
   rare classes? This is the full model with v1-style full inverse
   weighting (neg/pos) instead of sqrt(neg/pos). If the rare
   emotions jump, the tempered weighting was the mistake.
4. **full_lr3e4** (seed 42). Is the early plateau an optimisation
   problem? The full model at lr 3e-4 instead of 1e-4. Best epochs
   of 6 to 12 at the lower rate could mean the CNNs never got
   going, or could mean there is nothing more to fit. A higher
   rate separates those two stories.
5. **full_nomoddrop** (seed 42). Is modality dropout hurting when
   two modalities are weak? Dropout at p = 0.3 regularly removes
   the text token, the one strong signal, and asks the model to
   classify from audio and vision alone. That was reasonable in v1
   where every modality was pretrained. Here it may be teaching
   the fusion to distrust its best input.
6. **Video-level aggregation** (no training). How much of the v1
   gap is the scoring unit? I take the three existing control
   checkpoints, average their segment probabilities per video,
   tune thresholds on aggregated validation videos, and score the
   aggregated test videos against any-positive-per-video labels.
   The segment-level score is reproduced from the same
   probabilities as a sanity check. If video-level scoring closes
   much of the gap to 0.6400, the segment task itself is a large
   part of the story and the native model is less broken than the
   headline suggests.

Single-seed probes are read against the control seed 42 result
(0.3940) and against the control seed spread (0.3819 to 0.3940):
a difference inside that spread is not evidence of anything.

## What I already checked before running these

- Label order is Happy, Sad, Anger, Surprise, Disgust, Fear in the
  extraction code, the manifest builder, the meta files and
  labels.py. The test meta labels match the manifest segment
  labels exactly.
- Train, validation and test videos are disjoint in the manifest,
  and every test segment's group_id belongs to a test video.
- A spot check of test transcripts against their labels shows
  coherent, correctly aligned text. The labels often look weak
  next to the words, which is expected for MOSEI segment labels:
  the emotion is in the delivery as much as the words, and short
  segments carry noisy labels. Nothing looks shifted or scrambled.
- Published CMU-MOSEI emotion F1 numbers around 0.71 to 0.77 are
  weighted F1, averaged over the positive and negative class of
  each emotion with support weights. For a rare emotion like Fear
  that metric is dominated by the negative class: an
  always-negative predictor already scores about 0.85 weighted F1
  on Fear in my test segments. My macro-F1 is the positive-class
  F1 averaged over the six emotions, a much harsher number. The
  literature headline is not a target my 0.3873 can be compared
  against.
