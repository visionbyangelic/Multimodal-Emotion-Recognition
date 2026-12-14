# EmotiWave v2b follow-ups: two cheap checks, no new training

The verdict is already in and it does not move. Combined training
(MOSEI plus MELD) scored 0.3849 against the control's 0.3873 on
MOSEI test segments, mean paired gain -0.0024, NOT ACCEPTED on all
three checks. That acceptance test was defined at segment level
before the runs, so it stands exactly as recorded.

The diagnosis then showed the control checkpoints score 0.6380
when their segment predictions are averaged back to whole videos,
essentially v1's 0.6400. The v1 gap was the scoring unit. That
leaves two questions that cost no training to answer, and I am
stating them here before any numbers exist.

## Follow-up 1: combined checkpoints at video level (exploratory)

Question: does adding MELD help when the scoring unit is the
video, even though it did not help at segment level?

I aggregate the three combined checkpoints with exactly the
protocol the control aggregation used: segment-level reproduction
first as a sanity check (it must match the recorded 0.3808,
0.3812 and 0.3928 for seeds 42, 7 and 123), mean probability per
video, thresholds tuned on aggregated MOSEI validation videos,
any-positive video labels, bootstrap intervals, per-class F1.
The control aggregation runs again in the same session so the
paired comparison is same-session, and I report the paired
video-level gains, combined minus control, per seed and as a
mean.

This is exploratory and post-hoc. I chose to look at video level
after seeing the segment-level verdict and the control
aggregation, so whatever it shows, it cannot overturn NOT
ACCEPTED. If combined wins at video level, that is a hypothesis
for a future pre-registered run, not a result I get to claim now.
If it loses there too, the MELD story is simply closed.

## Follow-up 2: SAMSEMO zero-shot check

Question: does a model trained on MOSEI (or MOSEI plus MELD)
recognise emotion in SAMSEMO scenes it has never seen, under
SAMSEMO's own five-class scheme?

All six checkpoints, control and combined at seeds 42, 7 and
123, evaluated on the whole 3,898-scene English single-person
subset. The shipped paper splits are never used; zero-shot means
the whole subset is the test set. Thresholds come from MOSEI
validation only, per checkpoint, taken from the recorded result
files. Nothing is tuned on SAMSEMO. Anger+ is Anger or Disgust,
each at its own threshold. Fear is dropped because SAMSEMO drops
it. Neutral is predicted when no emotion fires. Thin classes are
flagged in the output, never quietly dropped. I report per-seed
and mean macro-F1 over the five classes, per-class F1 and
supports, for control and combined separately.

Known mismatches, recorded in the output rather than hidden: the
pickle has no text lengths, so text is averaged over all 50 rows
including pad-token states, while training masked by text_len.
Vision in the pickle is already normalised float, so it is not
normalised again. Audio is raw mel power in both, and the
spectrogram and image lengths exist in both, so those paths
match exactly.

SAMSEMO is evaluation only. Its licence is non-commercial, the
English Fear support is tiny, and nothing here trains on it. The
pickle is loaded through a restricted unpickler, numpy and torch
rebuild helpers only, never a plain pickle load. The file is
hash-verified against the recorded SHA-256 before use.
