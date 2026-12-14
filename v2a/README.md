# EmotiWave v2a: does letting the model see time help?

I built v1 by averaging each modality (text, audio, face) into one
summary vector per video, then letting a small Transformer compare
the three summaries. That threw away the order things happened in.
v2a asks one question: if the model instead sees 50 time steps from
each modality, 151 tokens in total, and can attend across time,
does emotion recognition get better?

Short answer: no, not by the bar I set before running it. The
corrected three-seed test macro-F1 is **0.6390 ± 0.0100**, against
v1's **0.6400 ± 0.0141** on the same 361 test videos. Macro-F1 here
means the F1 score for each of the six emotions, averaged with
every emotion counting equally, however rare it is. The always-Happy
baseline on the same test set is 0.1535. My acceptance rule, fixed
before the runs, needed a mean paired gain of at least +0.02 over
v1, no seed worse than -0.005, and no emotion down more than 0.03.
v2a scored a mean paired gain of -0.0010 and a worst seed of
-0.0248. **Verdict: NOT ACCEPTED.** Full tables and the run history
are in `results/v2a_results.md`.

## What I changed, and what I deliberately did not

Only the model changed. Same data, same video-grouped split
(train 2,561 / validation 370 / test 361 videos), same three seeds
(42, 7, 123), same best-checkpoint-only evaluation, same
per-emotion thresholds tuned on validation only. The new
`SequenceTransformer` takes 50 pooled bins per modality as tokens,
adds a modality-type embedding and a position embedding inside each
modality, and reads the answer off a [CLS] token. It has 5,434,118
parameters against 5,433,350 for the v1 mean-pooled model, a
difference of exactly 768, so this is not a bigger-model comparison.

Two kinds of masking are easy to confuse, so I will state them
plainly. The drop mask is a whole-modality switch used in the
missing-modality ablation and its tests: when a modality is dropped,
its 50 tokens are masked out of attention entirely, so they cannot
influence the answer at all. That is different from zero-padded
bins. A pooled bin that contained no frames becomes zeros after
cleaning, and there is no per-bin mask telling the model those bins
are empty. I audited how many bins were empty before deciding: under
1% in every modality, so I ran without a valid-bin mask and recorded
that choice. The drop mask answers "what if a whole sense is
missing"; it does nothing about empty bins inside a present sense.

One config honesty note. The YAML files document the model values
(d_model 256, 8 heads, 4 layers, dropout 0.3), and those values
match the Python defaults exactly, but the training and evaluation
scripts construct the model from the Python defaults and do not read
the YAML model section. The runs are consistent with the config as
written; the config is documentation for the model section, not the
source the code reads. In v2b I made the YAML authoritative.

## The seeding defect and the corrected re-run

The first committed run (notebook Version 4, mean 0.6342 ± 0.0063)
had a real defect: the seed was set after the model was built, so
the starting weights were never controlled by the seed. Re-running
"seed 42" would not have reproduced the same starting model. The
defect was inherited from v1's training script. I fixed it by
seeding before model construction, added `tests/test_seeding.py` to
prove the same seed now gives identical starting weights, and re-ran
all three seeds (notebook Version 5, 12 Dec 2026). The corrected
numbers at the top of this file are the result. The Version 4 numbers
are kept in `results/historical_v4/` as the historical record,
clearly labelled, and an earlier interactive run (0.6346 ± 0.0068)
is a third, separate set of numbers. I do not mix the three.

Before the sequence runs, a regression guard re-ran the v1 config
through the modified shared code. Its provenance matters, so here it
is. The guard was first meant to reproduce v1's seed-42 validation
macro-F1 of 0.6666 exactly. Identical guard runs on the same GPU
gave 0.6760 and 0.6696 instead, because training on the GPU is not
fully deterministic in this setup. On 8 Dec 2026 I reformulated the
guard as a band: one guard run, passing if it lands within ±0.01 of
0.6666, never re-run hoping to land on a value. The corrected
re-run's guard scored 0.670636, a difference of 0.004036, inside the
band. A real regression from the shared-code changes would move the
value by far more than 0.01, which is what the guard is for.

## Layout

```
v2a/
  README.md                  this file
  requirements.txt           pinned versions
  configs/
    config.yaml              v1 config, used for the regression guard
    config_v2a.yaml          sequence model config
  src/emotiwave/             shared v1 skeleton plus SequenceTransformer
  scripts/                   prepare, train, evaluate, report
  tests/                     including test_sequence.py, test_seeding.py
  notebooks/                 the Kaggle run notebook (outputs stripped)
  docs/                      run notes, data and compute
  results/
    v2a_results.md           corrected results and verdict
    historical_v4/           first committed run, superseded, kept labelled
```

Checkpoints and datasets are not in this repo. They are held
privately on Kaggle; the run notebook is
https://www.kaggle.com/code/nerdyalgorithm/emotiwave-v2a

## Data

CMU-MOSEI (Zadeh et al. 2018). Features are the pre-extracted
pooled streams v1 used: GloVe 300-d text, COVAREP 74-d audio, FACET
35-d visual, each pooled to 50 bins. My practical source was the
public Hugging Face mirror `reeha-parkar/cmu-mosei-comp-seq`, which
is an unofficial mirror, and I record it as such. The split is
video-grouped, not speaker-grouped, because speaker IDs are not
recoverable from the files I used, so I make no speaker-independence
claim.

## Limitations

- Three seeds is a small sample. The seed spread (0.6283 to 0.6481)
  is wider than the mean difference from v1, which is part of why
  the acceptance bar demanded +0.02 rather than any positive gain.
- Validation was used both to pick the best checkpoint and to tune
  thresholds, on the same 370 videos, as in v1.
- Empty pooled bins are zeros with no per-bin mask (audited under
  1% of bins, see above).
- The YAML model section documents values the scripts take from
  Python defaults (see above).
