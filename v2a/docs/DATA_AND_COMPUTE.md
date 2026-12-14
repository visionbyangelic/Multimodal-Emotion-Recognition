# Data and compute for v2a

## Data

CMU-MOSEI (Zadeh et al. 2018), the same pre-extracted pooled
features v1 used: GloVe 300-d text, COVAREP 74-d audio, FACET 35-d
visual, each pooled to 50 bins per video. My practical source was
the public Hugging Face mirror `reeha-parkar/cmu-mosei-comp-seq`.
That is an unofficial mirror and I record it as such; the original
distribution links were down. Labels are the six emotions (Happy,
Sad, Anger, Surprise, Disgust, Fear), present iff intensity > 0,
sentiment dropped.

The split is one shared video-grouped stratified split: train 2,561,
validation 370, test 361 videos. Speaker IDs are not recoverable
from the files I used, so the split is grouped by video, not by
speaker, and I make no speaker-independence claim. Class weights
come from the training split only. The processed data was rebuilt
for v2a and verified number for number against v1's record before
any training counted (Gate 0 in `RUN_NOTES.md`).

Datasets and checkpoints are held privately on Kaggle, not in this
repo.

## Compute

Training ran on a Kaggle GPU notebook (T4). The corrected three-seed
re-run, including the regression guard and gates, took about
22 minutes. The notebook in `../notebooks/` is the run record with
outputs stripped; the live notebook is
https://www.kaggle.com/code/nerdyalgorithm/emotiwave-v2a
