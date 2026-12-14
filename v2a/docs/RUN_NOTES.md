# v2a run notes

I keep these notes so the run can be reconstructed: what changed,
what had to pass before the results counted, and what went wrong on
the way.

## What changed from v1

Only the model. `SequenceTransformer` takes 50 pooled bins per
modality as tokens (151 with [CLS]), with modality-type embeddings
and position embeddings inside each modality. Dropped modalities are
masked out of attention through the drop mask. The v1 mean-pooled
model and the LSTM baseline are untouched in the shared code. Data,
split, seeds, thresholds and evaluation are v1's.

The data module gained an empty-bin audit: it counts pooled bins
that were entirely missing before cleaning. No mask is stored. The
audit exists to decide, with a number, whether empty bins are common
enough to need a per-bin mask. They were not (under 1% per modality).

## Run order and gates

1. Rebuild the processed data from the raw feature files and verify
   it against v1's record: 3,292 videos, split 2,561 / 370 / 361,
   label census and class weights matching. If any number differs,
   stop; the comparison to v1 would not hold.
2. Regression guard: run the v1 config through the modified shared
   code, seed 42. Pass if validation macro-F1 lands within ±0.01 of
   v1's 0.6666. This gate started as exact reproduction and was
   reformulated on 8 Dec 2026 after identical runs gave 0.6760 and
   0.6696; GPU training here is not fully deterministic, so exact
   reproduction is not attainable and a band is the honest check. One
   guard run only, never re-run hoping to land on a value.
3. Sequence tests must pass, including temporal sensitivity: if
   shuffling time does not change the output, the position
   embeddings are broken and no sequence result can be trusted.
4. Empty-bin audit decision, as above.
5. First-seed screen: seed 42 validation at least 0.6766 to
   continue, as a cost-saving heuristic. Missing it narrowly can be
   bypassed as an operational decision, recorded as one, with the
   verdict left to the full three-seed acceptance test. Seed 42 is
   never re-run to chase the screen.
6. Full runs at seeds 42, 7, 123 under the acceptance rule in
   `../results/v2a_results.md`.

## The seeding defect

The first committed run set the seed after building the model, so
starting weights were not seed-controlled. Inherited from v1's
training script. Fixed 11 Dec 2026: seed before construction, seed
again before the training loop, and `tests/test_seeding.py` proves
the contract. All three seeds were re-run with the fixed code. The
first run's numbers stay in `../results/historical_v4/`, labelled as
superseded, because deleting them would hide how the result was
reached.

## Config note

The YAML model section documents the values used (d_model 256,
8 heads, 4 layers, dropout 0.3) and they match the Python defaults,
but the scripts build the model from those defaults and do not read
the YAML model section. Recorded here and in the results file rather
than left for a reader to discover. v2b's config is authoritative.

## Compute

Kaggle GPU notebook, T4. The corrected re-run (notebook Version 5,
12 Dec 2026) took about 22 minutes for the guard, gates and three
seeds. Checkpoints and data are held privately on Kaggle, not in
this repo.
