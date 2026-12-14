# EmotiWave v2a results: the sequence model did not beat v1

I wanted to know whether giving the model the order of events
helps. v1 averaged each modality over the whole video before the
Transformer saw it. v2a keeps 50 time bins per modality as separate
tokens. Everything else stayed the same on purpose: same data, same
split, same seeds, same evaluation. If the number moved, the model
change would be the reason.

It did not move. **Verdict: NOT ACCEPTED.**

## Corrected re-run (notebook Version 5, 12 Dec 2026)

These are the v2a numbers. Test set: 361 videos, the same test set
as v1. Best checkpoint only, thresholds tuned on validation only.

| seed | v2a test macro-F1 | v1 test macro-F1 | paired gain |
|------|-------------------|------------------|-------------|
| 42   | 0.6481            | 0.6251           | +0.0230     |
| 7    | 0.6405            | 0.6418           | -0.0013     |
| 123  | 0.6283            | 0.6531           | -0.0248     |
| mean | **0.6390 ± 0.0100** | **0.6400 ± 0.0141** | **-0.0010** |

The ± values are sample standard deviations over the three seeds,
not confidence intervals for the mean. The always-Happy baseline on
this test set is 0.1535.

Acceptance, fixed before the runs, paired by seed against v1:

1. Mean paired gain at least +0.02: **-0.0010, FAIL.** A gain
   between 0 and +0.02 would have counted as no meaningful
   improvement, not a win. This is below even that.
2. No seed worse than -0.005: worst seed **-0.0248, FAIL.**
3. No emotion's mean per-class F1 down more than 0.03: worst was
   Disgust at **-0.0169, PASS.**

One seed improved a lot, one was flat, one got worse by about the
same amount. That pattern says the sequence model is not reliably
better; it is differently variable. With three seeds I cannot claim
more than that, and I will not re-run seeds hoping for a better draw.

## Gates, and where they came from

The run had to pass checks before the sequence results counted.

- Gate 0, data rebuild: the processed data was rebuilt from the raw
  feature files and verified against v1's record (3,292 videos,
  split 2,561 / 370 / 361, label census and class weights matching).
  Passed.
- Gate 1, regression guard: the v1 config re-run through the
  modified shared code had to land near v1's seed-42 validation
  macro-F1 of 0.6666. Provenance: exact reproduction was the first
  version of this gate, and identical guard runs gave 0.6760 and
  0.6696 instead, because GPU training here is not fully
  deterministic. On 8 Dec 2026 I changed the gate to a band, one run
  only, within ±0.01 of 0.6666, never re-run to land on a value. The
  corrected re-run's guard scored 0.670636, difference 0.004036.
  Passed.
- Gate 2, tests: `test_sequence.py` (shapes, parameter count,
  temporal sensitivity, drop-mask behaviour) and the new
  `test_seeding.py` both passed.
- Gate 3, empty-bin audit: under 1% of pooled bins were empty in
  every modality, so I ran without a per-bin valid mask and recorded
  that. Empty bins enter as zeros. This is separate from the drop
  mask, which removes a whole modality from attention in the
  ablation and tests; the drop mask does nothing about empty bins
  inside a present modality.
- Gate 4, first-seed screen: seed 42 validation had to reach 0.6766
  to continue, as a cost-saving screen. The corrected re-run's seed
  42 validation was 0.6732, missing by 0.00338, inside the roughly
  ±0.005 run-to-run variation. I bypassed the screen and ran the
  other two seeds, judging by the full acceptance rule instead. That
  bypass was an operational decision, recorded as one, not a pass.
  The screen was a heuristic; the three-seed paired test is the real
  criterion, and it failed on its own terms.

## The seeding defect, stated plainly

The first committed run had the seed set after the model was built,
so starting weights were not seed-controlled. I found this by
checking the code path, fixed it by seeding before construction,
added a test that proves identical starting weights for the same
seed, and re-ran. The conclusion did not change, but the corrected
numbers are the ones that can be reproduced, so they are the result.

Two other things I checked and want on the record. The parameter
counts are exact: 5,434,118 for the sequence model against
5,433,350 for the mean-pooled model, a difference of 768, which is
the modality embedding. And the YAML model section documents values
that match the Python defaults the scripts actually use; the scripts
do not read that section. I state that here rather than pretend the
config drove the model. In v2b the config file is authoritative.

## Historical number sets, kept separate

- Corrected re-run, Version 5: mean **0.6390 ± 0.0100**. The result.
- First committed run, Version 4, before the seeding fix: seeds
  0.6401 / 0.6275 / 0.6349, mean **0.6342 ± 0.0063**, also NOT
  ACCEPTED. Kept in `historical_v4/` as the record of that run. Its
  summary file contains one wrong sentence, claiming a screen miss
  of 0.01259 was smaller than the ±0.005 run-to-run variation. It is
  not. The note in that folder says so; I kept the file as it was
  rather than quietly editing history.
- An earlier interactive run: mean **0.6346 ± 0.0068**. Separate
  again. Three sets, three labels, never averaged together.

## What I take from this

Temporal attention over pooled bins, at this data size and with
these pre-extracted features, does not buy anything over mean
pooling. That is a useful negative result because it was isolated:
one change, same everything else, a bar set in advance. The next
question I asked, in v2b, was whether the data was the limit
instead of the architecture.
