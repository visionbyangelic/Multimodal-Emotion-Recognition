# Historical run, superseded

These files are the first committed v2a run (notebook Version 4),
kept as the record of how the result was reached. They are not the
v2a result. The corrected re-run is in `../v2a_results.md`.

Why superseded: in this run the seed was set after the model was
built, so starting weights were not controlled by the seed. The fix
and the re-run are described in `../../docs/RUN_NOTES.md`. This run
also concluded NOT ACCEPTED (mean 0.6342 ± 0.0063), so the verdict
did not change; the corrected numbers are the reproducible ones.

One sentence in `summary.txt` is wrong and I am flagging it here
rather than editing the file: it says a screen miss of 0.01259 was
less than the ±0.005 run-to-run variation. It is not. The bypass
decision rested on an earlier draw that missed by 0.00234. The
results write-up states this correctly.
