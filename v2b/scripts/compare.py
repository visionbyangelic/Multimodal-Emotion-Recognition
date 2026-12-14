"""Compare the control and combined runs and state the verdict.

Reads the six evaluate.py result files (two configurations, three
seeds), applies the pre-registered acceptance test paired by seed
on the 1,709 MOSEI test segments, and also places both means next
to v1's flagship 0.6400 with its caveat: v1 was scored on 361
videos with pooled .csd features, v2b on 1,709 surviving segments
with native features. Different test unit, different test set, so
that comparison is indicative only, never paired. The acceptance
verdict rests on combined vs control alone.
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from emotiwave_v2b.metrics import acceptance

V1_FLAGSHIP = 0.6400


def load_results(folder, config_name, seeds):
    results = {}
    for seed in seeds:
        path = os.path.join(
            folder, "%s_seed%d_result.json" % (config_name, seed))
        with open(path) as f:
            results[seed] = json.load(f)
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", required=True)
    parser.add_argument("--seeds", type=int, nargs="+",
                        default=[42, 7, 123])
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    control = load_results(args.results_dir, "control", args.seeds)
    combined = load_results(args.results_dir, "combined", args.seeds)
    verdict = acceptance(control, combined)
    verdict["v1_flagship_indicative_only"] = {
        "v1_macro_f1": V1_FLAGSHIP,
        "control_mean_minus_v1":
            verdict["control_mean_macro_f1"] - V1_FLAGSHIP,
        "combined_mean_minus_v1":
            verdict["combined_mean_macro_f1"] - V1_FLAGSHIP,
        "caveat": "v1: 361 videos, pooled .csd features. v2b: "
                  "1,709 surviving MOSEI test segments, native "
                  "features. Indicative only, not paired.",
    }
    for name, results in [("control", control),
                          ("combined", combined)]:
        for seed in args.seeds:
            r = results[seed]
            print("%s seed %d  test macro-F1 %.4f  CI [%.4f, %.4f]"
                  % (name, seed, r["macro_f1"],
                     r["bootstrap_ci_95"][0],
                     r["bootstrap_ci_95"][1]))
    print("control mean %.4f  combined mean %.4f"
          % (verdict["control_mean_macro_f1"],
             verdict["combined_mean_macro_f1"]))
    print("mean paired gain %+.4f (needs >= +0.02)  %s"
          % (verdict["mean_paired_gain"],
             verdict["checks"]["mean_paired_gain_at_least_0.02"]))
    print("worst seed gain %+.4f (needs > -0.005)  %s"
          % (verdict["worst_seed_gain"],
             verdict["checks"]["no_seed_worse_than_-0.005"]))
    print("worst emotion change %+.4f (needs > -0.03)  %s"
          % (verdict["worst_emotion_change"],
             verdict["checks"]["no_emotion_down_more_than_0.03"]))
    print("VERDICT: %s" % ("ACCEPTED" if verdict["accepted"]
                           else "NOT ACCEPTED"))
    print("Against v1 flagship 0.6400 (indicative only, different "
          "test unit and set): control %+.4f, combined %+.4f"
          % (verdict["v1_flagship_indicative_only"]
             ["control_mean_minus_v1"],
             verdict["v1_flagship_indicative_only"]
             ["combined_mean_minus_v1"]))
    if args.out:
        with open(args.out, "w") as f:
            json.dump(verdict, f, indent=2)


if __name__ == "__main__":
    main()
