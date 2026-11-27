"""Combine the per-seed test reports into the v1 results report.

Usage: python scripts/report.py --reports runs/seed42/test_report.json \
         runs/seed7/test_report.json runs/seed123/test_report.json \
         --out results/v1_results.md
Prints the flagship number as mean +- std over seeds, with each
seed's test macro-F1, CI and baseline next to it. Nothing is quoted
without its baseline and CI.

Fix (27 Nov 2026, panel review of the Version 4 Kaggle run): the
first column of the results table used to print the checkpoint epoch
under a "seed" header, because the code wrote
r.get('checkpoint_epoch') into that column. The seed and the best
epoch are now separate columns. The seed comes from the report
itself when evaluate.py recorded it from the checkpoint config,
and falls back to the "seed<N>" folder name in the report path.
This file also now carries the per-class mean F1s and the per-seed
validation-tuned thresholds, so the headline can be quoted from
this one file instead of hunting through the per-seed JSONs.
"""

import argparse
import json
import re

import numpy as np


def seed_of(report, path):
    """The seed a report belongs to. Prefer the value evaluate.py
    recorded from the checkpoint config; older reports that lack it
    fall back to the runs/seed<N> folder name in the path."""
    if "seed" in report:
        return report["seed"]
    m = re.search(r"seed(\d+)", path)
    return int(m.group(1)) if m else "?"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reports", nargs="+", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    reports = [json.load(open(p)) for p in args.reports]
    macros = np.array([r["macro_f1"] for r in reports])
    lines = ["# EmotiWave v1 — results (corrected re-run)",
             "",
             f"Seeds: {len(reports)}. Flagship test macro-F1: "
             f"{macros.mean():.4f} +- {macros.std(ddof=1):.4f} "
             f"(mean +- std over seeds).",
             "",
             "| seed | checkpoint epoch | test macro-F1 | 95% CI | "
             "always-Happy baseline |",
             "|------|------------------|--------------|--------"
             "|-----------------------|"]
    for r, path in zip(reports, args.reports):
        lines.append(
            f"| {seed_of(r, path)} | {r.get('checkpoint_epoch', '?')} | "
            f"{r['macro_f1']:.4f} | "
            f"{r['bootstrap_ci_95']['macro_f1']} | "
            f"{r['baselines']['always_happy_macro_f1']} |"
        )
    # Per-class means over seeds, with the same support in every seed
    # (one shared test split). Computed here so the headline and its
    # breakdown live in one file.
    emotions = [row["emotion"] for row in reports[0]["per_class"]]
    lines += ["",
              "## Per-class test F1 (mean over seeds)",
              "",
              "| emotion | mean F1 | std | support |",
              "|---------|---------|-----|---------|"]
    for j, name in enumerate(emotions):
        f1s = np.array([r["per_class"][j]["f1"] for r in reports])
        support = reports[0]["per_class"][j]["support"]
        lines.append(f"| {name} | {f1s.mean():.4f} | "
                     f"{f1s.std(ddof=1):.4f} | {support} |")
    # Thresholds, tuned on validation only, separately for each seed.
    # They vary across seeds (most for Surprise and Fear), so no single
    # set is quoted as "the" thresholds — the ranges are the fact.
    lines += ["",
              "## Validation-tuned thresholds (per seed)",
              "",
              "Tuned on the validation set only; the test set was never "
              "used for tuning. The flagship number is a mean over three "
              "separately tuned models, not one fixed threshold set.",
              ""]
    for r, path in zip(reports, args.reports):
        th = r["thresholds"]
        joined = ", ".join(f"{name} {th[name]}" for name in emotions)
        lines.append(f"- seed {seed_of(r, path)}: {joined}")
    lines += ["",
              "Split is video-grouped (train 2561 / val 370 / test 361), "
              "not speaker-grouped: no speaker-independence claim. The "
              "per-seed JSON reports hold the full per-class tables, "
              "precision/recall, hamming loss and bootstrap CIs."]
    with open(args.out, "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
