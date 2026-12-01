"""Mean and 95% confidence interval over seed runs (training randomness).

Reads the evaluator's metric files, results/metrics/<family>_seed<N>_<split>.json,
for every seed of each model family (for example transformer_seed42 ...
transformer_seed46) and reports the mean, standard deviation and a 95%
t-interval across seeds for every metric. A family without seed runs falls
back to its single run, <family>_<split>.json, reported with n = 1 and no
interval.

The interval reflects variation from training (initialization, sampling,
dropout). Test-set sampling uncertainty is in src/analysis/bootstrap.py.

Outputs:
  results/analysis/seed_summary.csv        one row per family, split and metric
  results/analysis/seed_runs.csv           every run that went into it
  results/analysis/seed_table.md           compact table for the slides and report

Usage: python -m src.analysis.seeds [--families logreg xgb lstm transformer ...]
"""
import argparse
import json
import re

import numpy as np
import pandas as pd
from scipy import stats

from src.analysis.common import METRICS, TEST_SPLITS, display_name, output_dir, write_csv

DEFAULT_FAMILIES = ["logreg", "xgb", "lstm", "transformer",
                    "transformer_L1", "transformer_notime", "transformer_grid"]
REPORTED = ["auroc", "auprc", "precision", "recall", "f1", "normalized_utility"]


def runs_for(family):
    pattern = re.compile(rf"^{re.escape(family)}_seed(\d+)_({'|'.join(TEST_SPLITS)})\.json$")
    rows = []
    for path in sorted(METRICS.glob(f"{family}_seed*_*.json")):
        match = pattern.match(path.name)
        if match:
            data = json.loads(path.read_text(encoding="utf-8"))
            rows.append({"family": family, "seed": int(match.group(1)),
                         "split": match.group(2), **{k: data[k] for k in REPORTED}})
    if rows:
        return rows
    for split in TEST_SPLITS:  # fall back to a single unseeded run
        path = METRICS / f"{family}_{split}.json"
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            rows.append({"family": family, "seed": None, "split": split,
                         **{k: data[k] for k in REPORTED}})
    return rows


def summarize(runs):
    rows = []
    for (family, split), group in runs.groupby(["family", "split"], sort=False):
        n = len(group)
        for metric in REPORTED:
            values = group[metric].to_numpy(dtype=float)
            mean = values.mean()
            sd = values.std(ddof=1) if n > 1 else np.nan
            half = stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n) if n > 1 else np.nan
            rows.append({"family": family, "split": split, "metric": metric, "n_seeds": n,
                         "mean": mean, "sd": sd, "ci_low": mean - half, "ci_high": mean + half})
    return pd.DataFrame(rows)


def markdown_table(summary):
    def cell(row):
        if row["n_seeds"] > 1:
            half = (row["ci_high"] - row["ci_low"]) / 2
            return f"{row['mean']:.3f} ± {half:.3f}"
        return f"{row['mean']:.3f}"

    lines = ["| Model | Seeds | " + " | ".join(
        f"{site} {name}" for site in ["A", "B"] for name in ["AUROC", "AUPRC", "Utility"]) + " |",
        "|---|---|" + "---|" * 6]
    for family in summary["family"].unique():
        part = summary[summary["family"] == family].set_index(["split", "metric"])
        n = int(part["n_seeds"].max())
        cells = []
        for split in TEST_SPLITS:
            for metric in ["auroc", "auprc", "normalized_utility"]:
                cells.append(cell(part.loc[(split, metric)]) if (split, metric) in part.index
                             else "-")
        lines.append(f"| {display_name(family)} | {n} | " + " | ".join(cells) + " |")
    lines.append("")
    lines.append("Mean ± half-width of the 95% t-interval across seeds; one run where Seeds = 1.")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--families", nargs="+", default=DEFAULT_FAMILIES)
    args = parser.parse_args()

    runs = pd.DataFrame([row for family in args.families for row in runs_for(family)])
    if runs.empty:
        raise SystemExit("No metric files found for the requested families.")
    missing = sorted(set(args.families) - set(runs["family"]))
    if missing:
        print(f"no runs found for: {missing}")
    summary = summarize(runs)
    write_csv(runs, "seed_runs.csv")
    write_csv(summary, "seed_summary.csv")
    table = markdown_table(summary)
    (output_dir() / "seed_table.md").write_text(table, encoding="utf-8")
    print(table)


if __name__ == "__main__":
    main()
