"""Performance by time in the ICU record.

A weak timing signal remains in every model: during the first 48 hours the
number of observations in the window grows, so a model can tell "early in
the record" from "later" (PROJECT_CONTEXT.md, section 6.8). From hour 48 on
the transformer's window is always full and carries no record position, and
the baselines' current-hour features saturate at 24 hours. This script scores
each model separately within record-hour bands. If a model's ranking held up
only in the early bands, the timing signal would be driving it.

Within each band we report AUROC and AUPRC (threshold-free, so no threshold
transfer issue) and the positive rate, which differs by band and sets the
AUPRC baseline.

Outputs:
  results/analysis/time_in_record.csv
  results/figures/analysis_time_in_record.png

Usage: python -m src.analysis.time_in_record [--models logreg xgb transformer]
"""
import argparse

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from src.analysis.common import (
    FIGURES, MAIN_MODELS, TEST_SPLITS, available_models, display_name,
    load_predictions, write_csv,
)

BANDS = [(0, 12, "0-11 h"), (12, 24, "12-23 h"), (24, 48, "24-47 h"), (48, None, "48 h +")]
SITE = {"A_test": "Hospital A (test)", "B_test": "Hospital B (external)"}


def band_metrics(frame, model, split):
    rows = []
    for low, high, label in BANDS:
        in_band = frame["hour"] >= low
        if high is not None:
            in_band &= frame["hour"] < high
        part = frame[in_band]
        y = part["y_true"].to_numpy()
        row = {
            "model": model, "split": split, "band": label,
            "hours": len(part), "patients": part["patient_id"].nunique(),
            "positive_rate": y.mean(), "positives": int(y.sum()),
            "auroc": np.nan, "auprc": np.nan,
        }
        if 0 < y.sum() < len(y):
            row["auroc"] = roc_auc_score(y, part["y_prob"])
            row["auprc"] = average_precision_score(y, part["y_prob"])
            row["auprc_lift"] = row["auprc"] / row["positive_rate"]
        rows.append(row)
    return rows


def plot(table, models):
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharex=True)
    labels = [label for _, _, label in BANDS]
    positions = np.arange(len(labels))
    width = 0.8 / len(models)
    for column, split in enumerate(TEST_SPLITS):
        part = table[table["split"] == split]
        for row, metric in enumerate(["auroc", "auprc_lift"]):
            axis = axes[row, column]
            for i, model in enumerate(models):
                values = part[part["model"] == model].set_index("band").reindex(labels)[metric]
                color = "black" if model.startswith("transformer") else None
                bars = axis.bar(positions + (i - (len(models) - 1) / 2) * width, values, width,
                                label=display_name(model), color=color)
                axis.bar_label(bars, fmt="%.2f" if metric == "auroc" else "%.1f",
                               fontsize=7, padding=1)
            if metric == "auroc":
                axis.set_ylim(0.5, 0.95)
                axis.set_title(SITE[split])
            else:
                axis.axhline(1, color="gray", linestyle=":", linewidth=1)
            axis.set_xticks(positions)
            axis.set_xticklabels(labels)
    axes[0, 0].set_ylabel("AUROC")
    axes[1, 0].set_ylabel("AUPRC / positive rate")
    for axis in axes[1]:
        axis.set_xlabel("Hours since start of record")
    axes[0, 0].legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    path = FIGURES / "analysis_time_in_record.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"wrote {path.name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--models", nargs="+", default=MAIN_MODELS)
    args = parser.parse_args()
    models = available_models(args.models)

    rows = []
    for model in models:
        for split in TEST_SPLITS:
            rows.extend(band_metrics(load_predictions(model, split), model, split))
    table = pd.DataFrame(rows)
    write_csv(table, "time_in_record.csv")
    plot(table, models)
    print(table[["model", "split", "band", "hours", "positive_rate", "auroc", "auprc",
                 "auprc_lift"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
