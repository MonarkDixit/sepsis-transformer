"""How well the decision threshold chosen at hospital A transfers to hospital B.

Utility, precision, recall and F1 depend on the threshold, which the
evaluator picks on A_val and then fixes. At B the score distribution shifts,
so the same threshold can fire much more or much less often. This script
compares three thresholds at B for every model:

  A threshold      the evaluator's fixed threshold (the reported result).
  Rate-matched     the threshold that makes B alert on the same share of
                   hours as the A threshold does on A_val. It uses only B's
                   unlabeled scores, so a hospital could do this before
                   deployment.
  B oracle         the threshold that maximizes utility on B's labels. It
                   tunes on the test set, so it is NOT a valid result; it
                   only shows the ceiling for each model's scores at B.

Outputs:
  results/analysis/threshold_transfer.csv
  results/figures/analysis_threshold_transfer.png

Usage: python -m src.analysis.threshold_transfer [--models logreg xgb transformer]
"""
import argparse

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.analysis.common import (
    FIGURES, MAIN_MODELS, PREDICTIONS, available_models, display_name, load_predictions,
    load_threshold, normalized_utility, write_csv,
)

SWEEP = np.linspace(0.30, 0.999, 300)
KINDS = ["A threshold", "Rate-matched", "B oracle"]


def scores_at(frame, threshold, model, kind):
    alerts = frame["y_prob"].to_numpy() >= threshold
    y = frame["y_true"].to_numpy() == 1
    tp = int((alerts & y).sum())
    precision = tp / max(alerts.sum(), 1)
    recall = tp / max(y.sum(), 1)
    patient_alert = pd.Series(alerts).groupby(frame["patient_id"].to_numpy(), sort=False).any()
    septic = frame.groupby("patient_id", sort=False)["septic"].first()
    return {
        "model": model, "threshold_kind": kind, "threshold": threshold,
        "alert_rate_hours": alerts.mean(),
        "nonseptic_patients_alerted": patient_alert[~septic].mean(),
        "septic_patients_alerted": patient_alert[septic].mean(),
        "precision": precision, "recall": recall,
        "f1": 2 * precision * recall / max(precision + recall, 1e-12),
        "utility": normalized_utility(frame, alerts),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--models", nargs="+", default=MAIN_MODELS)
    args = parser.parse_args()
    models = [m for m in available_models(args.models)
              if (PREDICTIONS / f"{m}_A_val.csv").exists()]

    rows = []
    for model in models:
        a_threshold = load_threshold(model)
        a_val = pd.read_csv(PREDICTIONS / f"{model}_A_val.csv", usecols=["y_prob"])
        a_rate = (a_val["y_prob"] >= a_threshold).mean()
        b_test = load_predictions(model, "B_test")
        scores = b_test["y_prob"]

        matched = float(scores.quantile(1 - a_rate))
        candidates = scores.quantile(SWEEP).to_numpy()
        utilities = [normalized_utility(b_test, scores.to_numpy() >= t) for t in candidates]
        oracle = float(candidates[int(np.argmax(utilities))])

        for kind, threshold in zip(KINDS, [a_threshold, matched, oracle]):
            row = scores_at(b_test, threshold, model, kind)
            row["A_val_alert_rate_hours"] = a_rate
            rows.append(row)

    table = pd.DataFrame(rows)
    write_csv(table, "threshold_transfer.csv")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    width = 0.8 / len(models)
    positions = np.arange(len(KINDS))
    for i, model in enumerate(models):
        part = table[table["model"] == model].set_index("threshold_kind").reindex(KINDS)
        color = "black" if model.startswith("transformer") else None
        offset = positions + (i - (len(models) - 1) / 2) * width
        bars = axes[0].bar(offset, part["utility"], width, label=display_name(model), color=color)
        axes[0].bar_label(bars, fmt="%.2f", fontsize=7, padding=1)
        bars = axes[1].bar(offset, 100 * part["alert_rate_hours"], width, color=color)
        axes[1].bar_label(bars, fmt="%.0f", fontsize=7, padding=1)
    for axis in axes:
        axis.set_xticks(positions)
        axis.set_xticklabels(["A threshold\n(reported)", "Rate-matched\n(no B labels)",
                              "B oracle\n(uses B labels; ceiling)"], fontsize=8)
    axes[0].set_ylabel("Normalized utility at hospital B")
    axes[1].set_ylabel("% of hours alerting at hospital B")
    axes[0].legend(fontsize=8)
    for model in models:
        rate = table.loc[table["model"] == model, "A_val_alert_rate_hours"].iloc[0]
        axes[1].axhline(100 * rate, linestyle=":", linewidth=1,
                        color="black" if model.startswith("transformer") else "gray")
    axes[1].set_title("Dotted lines: alert rate at A_val", fontsize=9)
    fig.tight_layout()
    path = FIGURES / "analysis_threshold_transfer.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"wrote {path.name}")
    print(table[["model", "threshold_kind", "threshold", "alert_rate_hours",
                 "A_val_alert_rate_hours", "precision", "recall", "utility"]]
          .round(3).to_string(index=False))


if __name__ == "__main__":
    main()
