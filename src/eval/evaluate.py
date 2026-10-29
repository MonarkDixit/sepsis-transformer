"""Evaluate patient-hour sepsis predictions with official Challenge utility."""
import argparse
import json
from pathlib import Path
import time

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from third_party.evaluate_sepsis_score import compute_prediction_utility


ROOT = Path(__file__).resolve().parents[2]
PROCESSED = ROOT / "data" / "processed"
PREDICTIONS = ROOT / "results" / "predictions"
METRICS = ROOT / "results" / "metrics"
FIGURES = ROOT / "results" / "figures"
REQUIRED_COLUMNS = ["patient_id", "hour", "y_true", "y_prob"]

DT_EARLY = -12
DT_OPTIMAL = -6
DT_LATE = 3


def load_and_validate_predictions(model, split):
    prediction_path = PREDICTIONS / f"{model}_{split}.csv"
    if not prediction_path.exists():
        raise FileNotFoundError(f"Predictions file not found: {prediction_path}")

    predictions = pd.read_csv(prediction_path)
    missing_columns = [
        column for column in REQUIRED_COLUMNS if column not in predictions.columns
    ]
    if missing_columns:
        raise ValueError(
            f"Predictions file is missing columns: {missing_columns}"
        )
    predictions = predictions[REQUIRED_COLUMNS]
    if predictions[["patient_id", "hour"]].duplicated().any():
        raise ValueError("Predictions contain duplicate (patient_id, hour) pairs.")
    if predictions[REQUIRED_COLUMNS].isna().any().any():
        raise ValueError("Predictions contain NaN values.")
    if not np.isfinite(predictions["y_prob"]).all():
        raise ValueError("Predicted probabilities contain infinite values.")
    if not predictions["y_prob"].between(0, 1).all():
        raise ValueError("Predicted probabilities must be between 0 and 1.")
    if not predictions["y_true"].isin([0, 1]).all():
        raise ValueError("y_true values must be 0 or 1.")

    labels_path = PROCESSED / f"labels_{split}.parquet"
    if not labels_path.exists():
        raise FileNotFoundError(f"Labels file not found: {labels_path}")
    labels = pd.read_parquet(labels_path).rename(columns={"y": "expected_y"})
    if labels[["patient_id", "hour"]].duplicated().any():
        raise ValueError("Labels contain duplicate (patient_id, hour) pairs.")

    prediction_keys = pd.MultiIndex.from_frame(
        predictions[["patient_id", "hour"]]
    )
    label_keys = pd.MultiIndex.from_frame(labels[["patient_id", "hour"]])
    missing = label_keys.difference(prediction_keys)
    extra = prediction_keys.difference(label_keys)
    if len(missing) or len(extra):
        raise ValueError(
            "Prediction/label key mismatch: "
            f"missing prediction rows={len(missing)}, extra prediction rows={len(extra)}"
        )

    merged = labels.merge(
        predictions,
        on=["patient_id", "hour"],
        how="inner",
        validate="one_to_one",
    ).sort_values(["patient_id", "hour"], ignore_index=True)
    mismatched_labels = int(merged["y_true"].ne(merged["expected_y"]).sum())
    if mismatched_labels:
        raise ValueError(
            f"Prediction y_true mismatch: {mismatched_labels} rows differ from labels."
        )
    return merged[REQUIRED_COLUMNS]


def normalized_utility(frame, binary_predictions):
    observed_total = 0.0
    best_total = 0.0
    inaction_total = 0.0

    predictions = pd.Series(binary_predictions, index=frame.index)
    for _, patient in frame.groupby("patient_id", sort=False):
        labels = patient["y_true"].to_numpy(dtype=int)
        observed = predictions.loc[patient.index].to_numpy(dtype=int)
        num_rows = len(labels)
        best = np.zeros(num_rows, dtype=int)
        inaction = np.zeros(num_rows, dtype=int)

        if np.any(labels):
            t_sepsis = np.argmax(labels) - DT_OPTIMAL
            start = max(0, t_sepsis + DT_EARLY)
            stop = min(t_sepsis + DT_LATE + 1, num_rows)
            best[start:stop] = 1

        observed_total += compute_prediction_utility(labels, observed)
        best_total += compute_prediction_utility(labels, best)
        inaction_total += compute_prediction_utility(labels, inaction)

    return (observed_total - inaction_total) / (best_total - inaction_total)


def choose_threshold(frame):
    started = time.monotonic()
    quantile_levels = np.linspace(0.50, 0.999, 40)
    thresholds = frame["y_prob"].quantile(quantile_levels).to_numpy()
    best_threshold = None
    best_utility = -np.inf
    best_quantile = None

    for quantile_level, threshold in zip(quantile_levels, thresholds):
        binary = frame["y_prob"].ge(threshold).astype(int)
        utility = normalized_utility(frame, binary)
        if utility > best_utility:
            best_utility = utility
            best_threshold = float(threshold)
            best_quantile = float(quantile_level)

    return {
        "threshold": best_threshold,
        "validation_utility": float(best_utility),
        "quantile_level": best_quantile,
        "search_seconds": time.monotonic() - started,
    }


def save_plots(frame, model, split):
    FIGURES.mkdir(parents=True, exist_ok=True)
    y_true = frame["y_true"]
    y_prob = frame["y_prob"]

    false_positive_rate, true_positive_rate, _ = roc_curve(y_true, y_prob)
    fig, ax = plt.subplots()
    ax.plot(false_positive_rate, true_positive_rate)
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    fig.tight_layout()
    fig.savefig(FIGURES / f"{model}_{split}_roc.png", dpi=150)
    plt.close(fig)

    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    fig, ax = plt.subplots()
    ax.plot(recall, precision)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    fig.tight_layout()
    fig.savefig(FIGURES / f"{model}_{split}_pr.png", dpi=150)
    plt.close(fig)


def evaluate(model, split):
    started = time.monotonic()
    frame = load_and_validate_predictions(model, split)
    METRICS.mkdir(parents=True, exist_ok=True)

    threshold_path = METRICS / f"{model}_threshold.json"
    if split == "A_val":
        threshold_data = choose_threshold(frame)
        threshold_path.write_text(
            json.dumps(threshold_data, indent=2) + "\n",
            encoding="utf-8",
        )
    else:
        if not threshold_path.exists():
            raise FileNotFoundError(
                f"Validation threshold file not found: {threshold_path}"
            )
        threshold_data = json.loads(threshold_path.read_text(encoding="utf-8"))

    threshold = float(threshold_data["threshold"])
    binary = frame["y_prob"].ge(threshold).astype(int)
    y_true = frame["y_true"]
    metrics = {
        "model": model,
        "split": split,
        "auroc": float(roc_auc_score(y_true, frame["y_prob"])),
        "auprc": float(average_precision_score(y_true, frame["y_prob"])),
        "precision": float(precision_score(y_true, binary, zero_division=0)),
        "recall": float(recall_score(y_true, binary, zero_division=0)),
        "f1": float(f1_score(y_true, binary, zero_division=0)),
        "normalized_utility": float(normalized_utility(frame, binary)),
        "threshold": threshold,
        "patients": int(frame["patient_id"].nunique()),
        "hours": int(len(frame)),
        "prevalence": float(y_true.mean()),
        "runtime_seconds": time.monotonic() - started,
    }
    if split == "A_val":
        metrics["threshold_search_seconds"] = float(
            threshold_data["search_seconds"]
        )

    metrics_path = METRICS / f"{model}_{split}.json"
    metrics_path.write_text(
        json.dumps(metrics, indent=2) + "\n",
        encoding="utf-8",
    )
    save_plots(frame, model, split)
    metrics["runtime_seconds"] = time.monotonic() - started
    metrics_path.write_text(
        json.dumps(metrics, indent=2) + "\n",
        encoding="utf-8",
    )
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--split", required=True)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.model, args.split), indent=2))


if __name__ == "__main__":
    main()
