"""Patient-level bootstrap confidence intervals and paired model comparisons.

Resamples patients (not hours) with replacement, so the hours of one patient
stay together, and recomputes AUROC, AUPRC and normalized utility (at each
model's fixed A_val threshold) on every replicate. The same resampled
patients are used for every model, so differences between models are paired:
a 95% interval for "transformer minus XGBoost" that excludes 0 means the gap
is unlikely to come from which patients happened to be in the test set.

This measures test-set sampling uncertainty only. Training randomness is
measured separately by the seed runs (src/analysis/seeds.py).

Speed: a bootstrap replicate is a vector of patient multiplicities, so each
metric is a weighted metric over the original rows. Rows are sorted by score
once, and every replicate is an O(n) cumulative sum. Ties are handled like
scikit-learn; `--check` compares against scikit-learn on the unweighted data.

Outputs:
  results/analysis/bootstrap_ci.csv           metric, mean, 95% CI per model and split
  results/analysis/bootstrap_differences.csv  paired differences vs the reference model

Usage: python -m src.analysis.bootstrap [--models ...] [--reference xgb] [--reps 1000]
"""
import argparse
import time

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from src.analysis.common import (
    MAIN_MODELS, TEST_SPLITS, available_models, load_predictions, load_threshold,
    per_patient_utility, write_csv,
)

METRICS = ["auroc", "auprc", "utility"]


class SortedScores:
    """Scores sorted once, with tie groups, for fast weighted AUROC and AUPRC."""

    def __init__(self, scores, labels, patient_codes):
        order = np.argsort(-scores, kind="stable")
        self.labels = labels[order].astype(float)
        self.codes = patient_codes[order]
        sorted_scores = scores[order]
        # Index of the last row of each group of tied scores.
        self.group_ends = np.flatnonzero(np.r_[np.diff(sorted_scores) != 0, True])

    def metrics(self, patient_weights):
        w = patient_weights[self.codes]
        tp = np.cumsum(w * self.labels)[self.group_ends]
        fp = np.cumsum(w * (1.0 - self.labels))[self.group_ends]
        if tp[-1] == 0 or fp[-1] == 0:
            return np.nan, np.nan
        tpr, fpr = tp / tp[-1], fp / fp[-1]
        tpr0, fpr0 = np.r_[0.0, tpr], np.r_[0.0, fpr]
        auroc = np.sum((fpr0[1:] - fpr0[:-1]) * (tpr0[1:] + tpr0[:-1]) / 2)
        precision = tp / np.maximum(tp + fp, 1e-12)
        auprc = np.sum((tpr0[1:] - tpr0[:-1]) * precision)
        return auroc, auprc


def prepare(model, split, patient_index):
    frame = load_predictions(model, split)
    codes = patient_index.get_indexer(frame["patient_id"])
    if (codes < 0).any():
        raise ValueError(f"{model} {split}: patients differ from the other models.")
    alerts = frame["y_prob"].to_numpy() >= load_threshold(model)
    parts = per_patient_utility(frame, alerts).reindex(patient_index)
    return {
        "sorted": SortedScores(frame["y_prob"].to_numpy(), frame["y_true"].to_numpy(), codes),
        "utility_parts": parts[["observed", "best", "inaction"]].to_numpy(),
        "frame": frame,
    }


def replicate(prepared, weights):
    auroc, auprc = prepared["sorted"].metrics(weights)
    observed, best, inaction = weights @ prepared["utility_parts"]
    return auroc, auprc, (observed - inaction) / (best - inaction)


def check_against_sklearn(prepared, model, split):
    frame = prepared["frame"]
    ones = np.ones(prepared["utility_parts"].shape[0])
    auroc, auprc, _ = replicate(prepared, ones)
    ref_auroc = roc_auc_score(frame["y_true"], frame["y_prob"])
    ref_auprc = average_precision_score(frame["y_true"], frame["y_prob"])
    print(f"check {model} {split}: AUROC {auroc:.10f} vs sklearn {ref_auroc:.10f}; "
          f"AUPRC {auprc:.10f} vs sklearn {ref_auprc:.10f}")
    assert abs(auroc - ref_auroc) < 1e-9 and abs(auprc - ref_auprc) < 1e-9


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--models", nargs="+", default=MAIN_MODELS)
    parser.add_argument("--reference", default="xgb",
                        help="Model the paired differences are computed against.")
    parser.add_argument("--reps", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--check", action="store_true",
                        help="Compare the fast metrics with scikit-learn first.")
    args = parser.parse_args()
    models = available_models(args.models)

    ci_rows, diff_rows = [], []
    for split in TEST_SPLITS:
        started = time.monotonic()
        patients = pd.read_csv(
            f"results/predictions/{models[0]}_{split}.csv", usecols=["patient_id"]
        )["patient_id"].unique()
        patient_index = pd.Index(np.sort(patients))
        prepared = {m: prepare(m, split, patient_index) for m in models}
        if args.check:
            for model in models:
                check_against_sklearn(prepared[model], model, split)

        ones = np.ones(len(patient_index))
        point = {m: replicate(prepared[m], ones) for m in models}
        rng = np.random.default_rng(args.seed)
        draws = {m: np.empty((args.reps, 3)) for m in models}
        for r in range(args.reps):
            weights = np.bincount(rng.integers(0, len(patient_index), len(patient_index)),
                                  minlength=len(patient_index)).astype(float)
            for m in models:
                draws[m][r] = replicate(prepared[m], weights)

        for m in models:
            for j, metric in enumerate(METRICS):
                low, high = np.nanpercentile(draws[m][:, j], [2.5, 97.5])
                ci_rows.append({"model": m, "split": split, "metric": metric,
                                "value": point[m][j], "ci_low": low, "ci_high": high,
                                "reps": args.reps, "patients": len(patient_index)})
            if m != args.reference and args.reference in models:
                for j, metric in enumerate(METRICS):
                    delta = draws[m][:, j] - draws[args.reference][:, j]
                    low, high = np.nanpercentile(delta, [2.5, 97.5])
                    diff_rows.append({
                        "model": m, "reference": args.reference, "split": split,
                        "metric": metric, "difference": point[m][j] - point[args.reference][j],
                        "ci_low": low, "ci_high": high,
                        "share_of_reps_model_better": float(np.mean(delta > 0)),
                        "ci_excludes_zero": bool(low > 0 or high < 0),
                    })
        print(f"{split}: {args.reps} replicates for {len(models)} models in "
              f"{time.monotonic() - started:.0f}s")

    ci = pd.DataFrame(ci_rows)
    diffs = pd.DataFrame(diff_rows)
    write_csv(ci, "bootstrap_ci.csv")
    write_csv(diffs, "bootstrap_differences.csv")
    print(ci.round(3).to_string(index=False))
    if not diffs.empty:
        print(diffs.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
