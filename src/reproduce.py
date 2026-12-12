"""Reproduce the reported test results from the trained checkpoints, without training.

For every run in the final results and ablation tables, this loads the trained model from
checkpoints/, predicts every patient-hour of A_val, A_test and B_test, and scores the
predictions with the project evaluator (src.eval.evaluate): A_val first, which chooses the
alert threshold, then the two test sets with that threshold frozen. It then rebuilds both
tables and compares every value with the reported ones in docs/final_report/tables/, and
compares each run with docs/final_report/tables/per_run_metrics.csv.

Usage (from the repo root, after the data steps in README.md):
  python -m src.reproduce                     # all 25 runs
  python -m src.reproduce --quick             # seed 42 of each model and ablation only
  python -m src.reproduce --runs transformer_seed42 lstm_seed42
  python -m src.reproduce --device cpu

Outputs:
  results/predictions/<run>_<split>.csv, results/metrics/<run>_<split>.json   (as in training)
  results/reproduce/final_results.csv, ablation.csv     tables rebuilt from these runs
  results/reproduce/comparison.csv                      reproduced vs reported, per run
Exit code 0 when every compared value matches the reported value.
"""
import argparse
import sys
import time
import warnings
from pathlib import Path

import joblib
import pandas as pd
import torch

from src.baselines import train_baselines, train_lstm
from src.eval import final_figures
from src.eval.evaluate import evaluate
from src.models import train_transformer
from src.models.transformer import SepsisTransformer


ROOT = Path(__file__).resolve().parents[1]
CHECKPOINTS = ROOT / "checkpoints"
RESULTS = ROOT / "results"
OUTPUT = RESULTS / "reproduce"
REPORTED = ROOT / "docs" / "final_report" / "tables"
PER_RUN_REFERENCE = REPORTED / "per_run_metrics.csv"

SPLITS = ["A_val", "A_test", "B_test"]
COMPARED_METRICS = ["auroc", "auprc", "precision", "recall", "f1", "utility"]
# The tables are rounded to 3 decimals; a difference below this is a match.
TOLERANCE = 0.001

FINAL_RUNS = (
    ["logreg"]
    + [f"xgb_seed{seed}" for seed in range(42, 47)]
    + [f"lstm_seed{seed}" for seed in range(42, 47)]
    + [f"transformer_seed{seed}" for seed in range(42, 47)]
)
ABLATION_RUNS = [
    f"transformer_{variant}_seed{seed}"
    for seed in range(42, 45)
    for variant in ("L1", "notime", "grid")
]
ALL_RUNS = FINAL_RUNS + ABLATION_RUNS
QUICK_RUNS = [
    "logreg", "xgb_seed42", "lstm_seed42", "transformer_seed42",
    "transformer_L1_seed42", "transformer_notime_seed42", "transformer_grid_seed42",
]
GRID_EXCLUDED = {"patient_id", "hour", "y", "ICULOS"}


def model_family(run):
    if run.startswith(("logreg", "xgb")):
        return "baseline"
    if run.startswith("lstm"):
        return "lstm"
    return "transformer"


def checkpoint_path(run):
    suffix = ".joblib" if model_family(run) == "baseline" else ".pt"
    return CHECKPOINTS / f"{run}{suffix}"


class SplitCache:
    """Keeps one loaded copy of each split's inputs, per input format."""

    def __init__(self):
        self.format = None
        self.items = {}

    def get(self, data_format, split, build):
        if data_format != self.format:
            self.items.clear()
            self.format = data_format
        if split not in self.items:
            self.items[split] = build(split)
        return self.items[split]


# ---------------------------------------------------------------- prediction per model type

def predict_baseline(run, cache):
    """Logistic regression or XGBoost: current-hour grid features (ICULOS excluded)."""
    model = joblib.load(checkpoint_path(run))
    for split in SPLITS:
        grid = cache.get("grid_frame", split, train_baselines.load_grid)
        features = [column for column in grid.columns if column not in GRID_EXCLUDED]
        frame = grid[features]
        if run.startswith("logreg"):
            frame = frame.fillna(0)
        probabilities = model.predict_proba(frame)[:, 1]
        train_baselines.write_predictions(run, split, grid, probabilities)


def predict_lstm(run, cache, device):
    checkpoint = torch.load(checkpoint_path(run), map_location=device, weights_only=True)
    model = train_lstm.SepsisLSTM(checkpoint["input_size"]).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    for split in SPLITS:
        data = cache.get("grid_windows", split, train_lstm.GridWindows)
        probabilities = train_lstm.sigmoid(train_lstm.predict_logits(model, data, device))
        path = train_lstm.PREDICTIONS / f"{run}_{split}.csv"
        data.prediction_frame(probabilities).to_csv(path, index=False)
        print(f"{path.name}: rows={len(data)}")


def predict_transformer(run, cache, device):
    checkpoint = torch.load(checkpoint_path(run), map_location=device, weights_only=True)
    model_config = dict(checkpoint["config"]["model"])
    input_mode = model_config.get("input_mode", "triplet")
    model = SepsisTransformer.from_config(model_config).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    dataset_class = train_transformer.DATASETS[input_mode]
    for split in SPLITS:
        dataset = cache.get(input_mode, split, dataset_class)
        logits = train_transformer.predict_logits(model, dataset, device)
        train_transformer.release_cached_gpu_memory(device)
        train_transformer.write_predictions(run, split, dataset, train_transformer.sigmoid(logits))


def reproduce_run(run, cache, device):
    started = time.monotonic()
    family = model_family(run)
    if family == "baseline":
        predict_baseline(run, cache)
    elif family == "lstm":
        predict_lstm(run, cache, device)
    else:
        predict_transformer(run, cache, device)
    rows = []
    for split in SPLITS:  # A_val first: it sets the threshold used on the test sets
        metrics = evaluate(run, split)
        rows.append({
            "run": run,
            "split": split,
            "auroc": metrics["auroc"],
            "auprc": metrics["auprc"],
            "precision": metrics["precision"],
            "recall": metrics["recall"],
            "f1": metrics["f1"],
            "utility": metrics["normalized_utility"],
            "threshold": metrics["threshold"],
        })
    test = {row["split"]: row for row in rows}
    print(f"{run}: A_test AUROC={test['A_test']['auroc']:.3f} utility={test['A_test']['utility']:.3f} | "
          f"B_test AUROC={test['B_test']['auroc']:.3f} utility={test['B_test']['utility']:.3f} "
          f"({time.monotonic() - started:.0f} s)", flush=True)
    return rows


# ---------------------------------------------------------------- comparison with the report

def compare_runs(reproduced):
    reference = pd.read_csv(PER_RUN_REFERENCE)
    merged = reproduced.merge(reference, on=["run", "split"], suffixes=("", "_reported"),
                              how="left", validate="one_to_one")
    for metric in COMPARED_METRICS:
        merged[f"{metric}_diff"] = (merged[metric] - merged[f"{metric}_reported"]).abs()
    diff_columns = [f"{metric}_diff" for metric in COMPARED_METRICS]
    merged["max_diff"] = merged[diff_columns].max(axis=1)
    merged["match"] = merged["max_diff"] <= TOLERANCE
    return merged


def parse_cell(text):
    """'0.810 ± 0.006' -> [0.810, 0.006]; '0.758' -> [0.758]."""
    return [float(part) for part in str(text).split("±")]


def compare_table(rebuilt, stem):
    reported = pd.read_csv(REPORTED / f"{stem}.csv")
    rebuilt.to_csv(OUTPUT / f"{stem}.csv", index=False)
    keys = ["family", "split"]
    merged = rebuilt.merge(reported, on=keys, suffixes=("", "_reported"), validate="one_to_one")
    if len(merged) != len(reported):
        return False, f"{stem}: rows differ from the reported table"
    worst = 0.0
    for metric in final_figures.TABLE_METRICS:
        for mine, theirs in zip(merged[metric], merged[f"{metric}_reported"]):
            mine, theirs = parse_cell(mine), parse_cell(theirs)
            if len(mine) != len(theirs):
                return False, f"{stem}: {metric} has a different number of runs"
            worst = max(worst, *(abs(a - b) for a, b in zip(mine, theirs)))
    passed = worst <= TOLERANCE
    return passed, f"{stem}: largest difference {worst:.4f} ({'match' if passed else 'MISMATCH'})"


def write_per_run_reference():
    """Write docs/final_report/tables/per_run_metrics.csv from results/metrics (maintainers only)."""
    rows = []
    for run in ALL_RUNS:
        for split in SPLITS:
            metrics = final_figures.load_metrics(run, split)
            rows.append({"run": run, "split": split,
                         **{metric: metrics[metric] for metric in COMPARED_METRICS},
                         "threshold": metrics["threshold"]})
    pd.DataFrame(rows).to_csv(PER_RUN_REFERENCE, index=False, float_format="%.6f")
    print(f"wrote {PER_RUN_REFERENCE.relative_to(ROOT)} ({len(rows)} rows)")


# ---------------------------------------------------------------- main

def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--quick", action="store_true",
                        help="Only seed 42 of each model and ablation (7 runs).")
    choice.add_argument("--runs", nargs="+", choices=ALL_RUNS, metavar="RUN",
                        help="Reproduce only these runs, e.g. transformer_seed42.")
    choice.add_argument("--write-reference", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    return parser.parse_args()


def main():
    args = parse_args()
    if args.write_reference:
        write_per_run_reference()
        return 0
    runs = QUICK_RUNS if args.quick else (args.runs or ALL_RUNS)
    # Order by input format so each split is loaded once per format.
    def input_group(run):
        family = model_family(run)
        return {"baseline": 0, "lstm": 1}.get(family, 3 if "grid" in run else 2)

    runs = sorted(set(runs), key=lambda run: (input_group(run), ALL_RUNS.index(run)))

    missing = [str(checkpoint_path(run).relative_to(ROOT)) for run in runs
               if not checkpoint_path(run).exists()]
    if missing:
        sys.exit("Missing checkpoints:\n  " + "\n  ".join(missing))
    for folder in (train_transformer.PREDICTIONS, train_transformer.METRICS, OUTPUT):
        folder.mkdir(parents=True, exist_ok=True)

    started = time.monotonic()
    device = train_transformer.select_device(args.device)
    torch.set_grad_enabled(False)
    print(f"device={device}, torch={torch.__version__}, runs={len(runs)}", flush=True)
    warnings.filterwarnings("ignore", category=UserWarning, module="xgboost")

    cache = SplitCache()
    rows = []
    for run in runs:
        rows.extend(reproduce_run(run, cache, device))
    cache.items.clear()

    per_run = compare_runs(pd.DataFrame(rows))
    per_run.to_csv(OUTPUT / "comparison.csv", index=False, float_format="%.6f")
    test_rows = per_run[per_run["split"] != "A_val"]
    print("\nReproduced vs reported, test sets (largest absolute difference over "
          f"{', '.join(COMPARED_METRICS)}):")
    for row in test_rows.itertuples():
        print(f"  {row.run:28s} {row.split:7s} max diff {row.max_diff:.4f}  "
              f"{'match' if row.match else 'MISMATCH'}")
    all_passed = bool(per_run["match"].all())

    if set(ALL_RUNS) <= set(runs):
        for families, stem in ((final_figures.collect_runs(), "final_results"),
                               (final_figures.collect_ablations(), "ablation")):
            passed, message = compare_table(final_figures.aggregate_table(families), stem)
            print(message)
            all_passed &= passed
    else:
        print("Table comparison skipped: it needs all runs (run without --quick or --runs).")

    minutes = (time.monotonic() - started) / 60
    print(f"\n{'ALL RESULTS MATCH THE REPORT' if all_passed else 'SOME RESULTS DIFFER, see above'}"
          f" ({len(runs)} runs, {minutes:.1f} min). Details: "
          f"{(OUTPUT / 'comparison.csv').relative_to(ROOT)}")
    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
