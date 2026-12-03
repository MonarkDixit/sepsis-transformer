"""Running time: training cost and prediction latency (proposal metric).

Training time comes from the logs every run already wrote on the training
machine (results/metrics/<model>_run.json and _history.json): seconds per
epoch, epochs run and total wall time including evaluation, averaged over
the seed runs of each model family.

Prediction time is measured here, on this machine's CPU, for each neural
model whose checkpoint is in checkpoints/: milliseconds per patient-hour when
scoring a whole split in batches of 256, and single-request latency (one
patient-hour at a time, as a live bedside system would score it). Window
building is included, model loading is not.

Outputs:
  results/analysis/training_time.csv
  results/analysis/prediction_time.csv

Usage: python -m src.analysis.running_time [--split A_test] [--samples 20000]
"""
import argparse
import json
import platform
import re
import time

import numpy as np
import pandas as pd
import torch

from src.analysis.common import METRICS, ROOT, display_name, write_csv
from src.models.dataset import TripletWindowDataset
from src.models.grid_dataset import GridWindowDataset
from src.models.transformer import SepsisTransformer

CHECKPOINTS = ROOT / "checkpoints"
FAMILIES = ["lstm", "transformer", "transformer_L1", "transformer_notime", "transformer_grid"]
BATCH_SIZE = 256


def training_times():
    rows = []
    for family in FAMILIES:
        pattern = re.compile(rf"^{re.escape(family)}_seed(\d+)_run\.json$")
        for path in sorted(METRICS.glob(f"{family}_seed*_run.json")):
            match = pattern.match(path.name)
            if not match:
                continue
            run = json.loads(path.read_text(encoding="utf-8"))
            history_path = METRICS / path.name.replace("_run.json", "_history.json")
            history = json.loads(history_path.read_text(encoding="utf-8"))
            epoch_seconds = [row.get("epoch_seconds", row.get("seconds")) for row in history]
            train_seconds = [row.get("train_seconds", row.get("seconds")) for row in history]
            rows.append({
                "family": family, "seed": int(match.group(1)),
                "device": run.get("device"),
                "parameters": run.get("parameters"),
                "epochs_run": len(history),
                "train_seconds_per_epoch": float(np.mean(train_seconds)),
                "epoch_seconds_with_validation": float(np.mean(epoch_seconds)),
                "total_minutes": run["total_seconds"] / 60,
            })
    runs = pd.DataFrame(rows)
    if runs.empty:
        return runs
    summary = runs.groupby("family", sort=False).agg(
        runs=("seed", "size"), device=("device", "first"), parameters=("parameters", "first"),
        epochs_run=("epochs_run", "mean"),
        train_seconds_per_epoch=("train_seconds_per_epoch", "mean"),
        epoch_seconds_with_validation=("epoch_seconds_with_validation", "mean"),
        total_minutes=("total_minutes", "mean"),
    ).reset_index()
    summary["model"] = summary["family"].map(display_name)
    return summary


def lstm_scorer(path, split):
    from src.baselines.train_lstm import GridWindows, SepsisLSTM
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = SepsisLSTM(checkpoint["input_size"], dropout=0.0).eval()
    model.load_state_dict(checkpoint["state_dict"])
    data = GridWindows(split)

    def score(indices):
        windows, lengths, _, _ = data.build_batch(indices)
        return model(windows, lengths)

    parameters = sum(p.numel() for p in model.parameters())
    return score, len(data), parameters


def transformer_scorer(path, split):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    config = checkpoint["config"]["model"]
    model = SepsisTransformer.from_config(config).eval()
    model.load_state_dict(checkpoint["state_dict"])
    grid = config.get("input_mode", "triplet") == "grid"
    dataset = (GridWindowDataset if grid else TripletWindowDataset)(split)
    collate = dataset.collate if grid else None
    keys = ("features", "time", "mask", "static") if grid else ("var", "val", "time", "mask", "static")
    if collate is None:
        from src.models.dataset import collate_batch as collate

    def score(indices):
        batch = collate([dataset[int(i)] for i in indices])
        return model(**{key: batch[key] for key in keys})

    parameters = sum(p.numel() for p in model.parameters())
    return score, len(dataset), parameters


@torch.inference_mode()
def time_scorer(score, size, samples, seed):
    rng = np.random.default_rng(seed)
    picks = np.sort(rng.choice(size, size=min(samples, size), replace=False))
    score(picks[:BATCH_SIZE])  # warm-up
    started = time.perf_counter()
    for start in range(0, len(picks), BATCH_SIZE):
        score(picks[start:start + BATCH_SIZE])
    batched_ms = (time.perf_counter() - started) / len(picks) * 1000

    singles = rng.choice(picks, size=min(300, len(picks)), replace=False)
    latencies = []
    for index in singles:
        started = time.perf_counter()
        score(np.array([index]))
        latencies.append((time.perf_counter() - started) * 1000)
    return batched_ms, float(np.median(latencies)), float(np.percentile(latencies, 95)), len(picks)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", default="A_test", choices=["A_val", "A_test", "B_test"])
    parser.add_argument("--samples", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=None)
    args = parser.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)

    training = training_times()

    machine = f"{platform.machine()} CPU, {platform.system()}, torch {torch.__version__}, " \
              f"{torch.get_num_threads()} threads"
    rows = []
    candidates = [("transformer_seed42", transformer_scorer), ("transformer_grid_seed42", transformer_scorer),
                  ("lstm_seed42", lstm_scorer)]
    for name, build in candidates:
        path = CHECKPOINTS / f"{name}.pt"
        if not path.exists():
            print(f"skipping {name}: {path.relative_to(ROOT)} not found")
            continue
        score, size, parameters = build(path, args.split)
        batched, median, p95, timed = time_scorer(score, size, args.samples, args.seed)
        rows.append({"family": name.rsplit("_seed", 1)[0], "model": display_name(name),
                     "checkpoint": path.name, "split": args.split,
                     "parameters": parameters, "patient_hours_timed": timed,
                     "batched_ms_per_patient_hour": batched,
                     "single_request_ms_median": median, "single_request_ms_p95": p95,
                     "machine": machine})
        print(f"{name}: {batched:.3f} ms per patient-hour batched; "
              f"single request median {median:.2f} ms (p95 {p95:.2f} ms)")
    if rows:
        write_csv(pd.DataFrame(rows), "prediction_time.csv")
    print(f"prediction timing machine: {machine}")

    if not training.empty:
        # Runs that did not log a parameter count (the LSTM) take it from the checkpoint.
        counted = {row["family"]: row["parameters"] for row in rows}
        missing = training["parameters"].isna()
        training.loc[missing, "parameters"] = training.loc[missing, "family"].map(counted)
        write_csv(training, "training_time.csv")
        print(training[["model", "runs", "device", "parameters", "epochs_run",
                        "train_seconds_per_epoch", "total_minutes"]].round(1).to_string(index=False))


if __name__ == "__main__":
    main()
