"""Train a causal 48-hour LSTM baseline on the preprocessed hourly grid."""
import argparse
import json
import random
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence

from src.eval.evaluate import evaluate


ROOT = Path(__file__).resolve().parents[2]
PROCESSED = ROOT / "data" / "processed"
PREDICTIONS = ROOT / "results" / "predictions"
METRICS = ROOT / "results" / "metrics"
FIGURES = ROOT / "results" / "figures"
CHECKPOINTS = ROOT / "checkpoints"
EVAL_SPLITS = ["A_val", "A_test", "B_test"]

WINDOW_SIZE = 48
BATCH_SIZE = 256
HIDDEN_SIZE = 64
NUM_LAYERS = 2
DROPOUT = 0.2
GRAD_CLIP_NORM = 1.0


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def select_device(preferred):
    if preferred != "auto":
        return torch.device(preferred)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


class GridWindows:
    """A split stored as float32 rows with vectorized fixed-window batching."""

    def __init__(self, split):
        self.split = split
        frame = pd.read_parquet(PROCESSED / f"grid_{split}.parquet")
        self.feature_names = [
            column
            for column in frame.columns
            if column not in {"patient_id", "hour", "y", "ICULOS"}
        ]
        if len(self.feature_names) != 105:
            raise ValueError(
                f"{split} has {len(self.feature_names)} features; expected 105."
            )

        patient_ids = frame["patient_id"].to_numpy(copy=True)
        hours = frame["hour"].to_numpy(dtype=np.int64, copy=True)
        if len(frame) > 1:
            out_of_order = (patient_ids[1:] < patient_ids[:-1]) | (
                (patient_ids[1:] == patient_ids[:-1])
                & (hours[1:] <= hours[:-1])
            )
            if np.any(out_of_order):
                raise ValueError(
                    f"{split} is not sorted by patient_id then hour."
                )

        new_patient = np.r_[True, patient_ids[1:] != patient_ids[:-1]]
        starts = np.flatnonzero(new_patient)
        group_sizes = np.diff(np.r_[starts, len(frame)])
        first_rows = np.repeat(starts, group_sizes)
        expected_hours = np.arange(len(frame), dtype=np.int64) - first_rows
        if not np.array_equal(hours, expected_hours):
            bad = int(np.flatnonzero(hours != expected_hours)[0])
            raise ValueError(
                f"{split} patient hours are not contiguous from zero at row {bad}."
            )

        self.patient_ids = patient_ids
        self.hours = hours
        self.y = frame["y"].to_numpy(dtype=np.float32, copy=True)
        self.features = (
            frame[self.feature_names]
            .fillna(0)
            .to_numpy(dtype=np.float32, copy=True)
        )
        self.first_rows = first_rows
        self.lengths = np.minimum(hours + 1, WINDOW_SIZE).astype(np.int64)

    def __len__(self):
        return len(self.y)

    def window_bounds(self, indices):
        indices = np.asarray(indices, dtype=np.int64)
        lo = np.maximum(self.first_rows[indices], indices - WINDOW_SIZE + 1)
        return lo, indices + 1

    def build_batch(self, indices):
        """Right-pad windows to 48 using vectorized NumPy advanced indexing."""
        indices = np.asarray(indices, dtype=np.int64)
        lo, _ = self.window_bounds(indices)
        lengths = indices - lo + 1
        offsets = np.arange(WINDOW_SIZE, dtype=np.int64)[None, :]
        valid = offsets < lengths[:, None]
        source_rows = lo[:, None] + offsets
        source_rows = np.minimum(source_rows, indices[:, None])
        windows = np.zeros(
            (len(indices), WINDOW_SIZE, self.features.shape[1]),
            dtype=np.float32,
        )
        windows[valid] = self.features[source_rows[valid]]
        return (
            torch.from_numpy(windows),
            torch.from_numpy(lengths),
            torch.from_numpy(self.y[indices]),
            indices,
        )

    def prediction_frame(self, probabilities):
        return pd.DataFrame(
            {
                "patient_id": self.patient_ids,
                "hour": self.hours,
                "y_true": self.y.astype(int),
                "y_prob": probabilities,
            }
        )


class SepsisLSTM(nn.Module):
    def __init__(self, input_size, dropout=DROPOUT):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=HIDDEN_SIZE,
            num_layers=NUM_LAYERS,
            dropout=dropout,
            batch_first=True,
        )
        self.head = nn.Linear(HIDDEN_SIZE, 1)

    def forward(self, windows, lengths):
        packed = pack_padded_sequence(
            windows,
            lengths.cpu(),
            batch_first=True,
            enforce_sorted=False,
        )
        _, (hidden, _) = self.lstm(packed)
        return self.head(hidden[-1]).squeeze(1)


def choose_training_indices(data, fraction):
    patient_ids = np.array(sorted(np.unique(data.patient_ids)))
    if fraction == 1:
        selected = patient_ids
    else:
        count = max(1, int(round(len(patient_ids) * fraction)))
        selected = np.random.default_rng(42).choice(
            patient_ids,
            size=count,
            replace=False,
        )
    indices = np.flatnonzero(np.isin(data.patient_ids, selected))
    return indices, len(selected)


def full_class_counts(data):
    positives = int(data.y.sum())
    return positives, len(data) - positives


def sigmoid(logits):
    return np.clip(0.5 * (1 + np.tanh(0.5 * logits)), 0, 1)


def batch_slices(indices, batch_size=BATCH_SIZE):
    return [
        indices[start : start + batch_size]
        for start in range(0, len(indices), batch_size)
    ]


def train_epoch(
    model,
    data,
    indices,
    optimizer,
    loss_fn,
    device,
    rng,
    max_batches,
):
    model.train()
    shuffled = np.array(indices, copy=True)
    rng.shuffle(shuffled)
    batches = batch_slices(shuffled)
    if max_batches is not None:
        batches = batches[:max_batches]

    total_loss = 0.0
    seen = 0
    segment_started = time.monotonic()
    segment_start = 0
    for step, batch_indices in enumerate(batches, start=1):
        windows, lengths, targets, _ = data.build_batch(batch_indices)
        windows = windows.to(device)
        targets = targets.to(device)
        logits = model(windows, lengths)
        loss = loss_fn(logits, targets)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM)
        optimizer.step()
        total_loss += loss.item() * len(batch_indices)
        seen += len(batch_indices)

        if step % 200 == 0 or step == len(batches):
            elapsed = time.monotonic() - segment_started
            segment_batches = step - segment_start
            seconds_per_200 = elapsed / segment_batches * 200
            print(
                f"  batches {step}/{len(batches)}: "
                f"segment_seconds={elapsed:.1f}, "
                f"seconds_per_200={seconds_per_200:.1f}, "
                f"mean_loss={total_loss / max(seen, 1):.4f}",
                flush=True,
            )
            segment_started = time.monotonic()
            segment_start = step
    return total_loss / max(seen, 1), seen


@torch.no_grad()
def predict_logits(model, data, device):
    model.eval()
    logits = np.empty(len(data), dtype=np.float64)
    all_indices = np.arange(len(data), dtype=np.int64)
    for batch_indices in batch_slices(all_indices):
        windows, lengths, _, indices = data.build_batch(batch_indices)
        logits[indices] = (
            model(windows.to(device), lengths).float().cpu().numpy()
        )
    if not np.isfinite(logits).all():
        raise ValueError(
            f"Model produced NaN or infinite logits on {data.split}."
        )
    return logits


def validation_metrics(model, data, device, pos_weight):
    logits = predict_logits(model, data, device)
    probabilities = sigmoid(logits)
    loss = nn.functional.binary_cross_entropy_with_logits(
        torch.from_numpy(logits),
        torch.from_numpy(data.y).to(dtype=torch.float64),
        pos_weight=torch.tensor(pos_weight, dtype=torch.float64),
    ).item()
    return (
        logits,
        probabilities,
        loss,
        float(average_precision_score(data.y, probabilities)),
        float(roc_auc_score(data.y, probabilities)),
    )


def overfit_check(data, device, num_batches, seed):
    rng = np.random.default_rng(seed)
    positives = np.flatnonzero(data.y == 1)
    negatives = np.flatnonzero(data.y == 0)
    total = num_batches * BATCH_SIZE
    positive_count = total // 2
    picks = np.concatenate(
        [
            rng.choice(positives, size=positive_count, replace=False),
            rng.choice(
                negatives,
                size=total - positive_count,
                replace=False,
            ),
        ]
    )
    rng.shuffle(picks)
    fixed_batches = [
        data.build_batch(chunk)
        for chunk in np.array_split(picks, num_batches)
    ]

    model = SepsisLSTM(len(data.feature_names), dropout=0).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    loss_fn = nn.BCEWithLogitsLoss()
    print(
        f"overfit check: {num_batches} batches x {BATCH_SIZE} samples, "
        f"{positive_count} positive, 500 steps, dropout=0",
        flush=True,
    )
    model.train()
    for step in range(1, 501):
        windows, lengths, targets, _ = fixed_batches[
            (step - 1) % num_batches
        ]
        logits = model(windows.to(device), lengths)
        loss = loss_fn(logits, targets.to(device))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step == 1 or step % 50 == 0:
            print(f"  step {step}: loss={loss.item():.5f}", flush=True)

    model.eval()
    with torch.no_grad():
        final_loss = np.mean(
            [
                loss_fn(
                    model(windows.to(device), lengths),
                    targets.to(device),
                ).item()
                for windows, lengths, targets, _ in fixed_batches
            ]
        )
    passed = final_loss < 0.05
    print(
        f"overfit check final loss={final_loss:.5f} "
        f"[{'PASS' if passed else 'FAIL'}]",
        flush=True,
    )
    if not passed:
        raise RuntimeError("Overfit check failed.")


@torch.no_grad()
def causality_check(model, data, device, samples, seed):
    model.eval()
    rng = np.random.default_rng(seed)
    picks = rng.choice(
        len(data),
        size=min(samples, len(data)),
        replace=False,
    )
    original = data.features.copy()
    max_outside_change = 0.0
    inside_changed = 0
    try:
        for index in picks:
            data.features[:] = original
            windows, lengths, _, _ = data.build_batch([index])
            base = sigmoid(
                model(windows.to(device), lengths).cpu().numpy()
            )[0]
            lo, hi = data.window_bounds([index])

            data.features[:] = original
            data.features += 5.0
            data.features[lo[0] : hi[0]] = original[lo[0] : hi[0]]
            windows, lengths, _, _ = data.build_batch([index])
            outside = sigmoid(
                model(windows.to(device), lengths).cpu().numpy()
            )[0]

            data.features[lo[0] : hi[0]] += 5.0
            windows, lengths, _, _ = data.build_batch([index])
            inside = sigmoid(
                model(windows.to(device), lengths).cpu().numpy()
            )[0]
            max_outside_change = max(
                max_outside_change,
                abs(float(outside - base)),
            )
            inside_changed += int(abs(float(inside - base)) > 1e-6)
    finally:
        data.features[:] = original

    fraction_inside_changed = inside_changed / max(len(picks), 1)
    passed = (
        max_outside_change < 1e-5
        and inside_changed == len(picks)
    )
    result = {
        "samples": int(len(picks)),
        "max_change_from_outside_window": float(max_outside_change),
        "fraction_changed_by_inside_window": float(
            fraction_inside_changed
        ),
        "passed": bool(passed),
    }
    print(
        f"causality check on {data.split}: samples={len(picks)}, "
        f"max outside change={max_outside_change:.2e}, "
        f"changed by inside window={fraction_inside_changed:.1%} "
        f"[{'PASS' if passed else 'FAIL'}]",
        flush=True,
    )
    return result


def write_json(path, data):
    path.write_text(
        json.dumps(data, indent=2) + "\n",
        encoding="utf-8",
    )


def plot_history(history, path):
    epochs = [row["epoch"] for row in history]
    fig, (loss_axis, auprc_axis) = plt.subplots(
        1, 2, figsize=(11, 4)
    )
    loss_axis.plot(
        epochs,
        [row["train_loss"] for row in history],
        marker="o",
        label="Train (A_train)",
    )
    loss_axis.plot(
        epochs,
        [row["val_loss"] for row in history],
        marker="o",
        label="Validation (A_val)",
    )
    loss_axis.set_xlabel("Epoch")
    loss_axis.set_ylabel("Class-weighted BCE loss")
    loss_axis.legend()
    auprc_axis.plot(
        epochs,
        [row["val_auprc"] for row in history],
        marker="o",
    )
    auprc_axis.set_xlabel("Epoch")
    auprc_axis.set_ylabel("A_val AUPRC")
    for axis in (loss_axis, auprc_axis):
        axis.set_xticks(epochs)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train the causal hourly-grid LSTM baseline."
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model-name", default="lstm")
    parser.add_argument("--train-frac", type=float, default=1.0)
    parser.add_argument(
        "--eval-splits",
        nargs="+",
        choices=EVAL_SPLITS,
        default=EVAL_SPLITS,
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cuda", "cpu"],
        default="auto",
    )
    parser.add_argument("--cpu-threads", type=int, default=None)
    parser.add_argument("--max-epochs", type=int, default=30)
    parser.add_argument("--max-train-batches", type=int, default=None)
    parser.add_argument("--overfit-batches", type=int, default=0)
    parser.add_argument("--causality-samples", type=int, default=200)
    return parser.parse_args()


def main():
    args = parse_args()
    eval_splits = [
        split for split in EVAL_SPLITS if split in args.eval_splits
    ]
    if "A_val" not in eval_splits:
        raise ValueError(
            "--eval-splits must include A_val, which sets the threshold."
        )
    if not 0 < args.train_frac <= 1:
        raise ValueError("--train-frac must be in the interval (0, 1].")
    if args.cpu_threads is not None:
        torch.set_num_threads(args.cpu_threads)

    total_started = time.monotonic()
    set_seed(args.seed)
    device = select_device(args.device)
    print(
        f"device={device}, torch={torch.__version__}, "
        f"cpu_threads={torch.get_num_threads()}, "
        f"model_name={args.model_name}, seed={args.seed}",
        flush=True,
    )
    for folder in (PREDICTIONS, METRICS, FIGURES, CHECKPOINTS):
        folder.mkdir(parents=True, exist_ok=True)

    train_data = GridWindows("A_train")
    train_indices, patient_count = choose_training_indices(
        train_data,
        args.train_frac,
    )
    print(
        f"A_train: fraction={args.train_frac}, patients={patient_count}, "
        f"samples={len(train_indices)}, "
        f"positives={int(train_data.y[train_indices].sum())}, "
        f"features={len(train_data.feature_names)}",
        flush=True,
    )

    if args.overfit_batches:
        overfit_check(
            train_data,
            device,
            args.overfit_batches,
            args.seed,
        )
        return

    val_data = GridWindows("A_val")
    positives, negatives = full_class_counts(train_data)
    pos_weight = negatives / positives
    print(
        f"full A_train: positives={positives}, negatives={negatives}, "
        f"pos_weight={pos_weight:.6f}",
        flush=True,
    )

    model = SepsisLSTM(len(train_data.feature_names)).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1e-3,
        weight_decay=0.01,
    )
    loss_fn = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(pos_weight, device=device)
    )
    checkpoint_path = CHECKPOINTS / f"{args.model_name}.pt"
    history_path = METRICS / f"{args.model_name}_history.json"
    history = []
    best_auprc = -np.inf
    best_epoch = 0
    epochs_without_improvement = 0
    rng = np.random.default_rng(args.seed)

    for epoch in range(1, args.max_epochs + 1):
        epoch_started = time.monotonic()
        train_loss, seen = train_epoch(
            model,
            train_data,
            train_indices,
            optimizer,
            loss_fn,
            device,
            rng,
            args.max_train_batches,
        )
        _, _, val_loss, val_auprc, val_auroc = validation_metrics(
            model,
            val_data,
            device,
            pos_weight,
        )
        row = {
            "epoch": epoch,
            "train_loss": float(train_loss),
            "train_samples": int(seen),
            "val_loss": float(val_loss),
            "val_auprc": val_auprc,
            "val_auroc": val_auroc,
            "seconds": time.monotonic() - epoch_started,
        }
        history.append(row)
        improved = val_auprc > best_auprc
        if improved:
            best_auprc = val_auprc
            best_epoch = epoch
            epochs_without_improvement = 0
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "input_size": len(train_data.feature_names),
                    "epoch": epoch,
                    "val_auprc": best_auprc,
                },
                checkpoint_path,
            )
        else:
            epochs_without_improvement += 1
        write_json(history_path, history)
        print(
            f"epoch {epoch}: train_loss={train_loss:.4f} "
            f"val_loss={val_loss:.4f} val_auprc={val_auprc:.4f} "
            f"val_auroc={val_auroc:.4f} seconds={row['seconds']:.1f}"
            f"{' (best, saved)' if improved else ''}",
            flush=True,
        )
        if epochs_without_improvement >= 3:
            print(
                "early stopping: no A_val AUPRC improvement for 3 epochs",
                flush=True,
            )
            break

    plot_history(
        history,
        FIGURES / f"{args.model_name}_loss.png",
    )
    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True,
    )
    model.load_state_dict(checkpoint["state_dict"])
    print(
        f"loaded best checkpoint from epoch {best_epoch} "
        f"(A_val AUPRC={best_auprc:.4f})",
        flush=True,
    )

    causality = causality_check(
        model,
        val_data,
        device,
        args.causality_samples,
        args.seed,
    )
    if not causality["passed"]:
        raise RuntimeError(
            "Causality check failed; predictions were not written."
        )

    summary_rows = []
    for split in eval_splits:
        data = val_data if split == "A_val" else GridWindows(split)
        probabilities = sigmoid(predict_logits(model, data, device))
        prediction_path = (
            PREDICTIONS / f"{args.model_name}_{split}.csv"
        )
        data.prediction_frame(probabilities).to_csv(
            prediction_path,
            index=False,
        )
        print(
            f"{prediction_path.name}: rows={len(data)}",
            flush=True,
        )
        metrics = evaluate(args.model_name, split)
        print(
            f"{args.model_name} {split}: "
            f"AUROC={metrics['auroc']:.6f}, "
            f"AUPRC={metrics['auprc']:.6f}, "
            f"utility={metrics['normalized_utility']:.6f}",
            flush=True,
        )
        summary_rows.append(
            {
                "model": args.model_name,
                "split": split,
                "auroc": metrics["auroc"],
                "auprc": metrics["auprc"],
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "f1": metrics["f1"],
                "utility": metrics["normalized_utility"],
                "threshold": metrics["threshold"],
            }
        )

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(
        METRICS / f"{args.model_name}_summary.csv",
        index=False,
    )
    run = {
        "model_name": args.model_name,
        "seed": args.seed,
        "device": str(device),
        "torch_version": torch.__version__,
        "cpu_threads": torch.get_num_threads(),
        "train_frac": args.train_frac,
        "train_patients": patient_count,
        "train_samples": len(train_indices),
        "eval_splits": eval_splits,
        "max_epochs": args.max_epochs,
        "max_train_batches": args.max_train_batches,
        "batch_size": BATCH_SIZE,
        "window_size": WINDOW_SIZE,
        "input_size": len(train_data.feature_names),
        "hidden_size": HIDDEN_SIZE,
        "num_layers": NUM_LAYERS,
        "dropout": DROPOUT,
        "learning_rate": 1e-3,
        "weight_decay": 0.01,
        "pos_weight": pos_weight,
        "grad_clip_norm": GRAD_CLIP_NORM,
        "epochs_run": len(history),
        "best_epoch": best_epoch,
        "best_val_auprc": best_auprc,
        "causality_check": causality,
        "total_seconds": time.monotonic() - total_started,
    }
    write_json(METRICS / f"{args.model_name}_run.json", run)
    print(summary.to_string(index=False), flush=True)
    print(
        f"total_runtime_seconds={time.monotonic() - total_started:.1f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
