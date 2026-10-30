"""Train the sepsis transformer and write evaluator-ready predictions.

Pipeline:
  1. Build the training set from A_train (optionally a patient subset, chosen
     with the same rule as the baselines' --train-frac) and the validation
     set from A_val.
  2. Train with class-weighted BCE (pos_weight from the full A_train label
     counts, as in the baselines), AdamW, and early stopping on A_val AUPRC.
  3. Reload the best checkpoint and run a causality check: perturbing every
     triplet outside a sample's window (later hours, earlier hours, other
     patients) must leave its prediction unchanged.
  4. Write results/predictions/<model>_<split>.csv for A_val, A_test and
     B_test (one row per row of labels_<split>.parquet) and evaluate them,
     A_val first so it sets the threshold.

Outputs:
  checkpoints/<model>.pt                      best model (gitignored)
  results/metrics/<model>_history.json        per-epoch losses and A_val metrics
  results/metrics/<model>_run.json            run settings and summary
  results/metrics/<model>_summary.csv         test metrics per split
  results/figures/<model>_loss.png            loss and A_val AUPRC curves

Usage (from the repo root):
  python -m src.models.train_transformer                                   # full run
  python -m src.models.train_transformer --train-frac 0.05 --max-epochs 1  # smoke run
  python -m src.models.train_transformer --overfit-batches 2               # overfit check only
"""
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
from torch.utils.data import DataLoader

from src.eval.evaluate import evaluate
from src.models.dataset import PROCESSED, TripletWindowDataset, collate_batch
from src.models.transformer import CONFIG_PATH, SepsisTransformer, load_config


ROOT = Path(__file__).resolve().parents[2]
PREDICTIONS = ROOT / "results" / "predictions"
METRICS = ROOT / "results" / "metrics"
FIGURES = ROOT / "results" / "figures"
CHECKPOINTS = ROOT / "checkpoints"

EVAL_SPLITS = ["A_val", "A_test", "B_test"]
INPUT_KEYS = ("var", "val", "time", "mask", "static")
INFERENCE_BATCH_SIZE = 256
GRAD_CLIP_NORM = 1.0


# ---------------------------------------------------------------- setup

def select_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def choose_training_patients(fraction):
    """Same patient-subset rule as src/baselines/train_baselines.py."""
    labels = pd.read_parquet(PROCESSED / "labels_A_train.parquet", columns=["patient_id"])
    patient_ids = np.array(sorted(labels["patient_id"].unique()))
    if fraction == 1:
        return None, len(patient_ids)
    count = max(1, int(round(len(patient_ids) * fraction)))
    selected = np.random.default_rng(42).choice(patient_ids, size=count, replace=False)
    return selected, count


def full_train_class_counts():
    y = pd.read_parquet(PROCESSED / "labels_A_train.parquet", columns=["y"])["y"].to_numpy()
    positives = int(y.sum())
    return positives, len(y) - positives


def epoch_indices(dataset, negative_fraction, rng):
    """All positive samples plus a fraction of negatives, shuffled."""
    positives = np.flatnonzero(dataset.sample_y == 1)
    negatives = np.flatnonzero(dataset.sample_y == 0)
    if negative_fraction < 1:
        size = int(round(len(negatives) * negative_fraction))
        negatives = rng.choice(negatives, size=size, replace=False)
    indices = np.concatenate([positives, negatives])
    rng.shuffle(indices)
    return indices


def length_bucketed_batches(indices, lengths, batch_size, rng, chunk_batches=50):
    """Group samples of similar window length into batches to cut padding.

    The shuffled indices are cut into chunks of chunk_batches * batch_size,
    each chunk is sorted by window length and split into batches, and the
    batch order is shuffled. Attention cost grows with the square of the
    padded length, so this keeps most batches far below 512 positions.
    """
    batches = []
    chunk_size = batch_size * chunk_batches
    for start in range(0, len(indices), chunk_size):
        chunk = indices[start:start + chunk_size]
        chunk = chunk[np.argsort(lengths[chunk], kind="stable")]
        batches.extend(chunk[i:i + batch_size] for i in range(0, len(chunk), batch_size))
    return [batches[i].tolist() for i in rng.permutation(len(batches))]


# ---------------------------------------------------------------- model calls

def forward(model, batch, device):
    return model(*(batch[key].to(device) for key in INPUT_KEYS))


def sigmoid(logits):
    return np.clip(0.5 * (1.0 + np.tanh(0.5 * logits)), 0.0, 1.0)


def weighted_bce(logits, targets, pos_weight):
    return nn.functional.binary_cross_entropy_with_logits(
        torch.as_tensor(logits, dtype=torch.float64),
        torch.as_tensor(targets, dtype=torch.float64),
        pos_weight=torch.tensor(pos_weight, dtype=torch.float64),
    ).item()


@torch.no_grad()
def predict_logits(model, dataset, device, num_workers=0):
    model.eval()
    # Sort by window length so each batch pads to a similar length.
    order = np.argsort(dataset.window_lengths(), kind="stable")
    batches = [order[i:i + INFERENCE_BATCH_SIZE].tolist()
               for i in range(0, len(order), INFERENCE_BATCH_SIZE)]
    loader = DataLoader(
        dataset,
        batch_sampler=batches,
        collate_fn=collate_batch,
        num_workers=num_workers,
    )
    logits = np.empty(len(dataset), dtype=np.float64)
    for batch in loader:
        logits[batch["index"].numpy()] = forward(model, batch, device).float().cpu().numpy()
    if not np.isfinite(logits).all():
        raise ValueError(f"Model produced NaN or infinite logits on {dataset.split}.")
    return logits


def train_one_epoch(model, loader, optimizer, loss_fn, device, max_batches=None):
    model.train()
    total_loss = 0.0
    seen = 0
    started = time.monotonic()
    total_batches = len(loader) if max_batches is None else min(len(loader), max_batches)
    for step, batch in enumerate(loader):
        if max_batches is not None and step >= max_batches:
            break
        if step and step % 100 == 0:
            print(f"  batch {step}/{total_batches}: mean loss so far={total_loss / max(seen, 1):.4f}, "
                  f"elapsed={time.monotonic() - started:.0f}s", flush=True)
        targets = batch["y"].to(device)
        loss = loss_fn(forward(model, batch, device), targets)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM)
        optimizer.step()
        total_loss += loss.item() * len(targets)
        seen += len(targets)
    return total_loss / max(seen, 1), seen


# ---------------------------------------------------------------- checks

def overfit_check(dataset, config, device, num_batches, steps):
    """Train a dropout-free model on a few fixed batches until loss is near 0."""
    batch_size = config["training"]["batch_size"]
    rng = np.random.default_rng(config["training"]["seed"])
    nonempty = dataset.window_lengths() > 0
    positives = np.flatnonzero((dataset.sample_y == 1) & nonempty)
    negatives = np.flatnonzero((dataset.sample_y == 0) & nonempty)
    total = num_batches * batch_size
    n_pos = min(len(positives), total // 2)
    picks = np.concatenate([
        rng.choice(positives, size=n_pos, replace=False),
        rng.choice(negatives, size=total - n_pos, replace=False),
    ])
    rng.shuffle(picks)
    batches = [collate_batch([dataset[i] for i in chunk])
               for chunk in np.array_split(picks, num_batches)]

    model = SepsisTransformer.from_config(dict(config["model"], dropout=0.0)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    loss_fn = nn.BCEWithLogitsLoss()
    print(f"overfit check: {num_batches} batches x {batch_size} samples "
          f"({n_pos} positive), {steps} steps, dropout=0, unweighted BCE")
    model.train()
    for step in range(1, steps + 1):
        batch = batches[(step - 1) % num_batches]
        loss = loss_fn(forward(model, batch, device), batch["y"].to(device))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step % 50 == 0 or step == 1:
            print(f"  step {step}: loss={loss.item():.5f}")

    model.eval()
    with torch.no_grad():
        final = np.mean([
            loss_fn(forward(model, batch, device), batch["y"].to(device)).item()
            for batch in batches
        ])
    status = "PASS" if final < 0.05 else "CHECK"
    print(f"overfit check final loss={final:.5f} [{status}]")
    return final


@torch.no_grad()
def causality_check(model, dataset, device, samples, seed=42):
    """Perturb all triplets outside each sample's window; prediction must not move.

    Also perturbs the window itself, to confirm the check is sensitive.
    """
    model.eval()
    rng = np.random.default_rng(seed)
    candidates = np.flatnonzero(dataset.window_lengths() > 0)
    picks = rng.choice(candidates, size=min(samples, len(candidates)), replace=False)

    def predict_one(index):
        return forward(model, collate_batch([dataset[index]]), device).item()

    original = dataset.trip_val
    max_outside_change = 0.0
    inside_changed = 0
    try:
        for index in picks:
            base = predict_one(index)
            lo, hi = dataset.lo[index], dataset.hi[index]
            perturbed = original.copy()
            perturbed[hi:] += 5.0   # later hours of this patient, and later patients
            perturbed[:lo] += 5.0   # older hours of this patient, and earlier patients
            dataset.trip_val = perturbed
            outside = predict_one(index)
            perturbed[lo:hi] += 5.0  # now change the window itself
            inside = predict_one(index)
            dataset.trip_val = original
            max_outside_change = max(max_outside_change, abs(outside - base))
            inside_changed += int(abs(inside - base) > 1e-6)
    finally:
        dataset.trip_val = original

    passed = max_outside_change < 1e-5
    result = {
        "samples": int(len(picks)),
        "max_change_from_outside_window": float(max_outside_change),
        "fraction_changed_by_inside_window": inside_changed / max(len(picks), 1),
        "passed": bool(passed),
    }
    print(f"causality check on {dataset.split}: samples={result['samples']}, "
          f"max change from data outside the window={max_outside_change:.2e}, "
          f"changed by data inside the window={result['fraction_changed_by_inside_window']:.1%} "
          f"[{'PASS' if passed else 'FAIL'}]")
    return result


# ---------------------------------------------------------------- outputs

def write_predictions(model_name, split, dataset, probabilities):
    frame = dataset.labels.rename(columns={"y": "y_true"})[["patient_id", "hour", "y_true"]].copy()
    frame["y_true"] = frame["y_true"].astype(int)
    frame["y_prob"] = probabilities
    path = PREDICTIONS / f"{model_name}_{split}.csv"
    frame.to_csv(path, index=False)
    print(f"{path.name}: rows={len(frame)}")


def plot_history(history, path):
    epochs = [row["epoch"] for row in history]
    fig, (loss_axis, auprc_axis) = plt.subplots(1, 2, figsize=(11, 4))
    loss_axis.plot(epochs, [row["train_loss"] for row in history], marker="o", label="Train (A_train)")
    loss_axis.plot(epochs, [row["val_loss"] for row in history], marker="o", label="Validation (A_val)")
    loss_axis.set_xlabel("Epoch")
    loss_axis.set_ylabel("Class-weighted BCE loss")
    loss_axis.legend()
    auprc_axis.plot(epochs, [row["val_auprc"] for row in history], marker="o")
    auprc_axis.set_xlabel("Epoch")
    auprc_axis.set_ylabel("A_val AUPRC")
    for axis in (loss_axis, auprc_axis):
        axis.set_xticks(epochs)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


# ---------------------------------------------------------------- main

def main():
    parser = argparse.ArgumentParser(description="Train the sepsis transformer.")
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument("--train-frac", type=float, default=1.0,
                        help="Fraction of A_train patients to train on (same rule as the baselines).")
    parser.add_argument("--max-epochs", type=int, default=None, help="Override training.max_epochs.")
    parser.add_argument("--negative-fraction", type=float, default=None,
                        help="Override training.negative_fraction (share of negative hours sampled per epoch).")
    parser.add_argument("--max-train-batches", type=int, default=None,
                        help="Stop each epoch after this many batches (smoke tests).")
    parser.add_argument("--overfit-batches", type=int, default=0,
                        help="Only run the overfit check on this many batches, then exit.")
    parser.add_argument("--overfit-steps", type=int, default=500)
    parser.add_argument("--causality-samples", type=int, default=200)
    parser.add_argument("--model-name", default="transformer")
    args = parser.parse_args()
    if not 0 < args.train_frac <= 1:
        raise ValueError("--train-frac must be in the interval (0, 1].")

    config = load_config(args.config)
    training = config["training"]
    if args.max_epochs is not None:
        training["max_epochs"] = args.max_epochs
    if args.negative_fraction is not None:
        training["negative_fraction"] = args.negative_fraction
    if not 0 < training["negative_fraction"] <= 1:
        raise ValueError("negative_fraction must be in the interval (0, 1].")

    total_started = time.monotonic()
    set_seed(training["seed"])
    device = select_device()
    print(f"device={device}, torch={torch.__version__}")
    for folder in (PREDICTIONS, METRICS, FIGURES, CHECKPOINTS):
        folder.mkdir(parents=True, exist_ok=True)

    train_patients, patient_count = choose_training_patients(args.train_frac)
    train_set = TripletWindowDataset("A_train", patient_ids=train_patients)
    print(f"A_train: fraction={args.train_frac}, patients={patient_count}, samples={len(train_set)}, "
          f"positives={int(train_set.sample_y.sum())}")

    if args.overfit_batches:
        overfit_check(train_set, config, device, args.overfit_batches, args.overfit_steps)
        return

    val_set = TripletWindowDataset("A_val")
    positives, negatives = full_train_class_counts()
    negative_fraction = training["negative_fraction"]
    pos_weight = negatives * negative_fraction / positives
    print(f"full A_train: positives={positives}, negatives={negatives}, "
          f"negative_fraction={negative_fraction}, pos_weight={pos_weight:.4f}")

    model = SepsisTransformer.from_config(config["model"]).to(device)
    print(f"parameters={sum(p.numel() for p in model.parameters())}")
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=training["learning_rate"], weight_decay=training["weight_decay"]
    )
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight, device=device))
    checkpoint_path = CHECKPOINTS / f"{args.model_name}.pt"
    history_path = METRICS / f"{args.model_name}_history.json"

    rng = np.random.default_rng(training["seed"])
    history = []
    best_auprc = -np.inf
    best_epoch = 0
    epochs_without_improvement = 0

    for epoch in range(1, training["max_epochs"] + 1):
        epoch_started = time.monotonic()
        loader = DataLoader(
            train_set,
            batch_sampler=length_bucketed_batches(
                epoch_indices(train_set, negative_fraction, rng),
                train_set.window_lengths(),
                training["batch_size"],
                rng,
            ),
            collate_fn=collate_batch,
            num_workers=training["num_workers"],
        )
        train_loss, seen = train_one_epoch(
            model, loader, optimizer, loss_fn, device, args.max_train_batches
        )
        train_seconds = time.monotonic() - epoch_started

        val_logits = predict_logits(model, val_set, device, training["num_workers"])
        val_prob = sigmoid(val_logits)
        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_samples": seen,
            "val_loss": weighted_bce(val_logits, val_set.sample_y, pos_weight),
            "val_auprc": float(average_precision_score(val_set.sample_y, val_prob)),
            "val_auroc": float(roc_auc_score(val_set.sample_y, val_prob)),
            "train_seconds": train_seconds,
            "epoch_seconds": time.monotonic() - epoch_started,
        }
        history.append(row)
        improved = row["val_auprc"] > best_auprc
        if improved:
            best_auprc, best_epoch = row["val_auprc"], epoch
            epochs_without_improvement = 0
            torch.save(
                {"state_dict": model.state_dict(), "config": config,
                 "epoch": epoch, "val_auprc": best_auprc},
                checkpoint_path,
            )
        else:
            epochs_without_improvement += 1
        write_json(history_path, history)
        print(f"epoch {epoch}: train_loss={train_loss:.4f} val_loss={row['val_loss']:.4f} "
              f"val_auprc={row['val_auprc']:.4f} val_auroc={row['val_auroc']:.4f} "
              f"samples={seen} seconds={row['epoch_seconds']:.1f}"
              f"{' (best, saved)' if improved else ''}")
        if epochs_without_improvement >= training["patience"]:
            print(f"early stopping: no A_val AUPRC improvement for {training['patience']} epochs")
            break

    plot_history(history, FIGURES / f"{args.model_name}_loss.png")

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["state_dict"])
    print(f"loaded best checkpoint from epoch {best_epoch} (A_val AUPRC={best_auprc:.4f})")

    causality = causality_check(model, val_set, device, args.causality_samples)
    if not causality["passed"]:
        raise RuntimeError("Causality check failed; predictions were not written.")

    summary_rows = []
    for split in EVAL_SPLITS:
        dataset = val_set if split == "A_val" else TripletWindowDataset(split)
        probabilities = sigmoid(predict_logits(model, dataset, device, training["num_workers"]))
        write_predictions(args.model_name, split, dataset, probabilities)
        metrics = evaluate(args.model_name, split)
        print(f"{args.model_name} {split}: AUROC={metrics['auroc']:.6f}, "
              f"AUPRC={metrics['auprc']:.6f}, utility={metrics['normalized_utility']:.6f}")
        summary_rows.append({
            "model": args.model_name,
            "split": split,
            "auroc": metrics["auroc"],
            "auprc": metrics["auprc"],
            "precision": metrics["precision"],
            "recall": metrics["recall"],
            "f1": metrics["f1"],
            "utility": metrics["normalized_utility"],
            "threshold": metrics["threshold"],
        })

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(METRICS / f"{args.model_name}_summary.csv", index=False)
    write_json(METRICS / f"{args.model_name}_run.json", {
        "device": str(device),
        "torch_version": torch.__version__,
        "config": config,
        "train_frac": args.train_frac,
        "train_patients": patient_count,
        "train_samples": len(train_set),
        "max_train_batches": args.max_train_batches,
        "pos_weight": pos_weight,
        "grad_clip_norm": GRAD_CLIP_NORM,
        "epochs_run": len(history),
        "best_epoch": best_epoch,
        "best_val_auprc": best_auprc,
        "causality_check": causality,
        "total_seconds": time.monotonic() - total_started,
    })
    print(summary.to_string(index=False))
    print(f"total_runtime_seconds={time.monotonic() - total_started:.1f}")


if __name__ == "__main__":
    main()