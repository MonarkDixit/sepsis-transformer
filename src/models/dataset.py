"""Windowed triplet dataset for the transformer.

Each sample is one patient-hour from labels_<split>.parquet, in that file's
row order. For patient p at hour t the input is every observed triplet of p
with hour in (t - 48, t], with time expressed relative to t (values in
[-47, 0]), plus p's static row. The absolute hour is never returned as a
feature (PROJECT_CONTEXT.md, decision 8). If a window holds more than 512
triplets, only the 512 most recent are kept.

Self-check (run from the repo root after preprocessing):
    python -m src.models.dataset --split A_val
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


ROOT = Path(__file__).resolve().parents[2]
PROCESSED = ROOT / "data" / "processed"

SPLITS = ("A_train", "A_val", "A_test", "B_test")
WINDOW_HOURS = 48
MAX_TRIPLETS = 512
PAD_MULTIPLE = 64
NUM_VARIABLES = 33
STATIC_COLUMNS = ["Age", "Gender", "Unit1", "Unit2", "Unit_missing", "HospAdmTime"]

# Triplets are sorted by (patient code, hour) and searched with a combined
# integer key: code * _KEY_STRIDE + hour. Hours must stay below the stride.
_KEY_STRIDE = 1 << 20


def _patient_codes(patient_ids, categories):
    codes = pd.Categorical(patient_ids, categories=categories).codes
    if (codes < 0).any():
        raise ValueError("Found patient IDs that are not in the static file.")
    return codes.astype(np.int64)


class TripletWindowDataset(Dataset):
    """One item per row of labels_<split>.parquet.

    Args:
        split: one of A_train, A_val, A_test, B_test.
        patient_ids: optional iterable of patient IDs to keep (for subsets).
        processed_dir: folder holding the processed parquet files.

    Attributes:
        labels: DataFrame (patient_id, hour, y) aligned with item indices.
            Prediction files should be built from the labels parquet itself,
            using these indices to place each probability.
    """

    def __init__(self, split, patient_ids=None, processed_dir=PROCESSED):
        if split not in SPLITS:
            raise ValueError(f"Unknown split {split!r}; expected one of {SPLITS}.")
        processed_dir = Path(processed_dir)
        self.split = split

        triplets = pd.read_parquet(processed_dir / f"triplets_{split}.parquet")
        static = pd.read_parquet(processed_dir / f"static_{split}.parquet")
        labels = pd.read_parquet(processed_dir / f"labels_{split}.parquet")

        if patient_ids is not None:
            keep = set(patient_ids)
            triplets = triplets[triplets["patient_id"].isin(keep)]
            static = static[static["patient_id"].isin(keep)]
            labels = labels[labels["patient_id"].isin(keep)]
            if labels.empty:
                raise ValueError("No label rows left after filtering patient_ids.")

        # Static features, one row per patient, indexed by patient code.
        if static["patient_id"].duplicated().any():
            raise ValueError("Static file has duplicate patient IDs.")
        categories = np.sort(static["patient_id"].unique())
        static = static.set_index("patient_id").loc[categories, STATIC_COLUMNS]
        self.static = static.to_numpy(dtype=np.float32)
        if not np.isfinite(self.static).all():
            raise ValueError("Static features contain NaN or infinite values.")

        # Triplets, sorted by patient, then hour, then variable.
        trip_code = _patient_codes(triplets["patient_id"].to_numpy(), categories)
        trip_hour = triplets["hour"].to_numpy(dtype=np.int64)
        trip_var = triplets["var_idx"].to_numpy(dtype=np.int64)
        trip_val = triplets["value"].to_numpy(dtype=np.float32)
        if len(trip_hour) and (trip_hour.min() < 0 or trip_hour.max() >= _KEY_STRIDE):
            raise ValueError("Triplet hours are out of the supported range.")
        if len(trip_var) and (trip_var.min() < 0 or trip_var.max() >= NUM_VARIABLES):
            raise ValueError(f"var_idx must be in [0, {NUM_VARIABLES - 1}].")
        if not np.isfinite(trip_val).all():
            raise ValueError("Triplet values contain NaN or infinite values.")

        order = np.lexsort((trip_var, trip_hour, trip_code))
        self.trip_hour = trip_hour[order]
        self.trip_var = trip_var[order]
        self.trip_val = trip_val[order]
        trip_key = trip_code[order] * _KEY_STRIDE + self.trip_hour

        # Samples, in labels-file order.
        self.labels = labels[["patient_id", "hour", "y"]].reset_index(drop=True)
        self.sample_code = _patient_codes(self.labels["patient_id"].to_numpy(), categories)
        self.sample_hour = self.labels["hour"].to_numpy(dtype=np.int64)
        self.sample_y = self.labels["y"].to_numpy(dtype=np.float32)
        if (self.sample_hour < 0).any() or (self.sample_hour >= _KEY_STRIDE).any():
            raise ValueError("Label hours are out of the supported range.")

        # Window bounds into the sorted triplet arrays: hour in (t - 48, t].
        window_start = np.maximum(self.sample_hour - WINDOW_HOURS + 1, 0)
        hi = np.searchsorted(
            trip_key, self.sample_code * _KEY_STRIDE + self.sample_hour, side="right"
        )
        lo = np.searchsorted(
            trip_key, self.sample_code * _KEY_STRIDE + window_start, side="left"
        )
        self.n_truncated = int(((hi - lo) > MAX_TRIPLETS).sum())
        self.lo = np.maximum(lo, hi - MAX_TRIPLETS)
        self.hi = hi

    def __len__(self):
        return len(self.sample_hour)

    def window_lengths(self):
        return self.hi - self.lo

    def __getitem__(self, index):
        lo, hi = self.lo[index], self.hi[index]
        t = self.sample_hour[index]
        return {
            "var": self.trip_var[lo:hi],
            "val": self.trip_val[lo:hi],
            "time": (self.trip_hour[lo:hi] - t).astype(np.float32),
            "static": self.static[self.sample_code[index]],
            "y": self.sample_y[index],
            "index": index,
        }


def collate_batch(items):
    """Pad a list of samples to the longest window in the batch.

    Returns a dict of tensors:
        var    (B, L) long   variable index, 0 at padding
        val    (B, L) float  value, 0 at padding
        time   (B, L) float  hours relative to the prediction hour, 0 at padding
        mask   (B, L) bool   True for real triplets, False for padding
        static (B, 6) float
        y      (B,)   float
        index  (B,)   long   item index into dataset.labels

    L is the longest window rounded up to a multiple of PAD_MULTIPLE, so a
    batch whose windows are all empty still has a valid shape (such rows have
    mask all False and the model must handle them). Rounding keeps the number
    of distinct tensor shapes small: on Apple MPS every new shape triggers a
    slow kernel compile, and padding does not change the model's output.
    """
    batch_size = len(items)
    longest = max(len(item["var"]) for item in items)
    max_len = max(PAD_MULTIPLE, -(-longest // PAD_MULTIPLE) * PAD_MULTIPLE)
    var = np.zeros((batch_size, max_len), dtype=np.int64)
    val = np.zeros((batch_size, max_len), dtype=np.float32)
    time = np.zeros((batch_size, max_len), dtype=np.float32)
    mask = np.zeros((batch_size, max_len), dtype=bool)
    for row, item in enumerate(items):
        n = len(item["var"])
        var[row, :n] = item["var"]
        val[row, :n] = item["val"]
        time[row, :n] = item["time"]
        mask[row, :n] = True
    return {
        "var": torch.from_numpy(var),
        "val": torch.from_numpy(val),
        "time": torch.from_numpy(time),
        "mask": torch.from_numpy(mask),
        "static": torch.from_numpy(np.stack([item["static"] for item in items])),
        "y": torch.tensor([item["y"] for item in items], dtype=torch.float32),
        "index": torch.tensor([item["index"] for item in items], dtype=torch.long),
    }


def _brute_force_window(patient_triplets, t):
    """Reference window built directly with pandas filtering."""
    window = patient_triplets[
        (patient_triplets["hour"] > t - WINDOW_HOURS) & (patient_triplets["hour"] <= t)
    ].sort_values(["hour", "var_idx"], kind="stable")
    return window.tail(MAX_TRIPLETS)


def main():
    parser = argparse.ArgumentParser(description="Self-check for TripletWindowDataset.")
    parser.add_argument("--split", default="A_val", choices=SPLITS)
    parser.add_argument("--samples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    dataset = TripletWindowDataset(args.split)
    lengths = dataset.window_lengths()
    print(f"split={args.split} samples={len(dataset)} "
          f"patients={dataset.labels['patient_id'].nunique()} "
          f"positive_rate={dataset.sample_y.mean():.4f}")
    print(f"window length: mean={lengths.mean():.1f} median={np.median(lengths):.0f} "
          f"max={lengths.max()} empty={(lengths == 0).sum()} "
          f"truncated_to_{MAX_TRIPLETS}={dataset.n_truncated}")

    # Compare random samples against a direct pandas filter.
    rng = np.random.default_rng(args.seed)
    picks = rng.choice(len(dataset), size=min(args.samples, len(dataset)), replace=False)
    triplets = pd.read_parquet(PROCESSED / f"triplets_{args.split}.parquet")
    picked_patients = dataset.labels.loc[picks, "patient_id"].unique()
    by_patient = dict(tuple(
        triplets[triplets["patient_id"].isin(picked_patients)].groupby("patient_id")
    ))
    empty = triplets.iloc[0:0]
    for index in picks:
        item = dataset[index]
        patient_id = dataset.labels.at[index, "patient_id"]
        t = int(dataset.labels.at[index, "hour"])
        expected = _brute_force_window(by_patient.get(patient_id, empty), t)
        assert len(item["var"]) == len(expected), (patient_id, t)
        assert np.array_equal(item["var"], expected["var_idx"].to_numpy()), (patient_id, t)
        assert np.allclose(item["val"], expected["value"].to_numpy(dtype=np.float32)), (patient_id, t)
        assert np.array_equal(item["time"], (expected["hour"].to_numpy() - t).astype(np.float32)), (patient_id, t)
        if len(item["time"]):
            assert item["time"].min() >= -(WINDOW_HOURS - 1) and item["time"].max() <= 0, (patient_id, t)
        assert item["y"] == dataset.labels.at[index, "y"], (patient_id, t)
    print(f"brute-force check passed on {len(picks)} random samples")

    # Show one positive sample's window.
    positives = np.flatnonzero(dataset.sample_y == 1)
    if len(positives):
        index = int(positives[len(positives) // 2])
        item = dataset[index]
        print(f"\nexample: patient={dataset.labels.at[index, 'patient_id']} "
              f"hour={dataset.labels.at[index, 'hour']} y={item['y']:.0f} "
              f"triplets={len(item['var'])}")
        print(f"relative times span [{item['time'].min():.0f}, {item['time'].max():.0f}]")
        print(pd.DataFrame({"time": item["time"], "var_idx": item["var"],
                            "value": item["val"]}).tail(10).to_string(index=False))

    # Collate a small batch that includes the shortest window.
    batch_indices = [int(np.argmin(lengths))] + [int(i) for i in picks[:7]]
    batch = collate_batch([dataset[i] for i in batch_indices])
    print("\ncollated batch shapes:",
          {key: tuple(value.shape) for key, value in batch.items()})
    print("all checks passed")


if __name__ == "__main__":
    main()