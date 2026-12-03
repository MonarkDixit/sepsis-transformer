"""Windowed hourly-grid dataset for the input-representation ablation.

Same samples, window and targets as src/models/dataset.py, but the input is
the forward-filled hourly grid (PROJECT_CONTEXT.md, section 6.4) instead of
observation triplets. For patient p at hour t the input is p's grid rows for
hours (t - 48, t], one token per hour, with time relative to t (values in
[-47, 0]). Each token has 99 features, three per dynamic variable:
  <v>               clipped, z-scored, forward-filled value; 0 if never observed
  <v>_measured      1 if observed this hour
  <v>_hours_since   hours since the last observation, capped at 24, divided by 24
Static features come from static_<split>.parquet, exactly as for the triplet
model. ICULOS, absolute hour and the grid's own static columns are not used,
so record position is hidden the same way as in the triplet model.

Every window holds at least the current hour, so no window is empty.

Self-check (run from the repo root after preprocessing):
    python -m src.models.grid_dataset --split A_val
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from src.models.dataset import PROCESSED, SPLITS, STATIC_COLUMNS, WINDOW_HOURS

HOURS_SINCE_CAP = 24.0
EXCLUDED = {"patient_id", "hour", "y", "ICULOS", "Age", "Gender", "Unit1", "Unit2",
            "Unit_missing", "HospAdmTime"}


def grid_feature_columns(columns):
    """Value, measured flag and hours-since column for each dynamic variable."""
    variables = [c[: -len("_measured")] for c in columns if c.endswith("_measured")]
    ordered = []
    for variable in variables:
        ordered += [variable, f"{variable}_measured", f"{variable}_hours_since"]
    unexpected = sorted(set(columns) - EXCLUDED - set(ordered))
    if unexpected:
        raise ValueError(f"Unexpected grid columns: {unexpected}")
    return ordered


def grid_feature_matrix(grid, columns):
    features = grid[columns].to_numpy(dtype=np.float32, copy=True)
    for j, column in enumerate(columns):
        if column.endswith("_hours_since"):
            features[:, j] /= HOURS_SINCE_CAP
    return np.nan_to_num(features, nan=0.0)


class GridWindowDataset(Dataset):
    """One item per row of labels_<split>.parquet, with hourly grid tokens.

    Exposes the same attributes the training script uses for the triplet
    dataset: labels, sample_y, lo, hi, window_lengths(), collate, and
    `values` (the array the causality check perturbs).
    """

    def __init__(self, split, patient_ids=None, processed_dir=PROCESSED):
        if split not in SPLITS:
            raise ValueError(f"Unknown split {split!r}; expected one of {SPLITS}.")
        processed_dir = Path(processed_dir)
        self.split = split

        grid = pd.read_parquet(processed_dir / f"grid_{split}.parquet")
        static = pd.read_parquet(processed_dir / f"static_{split}.parquet")
        labels = pd.read_parquet(processed_dir / f"labels_{split}.parquet")
        if patient_ids is not None:
            keep = set(patient_ids)
            grid = grid[grid["patient_id"].isin(keep)]
            static = static[static["patient_id"].isin(keep)]
            labels = labels[labels["patient_id"].isin(keep)]
            if labels.empty:
                raise ValueError("No label rows left after filtering patient_ids.")

        grid = grid.sort_values(["patient_id", "hour"], ignore_index=True)
        position = grid.groupby("patient_id", sort=False).cumcount().to_numpy()
        if not np.array_equal(position, grid["hour"].to_numpy()):
            raise ValueError("Grid hours must run 0, 1, 2, ... within each patient.")
        self.feature_columns = grid_feature_columns(grid.columns)
        self.values = grid_feature_matrix(grid, self.feature_columns)
        self.num_features = self.values.shape[1]

        if static["patient_id"].duplicated().any():
            raise ValueError("Static file has duplicate patient IDs.")
        categories = np.sort(static["patient_id"].unique())
        self.static = static.set_index("patient_id").loc[categories, STATIC_COLUMNS] \
            .to_numpy(dtype=np.float32)
        if not np.isfinite(self.static).all():
            raise ValueError("Static features contain NaN or infinite values.")
        static_code = pd.Index(categories)

        # Samples, in labels-file order, mapped to their grid row.
        self.labels = labels[["patient_id", "hour", "y"]].reset_index(drop=True)
        row_of = pd.Series(np.arange(len(grid)),
                           index=pd.MultiIndex.from_frame(grid[["patient_id", "hour"]]))
        rows = row_of.reindex(pd.MultiIndex.from_frame(self.labels[["patient_id", "hour"]]))
        if rows.isna().any():
            raise ValueError(f"{int(rows.isna().sum())} label rows have no grid row.")
        self.hi = rows.to_numpy(dtype=np.int64) + 1
        self.sample_hour = self.labels["hour"].to_numpy(dtype=np.int64)
        self.lo = self.hi - np.minimum(self.sample_hour + 1, WINDOW_HOURS)
        self.sample_y = self.labels["y"].to_numpy(dtype=np.float32)
        self.sample_code = static_code.get_indexer(self.labels["patient_id"])
        if (self.sample_code < 0).any():
            raise ValueError("Found patient IDs that are not in the static file.")
        self.n_truncated = 0

    def __len__(self):
        return len(self.sample_y)

    def window_lengths(self):
        return self.hi - self.lo

    def __getitem__(self, index):
        lo, hi = self.lo[index], self.hi[index]
        hours = np.arange(hi - lo, dtype=np.float32)
        return {
            "features": self.values[lo:hi],
            "time": hours - (hi - lo - 1),
            "static": self.static[self.sample_code[index]],
            "y": self.sample_y[index],
            "index": index,
        }

    @staticmethod
    def collate(items):
        return collate_grid_batch(items)


def collate_grid_batch(items):
    """Pad every window to 48 hourly tokens (padding at the end, masked).

    Returns: features (B, 48, F), time (B, 48), mask (B, 48) bool,
    static (B, 6), y (B,), index (B,).
    """
    batch_size = len(items)
    num_features = items[0]["features"].shape[1]
    features = np.zeros((batch_size, WINDOW_HOURS, num_features), dtype=np.float32)
    time = np.zeros((batch_size, WINDOW_HOURS), dtype=np.float32)
    mask = np.zeros((batch_size, WINDOW_HOURS), dtype=bool)
    for row, item in enumerate(items):
        n = len(item["features"])
        features[row, :n] = item["features"]
        time[row, :n] = item["time"]
        mask[row, :n] = True
    return {
        "features": torch.from_numpy(features),
        "time": torch.from_numpy(time),
        "mask": torch.from_numpy(mask),
        "static": torch.from_numpy(np.stack([item["static"] for item in items])),
        "y": torch.tensor([item["y"] for item in items], dtype=torch.float32),
        "index": torch.tensor([item["index"] for item in items], dtype=torch.long),
    }


def main():
    parser = argparse.ArgumentParser(description="Self-check for GridWindowDataset.")
    parser.add_argument("--split", default="A_val", choices=SPLITS)
    parser.add_argument("--samples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    dataset = GridWindowDataset(args.split)
    lengths = dataset.window_lengths()
    print(f"split={args.split} samples={len(dataset)} patients={dataset.labels['patient_id'].nunique()} "
          f"features_per_hour={dataset.num_features} positive_rate={dataset.sample_y.mean():.4f}")
    print(f"window length: min={lengths.min()} median={np.median(lengths):.0f} max={lengths.max()}")

    # Compare random samples against a direct pandas filter of the grid.
    grid = pd.read_parquet(PROCESSED / f"grid_{args.split}.parquet")
    rng = np.random.default_rng(args.seed)
    picks = rng.choice(len(dataset), size=min(args.samples, len(dataset)), replace=False)
    picked = dataset.labels.loc[picks, "patient_id"].unique()
    by_patient = dict(tuple(grid[grid["patient_id"].isin(picked)].groupby("patient_id")))
    for index in picks:
        item = dataset[index]
        patient_id = dataset.labels.at[index, "patient_id"]
        t = int(dataset.labels.at[index, "hour"])
        rows = by_patient[patient_id]
        rows = rows[(rows["hour"] > t - WINDOW_HOURS) & (rows["hour"] <= t)].sort_values("hour")
        expected = grid_feature_matrix(rows, dataset.feature_columns)
        assert np.array_equal(item["features"], expected), (patient_id, t)
        assert np.array_equal(item["time"], (rows["hour"].to_numpy() - t).astype(np.float32))
        assert item["time"].min() >= -(WINDOW_HOURS - 1) and item["time"].max() == 0
        assert item["y"] == dataset.labels.at[index, "y"]
    print(f"brute-force check passed on {len(picks)} random samples")

    batch = collate_grid_batch([dataset[int(i)] for i in picks[:8]])
    print("collated batch shapes:", {key: tuple(value.shape) for key, value in batch.items()})
    print("all checks passed")


if __name__ == "__main__":
    main()
