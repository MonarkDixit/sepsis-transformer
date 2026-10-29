"""Verify all preprocessing invariants and expected dataset sizes."""
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src.data.load import load_set
from src.data.preprocess import DYNAMIC


ROOT = Path(__file__).resolve().parents[2]
PROCESSED = ROOT / "data" / "processed"
EXPECTED_ROWS = {
    "A_train": 552665,
    "A_val": 118499,
    "A_test": 119051,
    "B_test": 761995,
}
EXPECTED_PATIENTS = {
    "A_train": 14235,
    "A_val": 3050,
    "A_test": 3051,
    "B_test": 20000,
}
SPLIT_ORDER = ["A_train", "A_val", "A_test", "B_test"]


def parquet_rows(path):
    return pq.ParquetFile(path).metadata.num_rows


def numeric_entries(value, path=""):
    if isinstance(value, dict):
        for key, child in value.items():
            child_path = f"{path}.{key}" if path else key
            yield from numeric_entries(child, child_path)
    elif isinstance(value, (int, float)):
        yield path, value


def main():
    splits = json.loads(
        (ROOT / "configs" / "splits.json").read_text(encoding="utf-8")
    )
    sources = {
        "A": load_set("training_setA"),
        "B": load_set("training_setB"),
    }
    raw_train = None

    for split_name in SPLIT_ORDER:
        source = sources["A" if split_name.startswith("A_") else "B"]
        raw = source.loc[source["patient_id"].isin(splits[split_name])]
        if split_name == "A_train":
            raw_train = (
                raw[["patient_id", "hour"] + DYNAMIC]
                .sort_values(["patient_id", "hour"])
                .reset_index(drop=True)
            )

        grid_rows = parquet_rows(PROCESSED / f"grid_{split_name}.parquet")
        labels_path = PROCESSED / f"labels_{split_name}.parquet"
        label_rows = parquet_rows(labels_path)
        labels = pd.read_parquet(labels_path, columns=["y"])
        positive_pct = labels["y"].mean() * 100
        print(
            f"(a) {split_name}: grid_rows={grid_rows}, "
            f"label_rows={label_rows}, expected={EXPECTED_ROWS[split_name]}, "
            f"y_positive_pct={positive_pct:.6f}%"
        )
        if (
            grid_rows != EXPECTED_ROWS[split_name]
            or label_rows != EXPECTED_ROWS[split_name]
            or grid_rows != label_rows
        ):
            raise SystemExit(1)

        static_rows = parquet_rows(PROCESSED / f"static_{split_name}.parquet")
        print(
            f"(b) {split_name}: static_rows={static_rows}, "
            f"expected={EXPECTED_PATIENTS[split_name]}"
        )
        if static_rows != EXPECTED_PATIENTS[split_name]:
            raise SystemExit(1)
        static = pd.read_parquet(PROCESSED / f"static_{split_name}.parquet")
        static_nan_count = int(static.isna().sum().sum())
        print(f"(n) {split_name}: static_NaN={static_nan_count}")

        triplet_path = PROCESSED / f"triplets_{split_name}.parquet"
        triplet_rows = parquet_rows(triplet_path)
        raw_non_nan = int(raw[DYNAMIC].count().sum())
        print(
            f"(c) {split_name}: triplet_rows={triplet_rows}, "
            f"raw_dynamic_non_nan={raw_non_nan}, "
            f"equal={triplet_rows == raw_non_nan}"
        )
        if triplet_rows != raw_non_nan:
            raise SystemExit(1)
        triplet_values = pd.read_parquet(triplet_path, columns=["value"])[
            "value"
        ]
        triplet_nan = int(triplet_values.isna().sum())
        triplet_inf = int(np.isinf(triplet_values.to_numpy()).sum())
        print(
            f"(j) {split_name}: value_NaN={triplet_nan}, "
            f"value_inf={triplet_inf}"
        )
        if triplet_nan != 0 or triplet_inf != 0:
            raise SystemExit(1)

        grid_names = pq.ParquetFile(
            PROCESSED / f"grid_{split_name}.parquet"
        ).schema.names
        etco2_columns = [
            column for column in grid_names if column.startswith("EtCO2")
        ]
        print(f"(l) {split_name}: EtCO2_columns={etco2_columns}")

    del sources

    stats = json.loads(
        (PROCESSED / "preprocess_stats.json").read_text(encoding="utf-8")
    )
    entries = list(numeric_entries(stats))
    nonfinite = [path for path, value in entries if not math.isfinite(value)]
    nonpositive_stds = [
        path
        for path, value in entries
        if path.endswith(".std") and value <= 0
    ]
    print(
        f"(k) numeric_values={len(entries)}, nonfinite={nonfinite}, "
        f"nonpositive_stds={nonpositive_stds}"
    )
    if nonfinite or nonpositive_stds:
        raise SystemExit(1)

    triplets_train = pd.read_parquet(
        PROCESSED / "triplets_A_train.parquet",
        columns=["var_idx", "value"],
    )
    by_variable = triplets_train.groupby("var_idx")["value"]
    means = by_variable.mean().reindex(range(len(DYNAMIC)))
    stds = by_variable.std(ddof=0).reindex(range(len(DYNAMIC)))
    missing_indices = means.index[means.isna() | stds.isna()].tolist()
    missing_variables = [DYNAMIC[index] for index in missing_indices]
    max_abs_mean = means.abs().max()
    max_abs_std_error = (stds - 1).abs().max()
    print(
        f"(d) A_train: max_abs_mean={max_abs_mean:.12g}, "
        f"max_abs_std_minus_1={max_abs_std_error:.12g}, "
        f"variables_with_stats={len(DYNAMIC) - len(missing_indices)}, "
        f"missing_variables={missing_variables}"
    )
    del triplets_train

    grid_columns = ["patient_id", "hour", "y"]
    for variable in DYNAMIC:
        grid_columns.extend(
            [
                variable,
                f"{variable}_measured",
                f"{variable}_hours_since",
            ]
        )
    grid_train = pd.read_parquet(
        PROCESSED / "grid_A_train.parquet",
        columns=grid_columns,
    )

    row_violation = pd.Series(False, index=grid_train.index)
    for variable in DYNAMIC:
        measured_so_far = (
            raw_train[variable]
            .notna()
            .groupby(raw_train["patient_id"])
            .cummax()
        )
        row_violation |= grid_train[variable].notna() & ~measured_so_far
    backward_fill_rows = int(row_violation.sum())
    print(
        "(e) A_train rows with a backward-filled dynamic value="
        f"{backward_fill_rows}"
    )
    if backward_fill_rows != 0:
        raise SystemExit(1)

    for split_name in SPLIT_ORDER:
        if split_name == "A_train":
            grid = grid_train
        else:
            columns = ["patient_id", "hour"]
            for variable in DYNAMIC:
                columns.extend(
                    [
                        variable,
                        f"{variable}_measured",
                        f"{variable}_hours_since",
                    ]
                )
            grid = pd.read_parquet(
                PROCESSED / f"grid_{split_name}.parquet",
                columns=columns,
            )

        hour_zero = grid["hour"].eq(0)
        cross_patient_rows = pd.Series(False, index=grid.index)
        since_mins = []
        since_maxes = []
        min_not_zero = []
        max_not_24 = []
        nan_with_recent_measurement = 0
        for variable in DYNAMIC:
            cross_patient_rows |= (
                hour_zero
                & grid[variable].notna()
                & grid[f"{variable}_measured"].eq(0)
            )
            minimum = int(grid[f"{variable}_hours_since"].min())
            maximum = int(grid[f"{variable}_hours_since"].max())
            since_mins.append(minimum)
            since_maxes.append(maximum)
            if minimum != 0:
                min_not_zero.append(variable)
            if maximum != 24:
                max_not_24.append(variable)
            nan_with_recent_measurement += int(
                (
                    grid[variable].isna()
                    & grid[f"{variable}_hours_since"].lt(24)
                ).sum()
            )
        cross_count = int(cross_patient_rows.sum())
        print(f"(f) {split_name}: violating_hour_0_rows={cross_count}")
        if cross_count != 0:
            raise SystemExit(1)
        print(
            f"(h) {split_name}: columns={len(DYNAMIC)}, "
            f"minima_range={min(since_mins)}..{max(since_mins)}, "
            f"maxima_range={min(since_maxes)}..{max(since_maxes)}, "
            f"min_not_zero={min_not_zero}, max_not_24={max_not_24}"
        )
        print(
            f"(m) {split_name}: NaN_with_hours_since_below_24="
            f"{nan_with_recent_measurement}"
        )
        if nan_with_recent_measurement != 0:
            raise SystemExit(1)

    variables = json.loads(
        (PROCESSED / "variables.json").read_text(encoding="utf-8")
    )
    excluded = [
        name
        for name in [
            "EtCO2",
            "ICULOS",
            "Age",
            "Gender",
            "Unit1",
            "Unit2",
            "HospAdmTime",
        ]
        if name in variables
    ]
    print(
        f"(g) variables_entries={len(variables)}, "
        f"excluded_names_present={excluded}, "
        f"index_min={min(variables.values())}, "
        f"index_max={max(variables.values())}"
    )
    for split_name in SPLIT_ORDER:
        var_idx = pd.read_parquet(
            PROCESSED / f"triplets_{split_name}.parquet",
            columns=["var_idx"],
        )["var_idx"]
        outside = int((~var_idx.between(0, 32)).sum())
        print(
            f"(g) {split_name}: var_idx_min={int(var_idx.min())}, "
            f"var_idx_max={int(var_idx.max())}, outside_0_32={outside}"
        )

    columns = [
        "patient_id",
        "hour",
        "y",
        "HR",
        "HR_measured",
        "HR_hours_since",
        "Lactate",
        "Lactate_hours_since",
    ]
    first_five = grid_train.loc[
        grid_train["patient_id"].eq("p000001"),
        columns,
    ].head(5)
    print("(i) first 5 grid rows of p000001:")
    print(first_five.to_string(index=False))


if __name__ == "__main__":
    main()
