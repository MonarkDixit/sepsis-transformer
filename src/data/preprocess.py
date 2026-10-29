"""Build leakage-aware grid and triplet datasets from the fixed splits."""
import json
from pathlib import Path
import time

import pandas as pd

from src.data.load import load_set


ROOT = Path(__file__).resolve().parents[2]
CONFIGS = ROOT / "configs"
PROCESSED = ROOT / "data" / "processed"

DYNAMIC = [
    "HR",
    "O2Sat",
    "Temp",
    "SBP",
    "MAP",
    "DBP",
    "Resp",
    "BaseExcess",
    "HCO3",
    "FiO2",
    "pH",
    "PaCO2",
    "SaO2",
    "AST",
    "BUN",
    "Alkalinephos",
    "Calcium",
    "Chloride",
    "Creatinine",
    "Bilirubin_direct",
    "Glucose",
    "Lactate",
    "Magnesium",
    "Phosphate",
    "Potassium",
    "Bilirubin_total",
    "TroponinI",
    "Hct",
    "Hgb",
    "PTT",
    "WBC",
    "Fibrinogen",
    "Platelets",
]
STATIC_CONTINUOUS = ["Age", "HospAdmTime"]
SPLIT_SETS = {
    "A_train": "training_setA",
    "A_val": "training_setA",
    "A_test": "training_setA",
    "B_test": "training_setB",
}


def zscore(values, stats):
    return (values.clip(stats["clip_low"], stats["clip_high"]) - stats["mean"]) / stats["std"]


def compute_stats(train):
    dynamic_stats = {}
    for variable in DYNAMIC:
        observed = train[variable].dropna()
        clip_low = float(observed.quantile(0.001))
        clip_high = float(observed.quantile(0.999))
        clipped = observed.clip(clip_low, clip_high)
        dynamic_stats[variable] = {
            "clip_low": clip_low,
            "clip_high": clip_high,
            "mean": float(clipped.mean()),
            "std": float(clipped.std(ddof=0)),
        }

    patients = train.drop_duplicates("patient_id")
    static_stats = {
        variable: {
            "mean": float(patients[variable].mean()),
            "std": float(patients[variable].std(ddof=0)),
        }
        for variable in STATIC_CONTINUOUS
    }
    iculos_stats = {
        "mean": float(train["ICULOS"].mean()),
        "std": float(train["ICULOS"].std(ddof=0)),
    }
    return {
        "dynamic": dynamic_stats,
        "static": static_stats,
        "ICULOS": iculos_stats,
    }


def make_labels(data):
    return pd.DataFrame(
        {
            "patient_id": data["patient_id"],
            "hour": data["hour"],
            "y": data["SepsisLabel"],
        }
    )


def encoded_static_rows(data, stats):
    unit_missing = data["Unit1"].isna() & data["Unit2"].isna()
    return pd.DataFrame(
        {
            "patient_id": data["patient_id"],
            "Age": (
                (data["Age"] - stats["static"]["Age"]["mean"])
                / stats["static"]["Age"]["std"]
            ).fillna(0),
            "Gender": data["Gender"],
            "Unit1": data["Unit1"].fillna(0),
            "Unit2": data["Unit2"].fillna(0),
            "Unit_missing": unit_missing.astype("int8"),
            "HospAdmTime": (
                (
                    data["HospAdmTime"]
                    - stats["static"]["HospAdmTime"]["mean"]
                )
                / stats["static"]["HospAdmTime"]["std"]
            ).fillna(0),
        }
    )


def make_grid(data, stats):
    columns = {
        "patient_id": data["patient_id"].to_numpy(),
        "hour": data["hour"].to_numpy(),
        "y": data["SepsisLabel"].to_numpy(),
    }
    patient_ids = data["patient_id"]

    for variable in DYNAMIC:
        observed = data[variable].notna()
        normalized = zscore(data[variable], stats["dynamic"][variable])
        last_observed_hour = data["hour"].where(observed).groupby(patient_ids).ffill()
        hours_since = (data["hour"] - last_observed_hour).fillna(24).clip(upper=24)

        columns[variable] = normalized.groupby(patient_ids).ffill().to_numpy()
        columns[f"{variable}_measured"] = observed.astype("int8").to_numpy()
        columns[f"{variable}_hours_since"] = hours_since.astype("int16").to_numpy()

    static = encoded_static_rows(data, stats)
    for column in STATIC_CONTINUOUS + ["Gender", "Unit1", "Unit2", "Unit_missing"]:
        columns[column] = static[column].to_numpy()

    columns["ICULOS"] = (
        (data["ICULOS"] - stats["ICULOS"]["mean"])
        / stats["ICULOS"]["std"]
    ).to_numpy()
    return pd.DataFrame(columns)


def make_triplets(data, stats, variables):
    parts = []
    for variable, var_idx in variables.items():
        observed = data[variable].notna()
        normalized = zscore(data.loc[observed, variable], stats["dynamic"][variable])
        parts.append(
            pd.DataFrame(
                {
                    "patient_id": data.loc[observed, "patient_id"].to_numpy(),
                    "hour": data.loc[observed, "hour"].to_numpy(),
                    "var_idx": var_idx,
                    "value": normalized.to_numpy(),
                }
            )
        )
    triplets = pd.concat(parts, ignore_index=True)
    triplets["var_idx"] = triplets["var_idx"].astype("int8")
    return triplets


def write_parquet(frame, path):
    frame.to_parquet(path, index=False)
    print(f"{path.name}: rows={len(frame)}, bytes={path.stat().st_size}")


def process_split(split_name, patient_ids, source, stats, variables):
    started = time.monotonic()
    data = (
        source.loc[source["patient_id"].isin(patient_ids)]
        .sort_values(["patient_id", "hour"])
        .reset_index(drop=True)
    )

    labels = make_labels(data)
    write_parquet(labels, PROCESSED / f"labels_{split_name}.parquet")

    patient_rows = data.drop_duplicates("patient_id")
    static = encoded_static_rows(patient_rows, stats)
    write_parquet(static, PROCESSED / f"static_{split_name}.parquet")

    grid = make_grid(data, stats)
    write_parquet(grid, PROCESSED / f"grid_{split_name}.parquet")

    triplets = make_triplets(data, stats, variables)
    write_parquet(triplets, PROCESSED / f"triplets_{split_name}.parquet")
    print(f"{split_name}: elapsed_seconds={time.monotonic() - started:.2f}")


def main():
    started = time.monotonic()
    splits = json.loads((CONFIGS / "splits.json").read_text(encoding="utf-8"))
    variables = {variable: index for index, variable in enumerate(DYNAMIC)}
    PROCESSED.mkdir(parents=True, exist_ok=True)

    hospital_a = load_set("training_setA")
    train = hospital_a.loc[hospital_a["patient_id"].isin(splits["A_train"])]
    stats = compute_stats(train)
    del train

    (PROCESSED / "preprocess_stats.json").write_text(
        json.dumps(stats, indent=2) + "\n",
        encoding="utf-8",
    )
    (PROCESSED / "variables.json").write_text(
        json.dumps(variables, indent=2) + "\n",
        encoding="utf-8",
    )

    for split_name in ["A_train", "A_val", "A_test"]:
        process_split(
            split_name,
            splits[split_name],
            hospital_a,
            stats,
            variables,
        )
    del hospital_a

    hospital_b = load_set("training_setB")
    process_split("B_test", splits["B_test"], hospital_b, stats, variables)
    print(f"total_elapsed_seconds={time.monotonic() - started:.2f}")


if __name__ == "__main__":
    main()
