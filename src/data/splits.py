"""Create deterministic patient-level train, validation, and test splits."""
import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from load import load_set


ROOT = Path(__file__).resolve().parents[2]
PROCESSED = ROOT / "data" / "processed"
METRICS = ROOT / "results" / "metrics"


def patient_metrics(data):
    return data.groupby("patient_id").agg(
        ever_septic=("SepsisLabel", "max"),
        patient_hours=("SepsisLabel", "size"),
        positive_hours=("SepsisLabel", "sum"),
    )


def main():
    hospital_a = load_set("training_setA")
    hospital_b = load_set("training_setB")
    metrics_a = patient_metrics(hospital_a)
    metrics_b = patient_metrics(hospital_b)

    a_train, a_holdout = train_test_split(
        metrics_a.index,
        test_size=0.30,
        random_state=42,
        stratify=metrics_a["ever_septic"],
    )
    a_val, a_test = train_test_split(
        a_holdout,
        test_size=0.50,
        random_state=42,
        stratify=metrics_a.loc[a_holdout, "ever_septic"],
    )

    splits = {
        "A_train": sorted(a_train),
        "A_val": sorted(a_val),
        "A_test": sorted(a_test),
        "B_test": sorted(metrics_b.index),
    }

    PROCESSED.mkdir(parents=True, exist_ok=True)
    (PROCESSED / "splits.json").write_text(
        json.dumps(splits, indent=2) + "\n",
        encoding="utf-8",
    )

    rows = []
    for split_name, patient_ids in splits.items():
        metrics = metrics_a.loc[patient_ids] if split_name.startswith("A_") else metrics_b.loc[patient_ids]
        patients = len(metrics)
        septic_patients = int(metrics["ever_septic"].sum())
        patient_hours = int(metrics["patient_hours"].sum())
        positive_hours = int(metrics["positive_hours"].sum())
        rows.append(
            {
                "split": split_name,
                "patients": patients,
                "septic_patients": septic_patients,
                "septic_pct": septic_patients / patients * 100,
                "patient_hours": patient_hours,
                "positive_hours_pct": positive_hours / patient_hours * 100,
            }
        )

    summary = pd.DataFrame(rows)
    METRICS.mkdir(parents=True, exist_ok=True)
    summary.to_csv(METRICS / "split_summary.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
