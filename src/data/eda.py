"""Generate summary statistics and EDA figures for both hospitals."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

from src.data.load import load_set


ROOT = Path(__file__).resolve().parents[2]
METRICS = ROOT / "results" / "metrics"
FIGURES = ROOT / "results" / "figures"
SETS = ["training_setA", "training_setB"]


def patient_statistics(data):
    stay_lengths = data.groupby("patient_id").size()
    ever_septic = data.groupby("patient_id")["SepsisLabel"].max().eq(1)
    first_positive = (
        data.loc[data["SepsisLabel"].eq(1)]
        .groupby("patient_id")["hour"]
        .min()
    )
    return stay_lengths, ever_septic, first_positive


def make_summary(datasets):
    rows = []
    for data in datasets:
        hospital = data["hospital"].iat[0]
        stay_lengths, ever_septic, first_positive = patient_statistics(data)
        rows.append(
            {
                "hospital": hospital,
                "patients": data["patient_id"].nunique(),
                "patient_hours": len(data),
                "stay_hours_median": stay_lengths.median(),
                "stay_hours_q25": stay_lengths.quantile(0.25),
                "stay_hours_q75": stay_lengths.quantile(0.75),
                "stay_hours_max": stay_lengths.max(),
                "patients_ever_septic_pct": ever_septic.mean() * 100,
                "positive_hours_pct": data["SepsisLabel"].eq(1).mean() * 100,
                "first_positive_hour_median": first_positive.median(),
            }
        )
    return pd.DataFrame(rows)


def plot_missingness(datasets, input_columns):
    missingness = pd.DataFrame(
        {
            data["hospital"].iat[0]: data[input_columns].isna().mean() * 100
            for data in datasets
        }
    )
    order = missingness.mean(axis=1).sort_values(ascending=False).index
    missingness = missingness.loc[order]
    positions = range(len(missingness))
    width = 0.4

    fig, ax = plt.subplots(figsize=(16, 7))
    ax.bar(
        [position - width / 2 for position in positions],
        missingness["A"],
        width,
        label="Hospital A",
    )
    ax.bar(
        [position + width / 2 for position in positions],
        missingness["B"],
        width,
        label="Hospital B",
    )
    ax.set_xticks(list(positions), missingness.index, rotation=75, ha="right")
    ax.set_ylabel("Missing patient-hours (%)")
    ax.set_xlabel("Input variable")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES / "missingness.png", dpi=150)
    plt.close(fig)


def plot_stay_lengths(datasets):
    lengths = {
        data["hospital"].iat[0]: data.groupby("patient_id").size()
        for data in datasets
    }
    cap = pd.concat(lengths.values()).quantile(0.99)

    fig, ax = plt.subplots(figsize=(9, 6))
    for hospital, values in lengths.items():
        ax.hist(
            values,
            bins=50,
            range=(0, cap),
            alpha=0.55,
            label=f"Hospital {hospital}",
        )
    ax.set_xlim(0, cap)
    ax.set_xlabel("Stay length (hours; capped at combined 99th percentile)")
    ax.set_ylabel("Patients (count)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES / "stay_length.png", dpi=150)
    plt.close(fig)


def plot_onset_hours(datasets):
    fig, ax = plt.subplots(figsize=(9, 6))
    for data in datasets:
        hospital = data["hospital"].iat[0]
        _, _, first_positive = patient_statistics(data)
        ax.hist(first_positive, bins=50, alpha=0.55, label=f"Hospital {hospital}")
    ax.set_xlabel("First positive label hour (hours since ICU admission)")
    ax.set_ylabel("Septic patients (count)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES / "onset_hour.png", dpi=150)
    plt.close(fig)


def main():
    METRICS.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)

    datasets = [load_set(set_name) for set_name in SETS]
    original_columns = [
        column
        for column in datasets[0].columns
        if column not in {"patient_id", "hospital", "hour"}
    ]
    input_columns = [
        column for column in original_columns if column != "SepsisLabel"
    ]

    summary = make_summary(datasets)
    print(summary.to_string(index=False))
    summary.to_csv(METRICS / "eda_summary.csv", index=False)

    plot_missingness(datasets, input_columns)
    plot_stay_lengths(datasets)
    plot_onset_hours(datasets)


if __name__ == "__main__":
    main()
