"""Create publication-ready interim-report figures and baseline tables."""
import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from src.data.load import load_set
from src.data.preprocess import DYNAMIC


ROOT = Path(__file__).resolve().parents[2]
FIGURES = ROOT / "docs" / "interim_report" / "figures"
TABLES = ROOT / "docs" / "interim_report" / "tables"
RESULTS = ROOT / "results"
CHECKPOINTS = ROOT / "checkpoints"
STATIC = ["Age", "Gender", "Unit1", "Unit2", "HospAdmTime"]
INPUTS = DYNAMIC + STATIC
MODELS = ["logreg", "xgb", "logreg_iculos", "xgb_iculos", "transformer"]
MODEL_LABELS = {
    "logreg": "Logistic regression",
    "xgb": "XGBoost",
    "logreg_iculos": "Logistic regression + ICULOS",
    "xgb_iculos": "XGBoost + ICULOS",
    "transformer": "Transformer",
}
SPLIT_HOSPITALS = {"A_test": "Hospital A test", "B_test": "Hospital B test"}


def collect_hospital_statistics():
    missingness = {}
    stays = {}
    onsets = {}
    for set_name, hospital in [("training_setA", "A"), ("training_setB", "B")]:
        data = load_set(set_name)
        missingness[hospital] = data[INPUTS].isna().mean() * 100
        patient_stats = data.groupby("patient_id").agg(
            stay_hours=("hour", "size"),
            ever_septic=("SepsisLabel", "max"),
        )
        stays[hospital] = {
            "Never septic": patient_stats.loc[
                patient_stats["ever_septic"].eq(0), "stay_hours"
            ],
            "Ever septic": patient_stats.loc[
                patient_stats["ever_septic"].eq(1), "stay_hours"
            ],
        }
        onsets[hospital] = (
            data.loc[data["SepsisLabel"].eq(1)]
            .groupby("patient_id")["hour"]
            .min()
        )
    return missingness, stays, onsets


def plot_missingness(missingness):
    order = missingness["A"].sort_values(ascending=False).index
    positions = np.arange(len(order))
    width = 0.42
    fig, ax = plt.subplots(figsize=(14, 6.5))
    ax.bar(
        positions - width / 2,
        missingness["A"].loc[order],
        width,
        label="Hospital A",
    )
    ax.bar(
        positions + width / 2,
        missingness["B"].loc[order],
        width,
        label="Hospital B",
    )
    ax.set_xticks(positions, order, rotation=70, ha="right")
    ax.set_xlabel("Input variable")
    ax.set_ylabel("Missing patient-hours (%)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES / "fig1_missingness.png", dpi=200)
    plt.close(fig)


def plot_stay_lengths(stays):
    bins = np.arange(0, 342, 2)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    for axis, hospital in zip(axes, ["A", "B"]):
        for label, values in stays[hospital].items():
            weights = np.full(len(values), 100 / len(values))
            axis.hist(
                values,
                bins=bins,
                weights=weights,
                histtype="step",
                linewidth=1.8,
                label=label,
            )
        axis.axvline(60, color="gray", linestyle="--", linewidth=1.2)
        axis.set_xlim(0, 150)
        axis.set_xlabel("Stay length (hours)")
        axis.text(
            0.03,
            0.95,
            f"Hospital {hospital}",
            transform=axis.transAxes,
            ha="left",
            va="top",
        )
        axis.legend(loc="upper right")
    axes[0].set_ylabel("Patients within group (%)")
    fig.tight_layout()
    fig.savefig(FIGURES / "fig2_stay_length_by_label.png", dpi=200)
    plt.close(fig)


def plot_onsets(onsets):
    bins = np.arange(0, 342, 2)
    fig, ax = plt.subplots(figsize=(8, 5))
    for hospital in ["A", "B"]:
        values = onsets[hospital]
        weights = np.full(len(values), 100 / len(values))
        ax.hist(
            values,
            bins=bins,
            weights=weights,
            histtype="step",
            linewidth=1.8,
            label=f"Hospital {hospital}",
        )
    ax.set_xlim(0, 150)
    ax.set_xlabel("First positive label hour (hours since first recorded row)")
    ax.set_ylabel("Septic patients (%)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES / "fig3_onset_hour.png", dpi=200)
    plt.close(fig)


def plot_roc_pr(summary):
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    comparisons = []
    for column, split in enumerate(["A_test", "B_test"]):
        prevalence = None
        for model in MODELS:
            predictions = pd.read_csv(
                RESULTS / "predictions" / f"{model}_{split}.csv"
            )
            y_true = predictions["y_true"]
            y_prob = predictions["y_prob"]
            auroc = roc_auc_score(y_true, y_prob)
            auprc = average_precision_score(y_true, y_prob)
            prevalence = y_true.mean()
            summary_row = summary.loc[
                summary["model"].eq(model) & summary["split"].eq(split)
            ].iloc[0]
            expected_auroc = float(summary_row["auroc"])
            expected_auprc = float(summary_row["auprc"])
            comparisons.append(
                (
                    model,
                    split,
                    auroc,
                    expected_auroc,
                    auprc,
                    expected_auprc,
                )
            )
            if f"{auroc:.3f}" != f"{expected_auroc:.3f}":
                raise ValueError(f"AUROC mismatch for {model} {split}.")
            if f"{auprc:.3f}" != f"{expected_auprc:.3f}":
                raise ValueError(f"AUPRC mismatch for {model} {split}.")

            linestyle = "--" if model.endswith("_iculos") else "-"
            plot_options = (
                {"color": "black", "linewidth": 2}
                if model == "transformer"
                else {}
            )
            false_positive_rate, true_positive_rate, _ = roc_curve(
                y_true, y_prob
            )
            axes[0, column].plot(
                false_positive_rate,
                true_positive_rate,
                linestyle=linestyle,
                label=f"{MODEL_LABELS[model]} (AUROC {auroc:.3f})",
                **plot_options,
            )
            precision, recall, _ = precision_recall_curve(y_true, y_prob)
            axes[1, column].plot(
                recall,
                precision,
                linestyle=linestyle,
                label=f"{MODEL_LABELS[model]} (AUPRC {auprc:.3f})",
                **plot_options,
            )

        axes[0, column].plot(
            [0, 1], [0, 1], color="gray", linestyle=":", label="Chance"
        )
        axes[1, column].axhline(
            prevalence, color="gray", linestyle=":", label="Chance"
        )
        axes[0, column].set_xlabel(
            f"False positive rate ({SPLIT_HOSPITALS[split]})"
        )
        axes[0, column].set_ylabel("True positive rate")
        axes[1, column].set_xlabel(f"Recall ({SPLIT_HOSPITALS[split]})")
        axes[1, column].set_ylabel("Precision")
        for row in [0, 1]:
            axes[row, column].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig4_roc_pr.png", dpi=200)
    plt.close(fig)
    return comparisons


def plot_xgb_importance():
    importances = {}
    iculos_rank = None
    for model_name in ["xgb", "xgb_iculos"]:
        model = joblib.load(CHECKPOINTS / f"{model_name}.joblib")
        scores = pd.Series(
            model.get_booster().get_score(importance_type="gain"),
            dtype=float,
        ).sort_values(ascending=False)
        importances[model_name] = scores
        if model_name == "xgb_iculos":
            iculos_rank = int(scores.index.get_loc("ICULOS") + 1)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    for axis, model_name in zip(axes, ["xgb", "xgb_iculos"]):
        top = importances[model_name].head(15).sort_values()
        top.plot.barh(ax=axis)
        axis.set_xlabel("Gain")
        axis.set_ylabel("Feature")
        axis.text(
            0.97,
            0.05,
            MODEL_LABELS[model_name],
            transform=axis.transAxes,
            ha="right",
            va="bottom",
        )
    fig.tight_layout()
    fig.savefig(FIGURES / "fig5_xgb_importance.png", dpi=200)
    plt.close(fig)
    return iculos_rank


def write_tables(summary):
    table = summary.loc[
        summary["split"].isin(["A_test", "B_test"]),
        [
            "model",
            "split",
            "auroc",
            "auprc",
            "precision",
            "recall",
            "f1",
            "utility",
            "threshold",
        ],
    ].copy()
    table["model"] = table["model"].map(
        lambda name: (
            "Transformer"
            if name == "transformer"
            else (
                f"{name} (leak analysis)"
                if name.endswith("_iculos")
                else name
            )
        )
    )
    numeric = table.select_dtypes(include="number").columns
    table[numeric] = table[numeric].round(3)
    table.to_csv(TABLES / "baselines.csv", index=False)

    headers = table.columns.tolist()
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in table.itertuples(index=False, name=None):
        values = [
            f"{value:.3f}" if isinstance(value, float) else str(value)
            for value in row
        ]
        lines.append("| " + " | ".join(values) + " |")
    (TABLES / "baselines.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def load_summary():
    summary = pd.read_csv(RESULTS / "metrics" / "baselines_summary.csv")
    transformer_rows = []
    for split in ["A_test", "B_test"]:
        metrics = json.loads(
            (
                RESULTS / "metrics" / f"transformer_{split}.json"
            ).read_text(encoding="utf-8")
        )
        transformer_rows.append(
            {
                "model": "transformer",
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
    return pd.concat(
        [summary, pd.DataFrame(transformer_rows)],
        ignore_index=True,
    )


def main():
    plt.rcParams.update(
        {
            "font.size": 11,
            "axes.labelsize": 12,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
        }
    )
    FIGURES.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)
    print(
        "EtCO2 is excluded because it has no observed values in hospital A."
    )

    missingness, stays, onsets = collect_hospital_statistics()
    plot_missingness(missingness)
    plot_stay_lengths(stays)
    plot_onsets(onsets)

    summary = load_summary()
    comparisons = plot_roc_pr(summary)
    iculos_rank = plot_xgb_importance()
    write_tables(summary)

    for hospital in ["A", "B"]:
        for label in ["Ever septic", "Never septic"]:
            values = stays[hospital][label]
            percentage = values.gt(60).mean() * 100
            print(
                f"Hospital {hospital}, {label}: "
                f"stay_over_60_hours={percentage:.6f}%"
            )
    print(f"ICULOS gain-importance rank in xgb_iculos={iculos_rank}")
    for model, split, auroc, expected_auroc, auprc, expected_auprc in comparisons:
        print(
            f"{model} {split}: figure AUROC={auroc:.3f}, "
            f"summary AUROC={expected_auroc:.3f}; "
            f"figure AUPRC={auprc:.3f}, "
            f"summary AUPRC={expected_auprc:.3f}"
        )

    for path in sorted(list(FIGURES.glob("*")) + list(TABLES.glob("*"))):
        print(f"created {path.relative_to(ROOT).as_posix()}: {path.stat().st_size} bytes")


if __name__ == "__main__":
    main()
