"""Create figures and tables for the final report.

ROC/PR curves show the pre-specified seed 42 for each family; seed-level variation is in fig_final_seed_metrics.png.
"""
import json
import re
from pathlib import Path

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

from src.eval.report_figures import collect_hospital_statistics


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
METRICS = RESULTS / "metrics"
PREDICTIONS = RESULTS / "predictions"
FIGURES = ROOT / "docs" / "final_report" / "figures"
TABLES = ROOT / "docs" / "final_report" / "tables"
SPLITS = ["A_test", "B_test"]
SPLIT_LABELS = {"A_test": "Hospital A test", "B_test": "Hospital B test"}
METRIC_COLUMNS = [
    ("auroc", "AUROC"),
    ("auprc", "AUPRC"),
    ("normalized_utility", "Normalized utility"),
]
TABLE_METRICS = ["auroc", "auprc", "precision", "recall", "f1", "utility"]
FAMILY_LABELS = {
    "logreg": "Logistic regression",
    "xgb": "XGBoost",
    "lstm": "LSTM",
    "transformer": "Transformer",
    "transformer_L1": "Transformer, 1 layer",
    "transformer_notime": "Transformer, no time embedding",
    "transformer_grid": "Transformer, grid input",
}
COLORS = {
    "logreg": "tab:blue",
    "xgb": "tab:orange",
    "lstm": "tab:green",
    "transformer": "black",
    "transformer_L1": "tab:purple",
    "transformer_notime": "tab:red",
    "transformer_grid": "tab:brown",
}


def load_metrics(run_name, split):
    path = METRICS / f"{run_name}_{split}.json"
    with path.open(encoding="utf-8") as handle:
        values = json.load(handle)
    return {
        "auroc": float(values["auroc"]),
        "auprc": float(values["auprc"]),
        "precision": float(values["precision"]),
        "recall": float(values["recall"]),
        "f1": float(values["f1"]),
        "utility": float(values["normalized_utility"]),
        "normalized_utility": float(values["normalized_utility"]),
        "threshold": float(values["threshold"]),
    }


def seeded_runs(family, allowed_seeds):
    pattern = re.compile(rf"^{re.escape(family)}_seed(\d+)_A_test\.json$")
    found = {}
    for path in METRICS.glob(f"{family}_seed*_A_test.json"):
        match = pattern.match(path.name)
        if match:
            seed = int(match.group(1))
            if seed in allowed_seeds:
                b_path = METRICS / f"{family}_seed{seed}_B_test.json"
                if not b_path.exists():
                    raise FileNotFoundError(
                        f"Missing B_test metrics for {family}_seed{seed}: {b_path}"
                    )
                found[seed] = f"{family}_seed{seed}"
    return [found[seed] for seed in sorted(found)]


def collect_runs():
    families = {
        "logreg": ["logreg"],
        "xgb": seeded_runs("xgb", set(range(42, 47))),
        "lstm": seeded_runs("lstm", set(range(42, 47))),
        "transformer": seeded_runs("transformer", set(range(42, 47))),
    }
    for family, runs in families.items():
        expected = 1 if family == "logreg" else 5
        if len(runs) != expected:
            raise ValueError(
                f"Expected {expected} {family} run(s), found {len(runs)}: {runs}"
            )
    return families


def collect_ablations():
    families = {
        "transformer": seeded_runs("transformer", {42, 43, 44}),
        "transformer_L1": seeded_runs("transformer_L1", {42, 43, 44}),
        "transformer_notime": seeded_runs(
            "transformer_notime", {42, 43, 44}
        ),
    }
    grid_runs = seeded_runs("transformer_grid", {42, 43, 44})
    if grid_runs:
        families["transformer_grid"] = grid_runs
    for family, runs in families.items():
        if len(runs) != 3:
            raise ValueError(
                f"Expected 3 {family} run(s), found {len(runs)}: {runs}"
            )
    return families


def plot_missingness():
    missingness, _, _ = collect_hospital_statistics()
    order = missingness["A"].sort_values(ascending=False).index
    positions = np.arange(len(order))
    width = 0.42
    fig, axis = plt.subplots(figsize=(16, 7))
    axis.bar(
        positions - width / 2,
        missingness["A"].loc[order],
        width,
        label="Hospital A",
    )
    axis.bar(
        positions + width / 2,
        missingness["B"].loc[order],
        width,
        label="Hospital B",
    )
    axis.set_xticks(
        positions,
        order,
        rotation=70,
        ha="right",
        fontsize=14,
    )
    axis.tick_params(axis="y", labelsize=15)
    axis.set_xlabel("Input variable", fontsize=16)
    axis.set_ylabel("Missing patient-hours (%)", fontsize=16)
    axis.legend(fontsize=15)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig_final_missingness.png", dpi=200)
    plt.close(fig)


def plot_roc_pr():
    representatives = [
        ("logreg", "Logistic regression", {}),
        ("xgb_seed42", "XGBoost (seed 42)", {}),
        ("lstm_seed42", "LSTM (seed 42)", {}),
        (
            "transformer_seed42",
            "Transformer (seed 42)",
            {"color": "black", "linewidth": 2},
        ),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    for column, split in enumerate(SPLITS):
        prevalence = None
        for run_name, label, options in representatives:
            predictions = pd.read_csv(
                PREDICTIONS / f"{run_name}_{split}.csv"
            )
            y_true = predictions["y_true"].to_numpy()
            y_prob = predictions["y_prob"].to_numpy()
            auroc = roc_auc_score(y_true, y_prob)
            auprc = average_precision_score(y_true, y_prob)
            expected = load_metrics(run_name, split)
            if f"{auroc:.3f}" != f"{expected['auroc']:.3f}":
                raise ValueError(
                    f"AUROC mismatch for {run_name} {split}: "
                    f"predictions={auroc}, JSON={expected['auroc']}"
                )
            if f"{auprc:.3f}" != f"{expected['auprc']:.3f}":
                raise ValueError(
                    f"AUPRC mismatch for {run_name} {split}: "
                    f"predictions={auprc}, JSON={expected['auprc']}"
                )
            prevalence = float(np.mean(y_true))
            false_positive_rate, true_positive_rate, _ = roc_curve(
                y_true, y_prob
            )
            axes[0, column].plot(
                false_positive_rate,
                true_positive_rate,
                label=f"{label} (AUROC {auroc:.3f})",
                **options,
            )
            precision, recall, _ = precision_recall_curve(y_true, y_prob)
            axes[1, column].plot(
                recall,
                precision,
                label=f"{label} (AUPRC {auprc:.3f})",
                **options,
            )
            print(
                f"ROC/PR check {run_name} {split}: "
                f"AUROC predictions={auroc:.3f}, JSON={expected['auroc']:.3f}; "
                f"AUPRC predictions={auprc:.3f}, JSON={expected['auprc']:.3f}"
            )

        axes[0, column].plot(
            [0, 1], [0, 1], color="gray", linestyle=":", label="Chance"
        )
        axes[1, column].axhline(
            prevalence, color="gray", linestyle=":", label="Chance"
        )
        axes[0, column].set_xlabel(
            f"False positive rate ({SPLIT_LABELS[split]})"
        )
        axes[0, column].set_ylabel("True positive rate")
        axes[1, column].set_xlabel(f"Recall ({SPLIT_LABELS[split]})")
        axes[1, column].set_ylabel("Precision")
        axes[1, column].set_ylim(0, 0.3)
        axes[0, column].legend(fontsize=12)
        axes[1, column].legend(fontsize=12)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig_final_roc_pr.png", dpi=200)
    plt.close(fig)


def metric_values(runs, split, metric):
    return np.asarray(
        [load_metrics(run_name, split)[metric] for run_name in runs],
        dtype=float,
    )


def plot_grouped_metrics(families, output_name):
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    family_names = list(families)
    group_positions = np.arange(len(SPLITS))
    width = 0.8 / len(family_names)
    offsets = (
        np.arange(len(family_names)) - (len(family_names) - 1) / 2
    ) * width

    for axis, (metric, label) in zip(axes, METRIC_COLUMNS):
        for family_index, family in enumerate(family_names):
            means = []
            errors = []
            all_values = []
            for split in SPLITS:
                values = metric_values(families[family], split, metric)
                all_values.append(values)
                means.append(float(values.mean()))
                errors.append(
                    float(values.std(ddof=1)) if len(values) > 1 else 0.0
                )
            centers = group_positions + offsets[family_index]
            axis.bar(
                centers,
                means,
                width,
                yerr=errors,
                capsize=3,
                color=COLORS[family],
                alpha=0.8,
                label=FAMILY_LABELS[family],
            )
            for center, values in zip(centers, all_values):
                axis.scatter(
                    np.full(len(values), center),
                    values,
                    s=18,
                    color="white",
                    edgecolor="black",
                    linewidth=0.6,
                    zorder=3,
                )
        axis.set_xticks(group_positions, [SPLIT_LABELS[s] for s in SPLITS])
        axis.set_ylabel(label)
        if metric == "auroc":
            axis.set_ylim(bottom=0.5)
            axis.axhline(0.5, color="lightgray", linestyle=":", linewidth=1)
        else:
            axis.set_ylim(bottom=0)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=len(family_names),
        frameon=False,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(FIGURES / output_name, dpi=200)
    plt.close(fig)


def format_mean_std(values):
    mean = float(np.mean(values))
    if len(values) == 1:
        return f"{mean:.3f}"
    std = float(np.std(values, ddof=1))
    return f"{mean:.3f} ± {std:.3f}"


def aggregate_table(families):
    rows = []
    for family, runs in families.items():
        for split in SPLITS:
            row = {
                "family": FAMILY_LABELS[family],
                "split": split,
                "n": len(runs),
            }
            for metric in TABLE_METRICS:
                row[metric] = format_mean_std(
                    metric_values(runs, split, metric)
                )
            rows.append(row)
    return pd.DataFrame(rows)


def markdown_table(table):
    headers = table.columns.tolist()
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in table.itertuples(index=False, name=None):
        lines.append("| " + " | ".join(map(str, row)) + " |")
    return "\n".join(lines) + "\n"


def write_table(table, stem):
    csv_path = TABLES / f"{stem}.csv"
    md_path = TABLES / f"{stem}.md"
    table.to_csv(csv_path, index=False)
    md_path.write_text(markdown_table(table), encoding="utf-8")
    print(f"\n{stem}:")
    print(table.to_string(index=False))


def write_tuning_table():
    descriptions = {
        "transformer": "dropout 0.2, wd 0.01, lr 5e-4, no schedule",
        "tune_cos": "+ cosine schedule",
        "tune_drop": "+ cosine, dropout 0.3",
        "tune_wd": "+ cosine, weight decay 0.05",
        "tune_lr": "+ cosine, lr 2.5e-4",
        "tune_both": (
            "+ cosine, dropout 0.3, weight decay 0.05, "
            "lr 2.5e-4 (chosen)"
        ),
    }
    rows = []
    for run_name, description in descriptions.items():
        history = json.loads(
            (METRICS / f"{run_name}_history.json").read_text(encoding="utf-8")
        )
        if not history:
            raise ValueError(f"Empty history for {run_name}")
        best = max(history, key=lambda row: row["val_auprc"])
        metrics = load_metrics(run_name, "A_val")
        rows.append(
            {
                "run": run_name,
                "description": description,
                "best_epoch": int(best["epoch"]),
                "epochs_run": len(history),
                "A_val_AUPRC": f"{metrics['auprc']:.3f}",
                "A_val_utility": f"{metrics['utility']:.3f}",
            }
        )
    write_table(pd.DataFrame(rows), "tuning")


def main():
    plt.rcParams.update(
        {
            "font.size": 16,
            "axes.labelsize": 18,
            "xtick.labelsize": 15,
            "ytick.labelsize": 15,
            "legend.fontsize": 15,
        }
    )
    FIGURES.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)

    families = collect_runs()
    ablations = collect_ablations()

    plot_missingness()
    plot_roc_pr()
    plot_grouped_metrics(families, "fig_final_seed_metrics.png")
    plot_grouped_metrics(ablations, "fig_final_ablation.png")
    write_table(aggregate_table(families), "final_results")
    write_table(aggregate_table(ablations), "ablation")
    write_tuning_table()

    print("\nCreated files:")
    for path in sorted(list(FIGURES.glob("*")) + list(TABLES.glob("*"))):
        print(
            f"{path.relative_to(ROOT).as_posix()}: "
            f"{path.stat().st_size} bytes"
        )


if __name__ == "__main__":
    main()
