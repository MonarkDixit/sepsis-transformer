"""Lead time of alerts and risk around sepsis onset (proposal question Q4).

For each model and test split, at the model's fixed threshold (chosen on
A_val by the evaluator):

Septic patients (onset t_sepsis = first positive hour + 6):
  - detected: the first alert comes no later than t_sepsis + 3 hours, the
    last hour the Challenge utility rewards.
  - lead time: t_sepsis minus the hour of that first alert (positive = before
    onset). Reported as median and interquartile range over detected
    patients, and as the share of all septic patients alerted at least 6 and
    at least 12 hours before onset.
  - Patients whose labels are already positive at hour 0 (onset within the
    first 6 hours) cannot be warned 6 hours early; they are counted
    separately and excluded from the lead-time numbers.
Non-septic patients:
  - share with at least one alert, and alerts per 100 patient-hours.

Risk curves: each model's scores are converted to percentiles within the
split, so models with different calibration are comparable. The curve shows
the mean percentile of septic patients by hour relative to onset, against
the mean percentile of non-septic hours.

Outputs:
  results/analysis/lead_time_summary.csv
  results/analysis/lead_time_patients.csv
  results/analysis/risk_curve.csv
  results/figures/analysis_risk_curves.png
  results/figures/analysis_lead_time.png

Usage: python -m src.analysis.lead_time [--models logreg xgb transformer]
"""
import argparse

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.analysis.common import (
    FIGURES, MAIN_MODELS, TEST_SPLITS, available_models, display_name,
    load_predictions, load_threshold, write_csv,
)

CURVE_HOURS = range(-24, 4)
SITE = {"A_test": "Hospital A (test)", "B_test": "Hospital B (external)"}


def patient_table(frame, threshold):
    alerts = frame["y_prob"].to_numpy() >= threshold
    frame = frame.assign(alert=alerts)
    first_alert = frame["hour"].where(frame["alert"]).groupby(frame["patient_id"], sort=False).min()
    per_patient = frame.groupby("patient_id", sort=False).agg(
        septic=("septic", "first"),
        t_sepsis=("t_sepsis", "first"),
        hours=("hour", "size"),
        alert_hours=("alert", "sum"),
    )
    per_patient["first_alert"] = first_alert
    per_patient["positive_at_start"] = per_patient["septic"] & (per_patient["t_sepsis"] <= 6)
    per_patient["detected"] = per_patient["septic"] & (
        per_patient["first_alert"] <= per_patient["t_sepsis"] + 3)
    per_patient["lead_hours"] = np.where(
        per_patient["detected"], per_patient["t_sepsis"] - per_patient["first_alert"], np.nan)
    return per_patient.reset_index()


def summarize(per_patient, model, split, threshold):
    septic = per_patient[per_patient["septic"]]
    evaluable = septic[~septic["positive_at_start"]]
    detected = evaluable[evaluable["detected"]]
    clean = per_patient[~per_patient["septic"]]
    lead = detected["lead_hours"]
    return {
        "model": model,
        "split": split,
        "threshold": threshold,
        "septic_patients": len(septic),
        "positive_at_start": int(septic["positive_at_start"].sum()),
        "evaluable_septic": len(evaluable),
        "detected_pct": 100 * len(detected) / max(len(evaluable), 1),
        "alerted_6h_early_pct": 100 * (evaluable["lead_hours"] >= 6).sum() / max(len(evaluable), 1),
        "alerted_12h_early_pct": 100 * (evaluable["lead_hours"] >= 12).sum() / max(len(evaluable), 1),
        "median_lead_hours": float(lead.median()) if len(lead) else np.nan,
        "lead_q25": float(lead.quantile(0.25)) if len(lead) else np.nan,
        "lead_q75": float(lead.quantile(0.75)) if len(lead) else np.nan,
        "nonseptic_patients": len(clean),
        "nonseptic_alerted_pct": 100 * (clean["alert_hours"] > 0).mean(),
        "nonseptic_alerts_per_100h": 100 * clean["alert_hours"].sum() / clean["hours"].sum(),
    }


def risk_curve(frame, model, split):
    percentile = frame["y_prob"].rank(pct=True).to_numpy() * 100
    frame = frame.assign(percentile=percentile)
    septic = frame[frame["septic"] & (frame["t_sepsis"] > 6)]
    rows = []
    for offset in CURVE_HOURS:
        values = septic.loc[septic["rel_onset"] == offset, "percentile"]
        if len(values):
            rows.append({
                "model": model, "split": split, "hours_from_onset": offset,
                "mean_percentile": values.mean(),
                "ci95": 1.96 * values.std(ddof=1) / np.sqrt(len(values)),
                "patients": len(values),
            })
    baseline = frame.loc[~frame["septic"], "percentile"].mean()
    for row in rows:
        row["nonseptic_mean_percentile"] = baseline
    return rows


def plot_risk_curves(curves, models):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for axis, split in zip(axes, TEST_SPLITS):
        part = curves[curves["split"] == split]
        for model in models:
            line = part[part["model"] == model]
            if line.empty:
                continue
            style = {"color": "black", "linewidth": 2.2} if model.startswith("transformer") else {}
            axis.plot(line["hours_from_onset"], line["mean_percentile"],
                      label=display_name(model), **style)
            axis.fill_between(line["hours_from_onset"],
                              line["mean_percentile"] - line["ci95"],
                              line["mean_percentile"] + line["ci95"], alpha=0.15,
                              color=style.get("color"))
        baseline = part["nonseptic_mean_percentile"].mean()
        axis.axhline(baseline, color="gray", linestyle=":", label="Non-septic hours (mean)")
        axis.axvline(0, color="gray", linestyle="--", linewidth=1)
        axis.axvspan(-12, -6, color="green", alpha=0.06)
        axis.set_title(SITE[split])
        axis.set_xlabel("Hours from sepsis onset")
        axis.set_xticks(range(-24, 4, 3))
    axes[0].set_ylabel("Mean risk-score percentile (septic patients)")
    axes[0].legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    path = FIGURES / "analysis_risk_curves.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"wrote {path.name}")


def plot_lead_summary(summary, models):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    width = 0.8 / len(models)
    measures = [("detected_pct", "Septic: alerted\nby onset + 3 h"),
                ("alerted_6h_early_pct", "Septic: alerted\n6+ h before onset"),
                ("alerted_12h_early_pct", "Septic: alerted\n12+ h before onset"),
                ("nonseptic_alerted_pct", "Non-septic:\nany alert")]
    positions = np.arange(len(measures))
    for axis, split in zip(axes, TEST_SPLITS):
        part = summary[summary["split"] == split].set_index("model")
        for i, model in enumerate(models):
            if model not in part.index:
                continue
            values = [part.at[model, key] for key, _ in measures]
            color = "black" if model.startswith("transformer") else None
            bars = axis.bar(positions + (i - (len(models) - 1) / 2) * width, values, width,
                            label=display_name(model), color=color)
            axis.bar_label(bars, fmt="%.0f", fontsize=7, padding=1)
        axis.set_xticks(positions)
        axis.set_xticklabels([label for _, label in measures], fontsize=8)
        axis.set_title(SITE[split])
    axes[0].set_ylabel("% of patients")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    path = FIGURES / "analysis_lead_time.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"wrote {path.name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--models", nargs="+", default=MAIN_MODELS)
    args = parser.parse_args()
    models = available_models(args.models)

    summaries, patients, curves = [], [], []
    for model in models:
        threshold = load_threshold(model)
        for split in TEST_SPLITS:
            frame = load_predictions(model, split)
            per_patient = patient_table(frame, threshold)
            summaries.append(summarize(per_patient, model, split, threshold))
            patients.append(per_patient.assign(model=model, split=split))
            curves.extend(risk_curve(frame, model, split))

    summary = pd.DataFrame(summaries)
    curves = pd.DataFrame(curves)
    write_csv(summary, "lead_time_summary.csv")
    write_csv(pd.concat(patients, ignore_index=True), "lead_time_patients.csv")
    write_csv(curves, "risk_curve.csv")
    plot_risk_curves(curves, models)
    plot_lead_summary(summary, models)

    columns = ["model", "split", "evaluable_septic", "detected_pct", "alerted_6h_early_pct",
               "alerted_12h_early_pct", "median_lead_hours", "lead_q25", "lead_q75",
               "nonseptic_alerted_pct", "nonseptic_alerts_per_100h"]
    print(summary[columns].round(1).to_string(index=False))


if __name__ == "__main__":
    main()
