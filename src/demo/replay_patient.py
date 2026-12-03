"""Replay one hospital B patient with a trained sepsis transformer."""
import argparse
import json
from contextlib import nullcontext
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import torch

INTERACTIVE_BACKEND = matplotlib.get_backend()

from src.models.dataset import TripletWindowDataset, collate_batch
from src.models.train_transformer import INPUT_KEYS, sigmoid
from src.models.transformer import SepsisTransformer


ROOT = Path(__file__).resolve().parents[2]
CHECKPOINTS = ROOT / "checkpoints"
METRICS = ROOT / "results" / "metrics"
PREDICTIONS = ROOT / "results" / "predictions"
RAW_B = ROOT / "data" / "raw" / "training_setB"
DEMO_RESULTS = ROOT / "results" / "demo"
INFERENCE_BATCH_SIZE = 256

# Selected from transformer_seed42_B_test predictions using these rules:
# caught: first alert 10 hours before onset with no earlier alerts;
# quiet: non-septic with no alerts; missed: septic and never alerted.
CASES = {
    "caught": "p113407",
    "quiet": "p100006",
    "missed": "p100047",
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Replay a hospital B patient hour by hour."
    )
    parser.add_argument("--model", default="transformer_seed42")
    patient = parser.add_mutually_exclusive_group()
    patient.add_argument("--patient")
    patient.add_argument("--case", choices=CASES)
    parser.add_argument(
        "--speed",
        type=float,
        default=0.15,
        help="Seconds to pause after revealing each hour.",
    )
    parser.add_argument("--no-show", action="store_true")
    parser.add_argument("--save", action="store_true")
    parser.add_argument("--gif", action="store_true")
    parser.add_argument(
        "--summary",
        action="store_true",
        help="Print hospital-B-wide alert statistics and exit.",
    )
    args = parser.parse_args()
    if args.speed < 0:
        parser.error("--speed must be non-negative.")
    if not args.summary and args.patient is None and args.case is None:
        parser.error("one of --patient or --case is required unless using --summary")
    return args


def model_paths(model_name):
    return (
        CHECKPOINTS / f"{model_name}.pt",
        METRICS / f"{model_name}_threshold.json",
        PREDICTIONS / f"{model_name}_B_test.csv",
    )


def load_threshold(path):
    with path.open(encoding="utf-8") as handle:
        return float(json.load(handle)["threshold"])


def load_predictions(path):
    predictions = pd.read_csv(
        path,
        dtype={"patient_id": str, "hour": int, "y_true": int, "y_prob": float},
    )
    required = {"patient_id", "hour", "y_true", "y_prob"}
    missing = required.difference(predictions.columns)
    if missing:
        raise ValueError(f"{path} is missing columns: {sorted(missing)}")
    return predictions


def print_summary(predictions, threshold):
    patient_rows = []
    for patient_id, rows in predictions.groupby("patient_id", sort=False):
        rows = rows.sort_values("hour")
        positive = rows.loc[rows["y_true"].eq(1), "hour"]
        alerts = rows.loc[rows["y_prob"].ge(threshold), "hour"]
        septic = not positive.empty
        onset = int(positive.iloc[0]) + 6 if septic else None
        first_alert = int(alerts.iloc[0]) if not alerts.empty else None
        patient_rows.append(
            {
                "patient_id": patient_id,
                "septic": septic,
                "first_alert": first_alert,
                "early_by_6": (
                    septic
                    and first_alert is not None
                    and onset - first_alert >= 6
                ),
                "never_alerted": first_alert is None,
            }
        )
    patients = pd.DataFrame(patient_rows)
    septic = patients["septic"]
    non_septic = ~septic
    septic_count = int(septic.sum())
    non_septic_count = int(non_septic.sum())
    early_count = int(patients.loc[septic, "early_by_6"].sum())
    missed_count = int(patients.loc[septic, "never_alerted"].sum())
    quiet_count = int(patients.loc[non_septic, "never_alerted"].sum())

    print(f"Hospital B summary for threshold {threshold:.6f}")
    print(f"Septic patients: {septic_count}")
    print(f"Non-septic patients: {non_septic_count}")
    print(
        "Septic patients first alerted at least 6 h before onset: "
        f"{early_count} ({100 * early_count / septic_count:.1f}%)"
    )
    print(
        "Septic patients never alerted: "
        f"{missed_count} ({100 * missed_count / septic_count:.1f}%)"
    )
    print(
        "Non-septic patients with zero alerts: "
        f"{quiet_count} ({100 * quiet_count / non_septic_count:.1f}%)"
    )


def load_model(checkpoint_path):
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )
    model = SepsisTransformer(**checkpoint["config"]["model"])
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model


def predict_patient(model, dataset):
    logits = np.empty(len(dataset), dtype=np.float64)
    with torch.no_grad():
        for start in range(0, len(dataset), INFERENCE_BATCH_SIZE):
            indices = list(
                range(start, min(start + INFERENCE_BATCH_SIZE, len(dataset)))
            )
            batch = collate_batch([dataset[index] for index in indices])
            batch_logits = model(*(batch[key] for key in INPUT_KEYS))
            logits[batch["index"].numpy()] = (
                batch_logits.float().cpu().numpy()
            )
    return sigmoid(logits)


def patient_details(rows, threshold):
    positive = rows.loc[rows["y_true"].eq(1), "hour"]
    alert_rows = rows.loc[rows["probability"].ge(threshold), "hour"]
    first_positive = int(positive.iloc[0]) if not positive.empty else None
    onset = first_positive + 6 if first_positive is not None else None
    first_alert = int(alert_rows.iloc[0]) if not alert_rows.empty else None
    lead_time = (
        onset - first_alert
        if onset is not None and first_alert is not None
        else None
    )
    return first_positive, onset, first_alert, lead_time


def verdict(onset, first_alert, lead_time):
    if onset is None and first_alert is None:
        return "No alerts; patient never developed sepsis"
    if onset is None:
        return (
            f"First alert at hour {first_alert}; "
            "patient never developed sepsis"
        )
    if first_alert is None or first_alert >= onset:
        return f"Missed: no alert before onset at hour {onset}"
    return (
        f"First alert at hour {first_alert}, {lead_time} h before "
        f"sepsis onset (hour {onset})"
    )


def build_figure(
    plt,
    patient_id,
    model_name,
    hours,
    probabilities,
    threshold,
    raw,
    first_positive,
    onset,
):
    fig, (risk_axis, vital_axis) = plt.subplots(
        2,
        1,
        figsize=(14, 8),
        dpi=100,
        sharex=True,
        gridspec_kw={"height_ratios": [1.1, 1]},
    )
    fig.suptitle(
        f"Patient {patient_id}, hospital B (never seen in training): "
        f"{model_name}",
        fontsize=16,
    )
    risk_line, = risk_axis.plot(
        [],
        [],
        marker="o",
        markersize=3,
        linewidth=1.8,
        color="tab:blue",
        label="Predicted risk",
    )
    risk_axis.axhline(
        threshold,
        color="tab:red",
        linestyle="--",
        linewidth=1.5,
        label="alert threshold",
    )
    if first_positive is not None:
        risk_axis.axvspan(
            first_positive,
            hours[-1],
            color="tab:red",
            alpha=0.10,
            label="6 h before onset and after",
        )
        risk_axis.axvline(
            onset,
            color="tab:red",
            linewidth=1.5,
            label="sepsis onset",
        )
    risk_axis.set_ylim(0, 1)
    risk_axis.set_ylabel("Predicted sepsis risk", fontsize=12)
    risk_handles, risk_labels = risk_axis.get_legend_handles_labels()
    risk_axis.grid(alpha=0.2)

    vital_lines = {}
    vital_styles = {
        "HR": ("tab:blue", "o"),
        "SBP": ("tab:orange", "s"),
        "Resp": ("tab:green", "^"),
    }
    for variable, (color, marker) in vital_styles.items():
        line, = vital_axis.plot(
            [],
            [],
            linestyle="None",
            marker=marker,
            markersize=4,
            color=color,
            label=variable,
        )
        vital_lines[variable] = line
    vital_axis.set_xlabel("Hour since first recorded row (hours)", fontsize=12)
    vital_axis.set_ylabel("Measured value", fontsize=12)
    vital_handles, vital_labels = vital_axis.get_legend_handles_labels()
    vital_axis.grid(alpha=0.2)
    final_hour = max(int(hours[-1]), 1)
    vital_axis.set_xlim(0, final_hour)
    measured = raw[["HR", "SBP", "Resp"]].to_numpy(dtype=float)
    finite_values = measured[np.isfinite(measured)]
    if finite_values.size:
        low, high = float(finite_values.min()), float(finite_values.max())
        margin = max((high - low) * 0.08, 1.0)
        vital_axis.set_ylim(low - margin, high + margin)
    fig.tight_layout(rect=(0, 0, 1, 0.88), h_pad=3.0)
    risk_axis.legend(
        risk_handles,
        risk_labels,
        loc="lower left",
        bbox_to_anchor=(0, 1.01),
        ncol=len(risk_labels),
        frameon=False,
        fontsize=12,
    )
    vital_axis.legend(
        vital_handles,
        vital_labels,
        loc="lower left",
        bbox_to_anchor=(0, 1.01),
        ncol=len(vital_labels),
        frameon=False,
        fontsize=12,
    )
    return fig, risk_axis, risk_line, vital_lines


def animate(
    args,
    patient_id,
    rows,
    raw,
    threshold,
    first_positive,
    onset,
    first_alert,
    lead_time,
    verdict_text,
):
    matplotlib.use(
        "Agg" if args.no_show else INTERACTIVE_BACKEND,
        force=True,
    )
    import matplotlib.pyplot as plt
    from matplotlib.animation import PillowWriter

    plt.rcParams.update(
        {
            "font.size": 12,
            "axes.labelsize": 12,
            "xtick.labelsize": 12,
            "ytick.labelsize": 12,
            "legend.fontsize": 12,
        }
    )
    if not args.no_show:
        plt.ion()

    hours = rows["hour"].to_numpy(dtype=int)
    probabilities = rows["probability"].to_numpy(dtype=float)
    fig, risk_axis, risk_line, vital_lines = build_figure(
        plt,
        patient_id,
        args.model,
        hours,
        probabilities,
        threshold,
        raw,
        first_positive,
        onset,
    )
    annotation = None
    verdict_box = None
    DEMO_RESULTS.mkdir(parents=True, exist_ok=True)
    stem = f"{args.model}_{patient_id}"
    gif_path = DEMO_RESULTS / f"{stem}.gif"
    writer = PillowWriter(fps=max(1, round(1 / max(args.speed, 0.01))))
    writing = (
        writer.saving(fig, gif_path, dpi=100)
        if args.gif
        else nullcontext()
    )

    with writing:
        for index, (hour, probability) in enumerate(
            zip(hours, probabilities)
        ):
            risk_line.set_data(hours[: index + 1], probabilities[: index + 1])
            for variable, line in vital_lines.items():
                values = raw[variable].iloc[: index + 1]
                measured = values.notna().to_numpy()
                line.set_data(hours[: index + 1][measured], values[measured])
            if hour == first_alert and annotation is None:
                risk_axis.scatter(
                    [hour],
                    [probability],
                    marker="*",
                    s=180,
                    color="darkred",
                    zorder=5,
                )
                text = (
                    f"first alert: {lead_time} h before onset"
                    if lead_time is not None
                    else "first alert"
                )
                annotation = risk_axis.annotate(
                    text,
                    xy=(hour, probability),
                    xytext=(12, 24),
                    textcoords="offset points",
                    bbox={
                        "boxstyle": "round,pad=0.3",
                        "facecolor": "white",
                        "edgecolor": "darkred",
                        "alpha": 0.9,
                    },
                    arrowprops={"arrowstyle": "->", "color": "darkred"},
                    fontsize=12,
                )
            if index == len(hours) - 1 and verdict_box is None:
                verdict_box = risk_axis.text(
                    0.02,
                    0.95,
                    verdict_text,
                    transform=risk_axis.transAxes,
                    ha="left",
                    va="top",
                    fontsize=13,
                    bbox={
                        "boxstyle": "round,pad=0.35",
                        "facecolor": "white",
                        "edgecolor": "lightgray",
                        "alpha": 0.9,
                    },
                )
            fig.canvas.draw_idle()
            if args.gif:
                writer.grab_frame()
            if not args.no_show:
                plt.pause(args.speed)
            alert = " | ALERT" if probability >= threshold else ""
            print(
                f"hour {hour} | risk {probability:.2f}{alert}",
                flush=True,
            )

    if args.save:
        png_path = DEMO_RESULTS / f"{stem}.png"
        fig.savefig(png_path, dpi=100)
        print(f"Saved {png_path.relative_to(ROOT).as_posix()}")
    if args.gif:
        print(f"Saved {gif_path.relative_to(ROOT).as_posix()}")
    if not args.no_show:
        plt.ioff()
        plt.show()
    else:
        plt.close(fig)


def main():
    args = parse_args()
    checkpoint_path, threshold_path, predictions_path = model_paths(args.model)
    threshold = load_threshold(threshold_path)
    predictions = load_predictions(predictions_path)
    if args.summary:
        print_summary(predictions, threshold)
        return

    patient_id = args.patient or CASES[args.case]
    evaluated = (
        predictions.loc[predictions["patient_id"].eq(patient_id)]
        .sort_values("hour")
        .reset_index(drop=True)
    )
    if evaluated.empty:
        raise ValueError(
            f"Patient {patient_id!r} is absent from {predictions_path.name}."
        )

    model = load_model(checkpoint_path)
    dataset = TripletWindowDataset("B_test", patient_ids=[patient_id])
    probabilities = predict_patient(model, dataset)
    rows = dataset.labels.rename(columns={"y": "y_true"}).copy()
    rows["probability"] = probabilities
    rows = rows.sort_values("hour").reset_index(drop=True)
    rows["y_true"] = rows["y_true"].astype(int)
    if not rows[["patient_id", "hour", "y_true"]].equals(
        evaluated[["patient_id", "hour", "y_true"]]
    ):
        raise ValueError(
            "Dataset rows do not match evaluated prediction identifiers "
            "and labels for this patient."
        )
    max_difference = float(
        np.max(np.abs(rows["probability"] - evaluated["y_prob"]))
    )
    if max_difference < 1e-3:
        comparison = "matches evaluated predictions"
    else:
        comparison = "WARNING: does not match evaluated predictions"
    print(f"max abs difference: {max_difference:.6g}; {comparison}")

    raw = pd.read_csv(RAW_B / f"{patient_id}.psv", sep="|")
    if len(raw) != len(rows):
        raise ValueError(
            f"Raw row count {len(raw)} does not match prediction row count "
            f"{len(rows)} for {patient_id}."
        )
    first_positive, onset, first_alert, lead_time = patient_details(
        rows, threshold
    )
    verdict_text = verdict(onset, first_alert, lead_time)
    print(
        f"Patient: {patient_id} | hospital B, never seen in training | "
        f"model: {args.model} | threshold: {threshold:.6f}"
    )
    animate(
        args,
        patient_id,
        rows,
        raw,
        threshold,
        first_positive,
        onset,
        first_alert,
        lead_time,
        verdict_text,
    )
    print(verdict_text)


if __name__ == "__main__":
    main()
