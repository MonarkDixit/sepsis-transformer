"""Shared helpers for the analyses in src/analysis/.

All analyses read the standard prediction files written by every model,
results/predictions/<model>_<split>.csv (patient_id, hour, y_true, y_prob),
and the decision threshold the evaluator chose on A_val,
results/metrics/<model>_threshold.json. They never retrain anything.

Fast utility score. The Challenge utility is a sum over patient-hours, and
each hour's contribution depends only on whether that hour alerts. So for
every row we precompute its utility if it alerts (u_alert) and if it does not
(u_quiet), following third_party/evaluate_sepsis_score.py exactly. The score
for any binary prediction is then a vectorized sum, which makes threshold
sweeps and bootstrap resampling cheap. `python -m src.analysis.common`
checks this against the official per-patient code.

Onset: as in the official code, t_sepsis = (first hour with label 1) + 6,
because the Challenge labels start 6 hours before Sepsis-3 onset.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
PREDICTIONS = RESULTS / "predictions"
METRICS = RESULTS / "metrics"
FIGURES = RESULTS / "figures"
ANALYSIS = RESULTS / "analysis"

TEST_SPLITS = ["A_test", "B_test"]
MAIN_MODELS = ["logreg", "xgb", "transformer"]
LEAK_MODELS = ["logreg_iculos", "xgb_iculos"]
DISPLAY_NAMES = {
    "logreg": "Logistic regression",
    "xgb": "XGBoost",
    "lstm": "LSTM",
    "transformer": "Transformer",
    "transformer_L1": "Transformer, 1 layer",
    "transformer_notime": "Transformer, no time embedding",
    "transformer_grid": "Transformer, grid input",
    "logreg_iculos": "Logistic regression + ICULOS (leak)",
    "xgb_iculos": "XGBoost + ICULOS (leak)",
}

# Official Challenge utility parameters.
DT_EARLY, DT_OPTIMAL, DT_LATE = -12, -6, 3
MAX_U_TP, MIN_U_FN, U_FP = 1.0, -2.0, -0.05


def display_name(model):
    for key in sorted(DISPLAY_NAMES, key=len, reverse=True):
        if model == key or model.startswith(f"{key}_seed"):
            suffix = model[len(key):].replace("_seed", " seed ")
            return DISPLAY_NAMES[key] + suffix
    return model


def output_dir():
    ANALYSIS.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    return ANALYSIS


def available_models(names):
    """Keep only models whose A_test and B_test prediction files exist."""
    found = [m for m in names
             if all((PREDICTIONS / f"{m}_{s}.csv").exists() for s in TEST_SPLITS)]
    missing = sorted(set(names) - set(found))
    if missing:
        print(f"skipping models without prediction files: {missing}")
    return found


def load_predictions(model, split):
    frame = pd.read_csv(PREDICTIONS / f"{model}_{split}.csv")
    frame = frame.sort_values(["patient_id", "hour"], ignore_index=True)
    return add_patient_columns(frame)


def load_threshold(model):
    data = json.loads((METRICS / f"{model}_threshold.json").read_text(encoding="utf-8"))
    return float(data["threshold"])


def add_patient_columns(frame):
    """Add onset, record position and per-row utility terms.

    Columns added:
      septic        patient ever has y_true = 1
      t_sepsis      first positive hour + 6 (NaN if never septic)
      rel_onset     hour - t_sepsis (NaN if never septic)
      record_len    number of rows of the patient
      u_alert       utility of this row if it alerts
      u_quiet       utility of this row if it does not alert
      best_alert    row alerts in the official 'best' reference prediction
    """
    frame = frame.copy()
    group = frame.groupby("patient_id", sort=False)
    first_positive = frame["hour"].where(frame["y_true"] == 1).groupby(
        frame["patient_id"], sort=False).transform("min")
    frame["septic"] = first_positive.notna()
    frame["t_sepsis"] = first_positive - DT_OPTIMAL
    frame["rel_onset"] = frame["hour"] - frame["t_sepsis"]
    frame["record_len"] = group["hour"].transform("size")

    # Row position within the patient (the official code indexes rows, and
    # hour equals the row index in our data, but use the position to be safe).
    position = group.cumcount().to_numpy()
    first_positive_position = pd.Series(
        np.where(frame["y_true"] == 1, position, np.nan)
    ).groupby(frame["patient_id"].to_numpy(), sort=False).transform("min").to_numpy()
    d = position - (first_positive_position - DT_OPTIMAL)  # NaN for non-septic

    m_1 = MAX_U_TP / (DT_OPTIMAL - DT_EARLY)
    b_1 = -m_1 * DT_EARLY
    m_2 = -MAX_U_TP / (DT_LATE - DT_OPTIMAL)
    b_2 = -m_2 * DT_LATE
    m_3 = MIN_U_FN / (DT_LATE - DT_OPTIMAL)
    b_3 = -m_3 * DT_OPTIMAL

    septic = frame["septic"].to_numpy()
    with np.errstate(invalid="ignore"):
        early = septic & (d <= DT_OPTIMAL)
        late = septic & (d > DT_OPTIMAL) & (d <= DT_LATE)
    u_alert = np.where(septic, 0.0, U_FP)
    u_alert = np.where(early, np.maximum(m_1 * d + b_1, U_FP), u_alert)
    u_alert = np.where(late, m_2 * d + b_2, u_alert)
    u_quiet = np.where(late, m_3 * d + b_3, 0.0)
    with np.errstate(invalid="ignore"):
        best = septic & (d >= DT_EARLY) & (d <= DT_LATE)

    frame["u_alert"] = u_alert
    frame["u_quiet"] = u_quiet
    frame["best_alert"] = best
    return frame


def utility_terms(frame, alerts):
    """Observed, best and no-alert utility totals for a binary prediction."""
    alerts = np.asarray(alerts, dtype=bool)
    u_alert, u_quiet = frame["u_alert"].to_numpy(), frame["u_quiet"].to_numpy()
    observed = np.where(alerts, u_alert, u_quiet).sum()
    best = np.where(frame["best_alert"].to_numpy(), u_alert, u_quiet).sum()
    inaction = u_quiet.sum()
    return observed, best, inaction


def normalized_utility(frame, alerts):
    observed, best, inaction = utility_terms(frame, alerts)
    return (observed - inaction) / (best - inaction)


def per_patient_utility(frame, alerts):
    """Per-patient (observed, best, inaction) sums, for bootstrap resampling."""
    alerts = np.asarray(alerts, dtype=bool)
    u_alert, u_quiet = frame["u_alert"].to_numpy(), frame["u_quiet"].to_numpy()
    parts = pd.DataFrame({
        "patient_id": frame["patient_id"].to_numpy(),
        "observed": np.where(alerts, u_alert, u_quiet),
        "best": np.where(frame["best_alert"].to_numpy(), u_alert, u_quiet),
        "inaction": u_quiet,
    })
    return parts.groupby("patient_id", sort=False).sum()


def write_csv(frame, name):
    path = output_dir() / name
    frame.to_csv(path, index=False)
    print(f"wrote {path.relative_to(ROOT)} ({len(frame)} rows)")
    return path


def main():
    """Check the fast utility against the official code and the evaluator."""
    from third_party.evaluate_sepsis_score import compute_prediction_utility

    model = "transformer" if (PREDICTIONS / "transformer_A_test.csv").exists() else "xgb"
    threshold = load_threshold(model)
    for split in TEST_SPLITS:
        frame = load_predictions(model, split)
        alerts = frame["y_prob"].to_numpy() >= threshold

        # Per-patient comparison with the official function on a sample.
        rng = np.random.default_rng(0)
        septic_ids = frame.loc[frame["septic"], "patient_id"].unique()
        other_ids = frame.loc[~frame["septic"], "patient_id"].unique()
        sample = np.concatenate([rng.choice(septic_ids, 150, replace=False),
                                 rng.choice(other_ids, 150, replace=False)])
        parts = per_patient_utility(frame, alerts)
        max_diff = 0.0
        for pid in sample:
            rows = frame["patient_id"].to_numpy() == pid
            labels = frame.loc[rows, "y_true"].to_numpy(dtype=int)
            predicted = alerts[rows].astype(int)
            official = compute_prediction_utility(labels, predicted)
            max_diff = max(max_diff, abs(official - parts.at[pid, "observed"]))
        fast = normalized_utility(frame, alerts)
        reported = json.loads((METRICS / f"{model}_{split}.json").read_text())["normalized_utility"]
        print(f"{model} {split}: max per-patient difference vs official over "
              f"{len(sample)} patients = {max_diff:.2e}; normalized utility fast={fast:.10f} "
              f"evaluator={reported:.10f}")
        assert max_diff < 1e-9 and abs(fast - reported) < 1e-9
    print("fast utility matches the official code: ok")


if __name__ == "__main__":
    main()
