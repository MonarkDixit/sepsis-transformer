"""Train logistic-regression and XGBoost sepsis baselines."""
import argparse
from pathlib import Path
import time
import warnings

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src.eval.evaluate import evaluate


ROOT = Path(__file__).resolve().parents[2]
PROCESSED = ROOT / "data" / "processed"
PREDICTIONS = ROOT / "results" / "predictions"
METRICS = ROOT / "results" / "metrics"
FIGURES = ROOT / "results" / "figures"
CHECKPOINTS = ROOT / "checkpoints"
SPLITS = ["A_val", "A_test", "B_test"]


def load_grid(split):
    return pd.read_parquet(PROCESSED / f"grid_{split}.parquet")


def choose_training_rows(train, fraction):
    patient_ids = np.array(sorted(train["patient_id"].unique()))
    if fraction == 1:
        selected = patient_ids
    else:
        count = max(1, int(round(len(patient_ids) * fraction)))
        selected = np.random.default_rng(42).choice(
            patient_ids,
            size=count,
            replace=False,
        )
    return train.loc[train["patient_id"].isin(selected)], len(selected)


def write_predictions(model_name, split, grid, probabilities):
    frame = pd.DataFrame(
        {
            "patient_id": grid["patient_id"],
            "hour": grid["hour"],
            "y_true": grid["y"],
            "y_prob": probabilities,
        }
    )
    path = PREDICTIONS / f"{model_name}_{split}.csv"
    frame.to_csv(path, index=False)
    print(f"{path.name}: rows={len(frame)}")


def train_logistic(train, features, seed):
    pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "model",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=2000,
                    random_state=seed,
                ),
            ),
        ]
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        pipeline.fit(train[features].fillna(0), train["y"])
    convergence = [
        warning for warning in caught if issubclass(warning.category, ConvergenceWarning)
    ]
    return pipeline, convergence


def train_xgboost(train, validation, features, scale_pos_weight, seed):
    model = XGBClassifier(
        tree_method="hist",
        device="cpu",
        n_estimators=1000,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,
        eval_metric="aucpr",
        early_stopping_rounds=50,
        random_state=seed,
        n_jobs=-1,
    )
    model.fit(
        train[features],
        train["y"],
        eval_set=[(validation[features], validation["y"])],
        verbose=False,
    )
    return model


def plot_importances(importances):
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    for axis, model_name in zip(axes, ["xgb", "xgb_iculos"]):
        scores = pd.Series(importances[model_name], dtype=float)
        top = scores.sort_values(ascending=False).head(20).sort_values()
        top.plot.barh(ax=axis)
        axis.set_title(model_name)
        axis.set_xlabel("Gain")
        axis.set_ylabel("Feature")
    fig.tight_layout()
    fig.savefig(FIGURES / "xgb_importance.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-frac", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--models",
        nargs="+",
        choices=["logreg", "xgb", "logreg_iculos", "xgb_iculos"],
        default=["logreg", "xgb", "logreg_iculos", "xgb_iculos"],
    )
    parser.add_argument("--name-suffix", default="")
    args = parser.parse_args()
    if not 0 < args.train_frac <= 1:
        raise ValueError("--train-frac must be in the interval (0, 1].")

    total_started = time.monotonic()
    PREDICTIONS.mkdir(parents=True, exist_ok=True)
    METRICS.mkdir(parents=True, exist_ok=True)
    CHECKPOINTS.mkdir(parents=True, exist_ok=True)

    grids = {
        "A_train": load_grid("A_train"),
        "A_val": load_grid("A_val"),
        "A_test": load_grid("A_test"),
        "B_test": load_grid("B_test"),
    }
    excluded = {"patient_id", "hour", "y", "ICULOS"}
    main_features = [
        column for column in grids["A_train"].columns if column not in excluded
    ]
    iculos_features = main_features + ["ICULOS"]
    print(
        f"Feature sets: main={len(main_features)}, "
        f"with_iculos={len(iculos_features)}, "
        f"main_has_ICULOS={'ICULOS' in main_features}, "
        f"main_has_hour={'hour' in main_features}, "
        f"with_iculos_has_hour={'hour' in iculos_features}"
    )

    train, patient_count = choose_training_rows(
        grids["A_train"],
        args.train_frac,
    )
    positives = int(grids["A_train"]["y"].sum())
    negatives = len(grids["A_train"]) - positives
    scale_pos_weight = negatives / positives
    print(
        f"Training fraction={args.train_frac}, patients={patient_count}, "
        f"rows={len(train)}, full_A_train_scale_pos_weight={scale_pos_weight:.6f}"
    )

    model_specs = [
        ("logreg", "logreg", main_features),
        ("xgb", "xgb", main_features),
        ("logreg_iculos", "logreg", iculos_features),
        ("xgb_iculos", "xgb", iculos_features),
    ]
    model_specs = [
        spec for spec in model_specs if spec[0] in args.models
    ]
    summary_rows = []
    importances = {}

    for model_name, model_type, features in model_specs:
        output_name = f"{model_name}{args.name_suffix}"
        training_started = time.monotonic()
        if model_type == "logreg":
            model, convergence = train_logistic(train, features, args.seed)
            training_seconds = time.monotonic() - training_started
            print(
                f"{output_name}: training_seconds={training_seconds:.3f}, "
                f"ConvergenceWarning_count={len(convergence)}"
            )
            for warning in convergence:
                print(f"{output_name} ConvergenceWarning: {warning.message}")
        else:
            model = train_xgboost(
                train,
                grids["A_val"],
                features,
                scale_pos_weight,
                args.seed,
            )
            training_seconds = time.monotonic() - training_started
            print(
                f"{output_name}: training_seconds={training_seconds:.3f}, "
                f"best_iteration={model.best_iteration}"
            )
            importances[model_name] = model.get_booster().get_score(
                importance_type="gain"
            )

        joblib.dump(model, CHECKPOINTS / f"{output_name}.joblib")

        for split in SPLITS:
            feature_frame = grids[split][features]
            if model_type == "logreg":
                feature_frame = feature_frame.fillna(0)
            probabilities = model.predict_proba(feature_frame)[:, 1]
            if not np.isfinite(probabilities).all():
                raise ValueError(
                    f"{output_name} produced NaN or infinite probabilities on {split}."
                )
            write_predictions(output_name, split, grids[split], probabilities)
            metrics = evaluate(output_name, split)
            print(
                f"{output_name} {split}: AUROC={metrics['auroc']:.6f}, "
                f"AUPRC={metrics['auprc']:.6f}, "
                f"utility={metrics['normalized_utility']:.6f}"
            )
            summary_rows.append(
                {
                    "model": output_name,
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

    if (
        not args.name_suffix
        and {"xgb", "xgb_iculos"}.issubset(args.models)
    ):
        plot_importances(importances)
    else:
        print(
            "Skipped feature-importance plot: it requires both xgb and "
            "xgb_iculos with no name suffix."
        )
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(
        METRICS / f"baselines_summary{args.name_suffix}.csv",
        index=False,
    )
    print("Baselines summary:")
    print(summary.to_string(index=False))
    print(f"total_runtime_seconds={time.monotonic() - total_started:.3f}")


if __name__ == "__main__":
    main()
