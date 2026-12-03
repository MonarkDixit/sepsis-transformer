"""Which observations the transformer attends to (attention interpretability).

The transformer pools its encoded triplets with fusion attention: one weight
per observation in the 48-hour window, summing to 1. This script records those
pooling weights for held-out windows and summarizes them against an even split:

  lift = weight x number of observations in the window

so lift 1 means "an average share of attention", above 1 means the model
leans on that observation more than an even split would. Averages are taken
per variable and per hour before the prediction, separately for positive
hours (y = 1) and negative hours.

Caveat for the write-up: pooling weights show where the final summary draws
from, not a full causal explanation (the encoder layers mix information
between observations before pooling).

--min-hour 48 keeps only predictions at hour 48 or later, where every
window spans the full 48 hours, so the age profile of attention cannot be
picking up how far into the record the patient is. Outputs then get a
"_min48" suffix.

Outputs:
  results/analysis/attention_by_variable[_minN].csv
  results/analysis/attention_by_hour[_minN].csv
  results/figures/analysis_attention[_minN].png

Usage:
  python -m src.analysis.attention [--checkpoint checkpoints/transformer_seed42.pt]
      [--split A_test] [--negatives 10000]
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from src.analysis.common import FIGURES, ROOT, write_csv
from src.models.dataset import PROCESSED, TripletWindowDataset, collate_batch
from src.models.transformer import SepsisTransformer

BATCH_SIZE = 256
TOP_VARIABLES = 15


def load_model(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    config = checkpoint["config"]["model"]
    if config.get("input_mode", "triplet") != "triplet":
        raise ValueError("Attention analysis needs a triplet-input checkpoint.")
    model = SepsisTransformer.from_config(config)
    model.load_state_dict(checkpoint["state_dict"])
    return model.eval(), checkpoint


def variable_names():
    data = json.loads((PROCESSED / "variables.json").read_text(encoding="utf-8"))
    if isinstance(data, dict):
        names = sorted(data, key=data.get)
    else:
        names = list(data)
    return names


def pick_samples(dataset, negatives, seed, min_hour=0):
    """All positive hours plus a random sample of negative hours, non-empty windows."""
    nonempty = (dataset.window_lengths() > 0) & (dataset.sample_hour >= min_hour)
    positives = np.flatnonzero((dataset.sample_y == 1) & nonempty)
    candidates = np.flatnonzero((dataset.sample_y == 0) & nonempty)
    rng = np.random.default_rng(seed)
    chosen = rng.choice(candidates, size=min(negatives, len(candidates)), replace=False)
    picks = np.concatenate([positives, chosen])
    return picks[np.argsort(dataset.window_lengths()[picks], kind="stable")]


@torch.no_grad()
def collect(model, dataset, picks):
    captured = {}
    hook = model.pool.register_forward_hook(
        lambda module, inputs, output: captured.__setitem__("weights", output[1]))
    rows = []
    try:
        for start in range(0, len(picks), BATCH_SIZE):
            chunk = picks[start:start + BATCH_SIZE]
            batch = collate_batch([dataset[int(i)] for i in chunk])
            model(batch["var"], batch["val"], batch["time"], batch["mask"], batch["static"])
            weights = captured["weights"].numpy()
            mask = batch["mask"].numpy()
            counts = mask.sum(axis=1, keepdims=True)
            lift = weights * counts
            row_idx, col_idx = np.nonzero(mask)
            rows.append(pd.DataFrame({
                "sample": chunk[row_idx],
                "y": batch["y"].numpy()[row_idx].astype(int),
                "var_idx": batch["var"].numpy()[row_idx, col_idx],
                "hours_before": -batch["time"].numpy()[row_idx, col_idx].astype(int),
                "weight": weights[row_idx, col_idx],
                "lift": lift[row_idx, col_idx],
            }))
    finally:
        hook.remove()
    return pd.concat(rows, ignore_index=True)


def summarize(tokens, names):
    group = {0: "negative hours", 1: "positive hours"}
    tokens = tokens.assign(group=tokens["y"].map(group))
    samples = tokens.groupby("group")["sample"].nunique()

    by_variable = tokens.groupby(["group", "var_idx"]).agg(
        mean_lift=("lift", "mean"), observations=("lift", "size"),
        attention_total=("weight", "sum")).reset_index()
    by_variable["variable"] = [names[i] for i in by_variable["var_idx"]]
    by_variable["attention_share"] = by_variable["attention_total"] / \
        by_variable["group"].map(samples)
    by_variable["observation_share"] = by_variable["observations"] / \
        by_variable.groupby("group")["observations"].transform("sum")

    by_hour = tokens.groupby(["group", "hours_before"]).agg(
        mean_lift=("lift", "mean"), observations=("lift", "size"),
        attention_total=("weight", "sum")).reset_index()
    by_hour["attention_share"] = by_hour["attention_total"] / by_hour["group"].map(samples)
    return by_variable, by_hour, samples


def plot(by_variable, by_hour, samples, split, model_name, suffix=""):
    fig, (left, right) = plt.subplots(1, 2, figsize=(13, 5.2),
                                      gridspec_kw={"width_ratios": [1.1, 1]})
    positive = by_variable[by_variable["group"] == "positive hours"].set_index("variable")
    negative = by_variable[by_variable["group"] == "negative hours"].set_index("variable")
    top = positive[positive["observations"] >= 50].sort_values("mean_lift").tail(TOP_VARIABLES).index
    y = np.arange(len(top))
    left.barh(y + 0.2, positive.loc[top, "mean_lift"], 0.4, color="black",
              label=f"Positive hours (n={samples.get('positive hours', 0):,})")
    left.barh(y - 0.2, negative.reindex(top)["mean_lift"], 0.4, color="tab:gray",
              label=f"Negative hours (n={samples.get('negative hours', 0):,})")
    left.axvline(1, color="gray", linestyle=":", linewidth=1)
    left.set_yticks(y)
    left.set_yticklabels(top)
    left.set_xlabel("Attention per observation vs an even split (1 = even)")
    left.set_title(f"Most-attended variables (top {TOP_VARIABLES}, positive hours)")
    left.legend(fontsize=8, loc="lower right")

    for group, color in [("positive hours", "black"), ("negative hours", "tab:gray")]:
        part = by_hour[by_hour["group"] == group].sort_values("hours_before")
        right.plot(part["hours_before"], part["mean_lift"], color=color, label=group.capitalize())
    right.axhline(1, color="gray", linestyle=":", linewidth=1)
    right.set_xlabel("Hours before the prediction time")
    right.set_ylabel("Attention per observation vs an even split")
    right.set_title("Attention by observation age")
    right.set_xticks(range(0, 48, 6))
    right.legend(fontsize=8)
    subset = f", predictions at hour {suffix[4:]}+" if suffix else ""
    fig.suptitle(f"{model_name}, {split}{subset}: fusion-attention pooling weights", fontsize=10)
    fig.tight_layout()
    path = FIGURES / f"analysis_attention{suffix}.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"wrote {path.name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", type=Path,
                        default=ROOT / "checkpoints" / "transformer_seed42.pt")
    parser.add_argument("--split", default="A_test", choices=["A_val", "A_test", "B_test"])
    parser.add_argument("--negatives", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-hour", type=int, default=0,
                        help="Only predictions at this hour or later (48 = full windows only).")
    args = parser.parse_args()
    suffix = f"_min{args.min_hour}" if args.min_hour else ""

    torch.manual_seed(args.seed)
    model, checkpoint = load_model(args.checkpoint)
    names = variable_names()
    dataset = TripletWindowDataset(args.split)
    picks = pick_samples(dataset, args.negatives, args.seed, args.min_hour)
    print(f"checkpoint={args.checkpoint.name} (epoch {checkpoint.get('epoch')}), split={args.split}, "
          f"min_hour={args.min_hour}, "
          f"samples={len(picks)} (positive={int(dataset.sample_y[picks].sum())})")

    tokens = collect(model, dataset, picks)
    weight_sums = tokens.groupby("sample")["weight"].sum()
    assert np.allclose(weight_sums, 1.0, atol=1e-4), "pooling weights should sum to 1 per window"

    by_variable, by_hour, samples = summarize(tokens, names)
    write_csv(by_variable, f"attention_by_variable{suffix}.csv")
    write_csv(by_hour, f"attention_by_hour{suffix}.csv")
    plot(by_variable, by_hour, samples, args.split, args.checkpoint.stem, suffix)

    positive = by_variable[(by_variable["group"] == "positive hours") &
                           (by_variable["observations"] >= 50)]
    print("\nTop variables by attention lift (positive hours):")
    print(positive.sort_values("mean_lift", ascending=False)
          [["variable", "mean_lift", "observation_share", "attention_share"]]
          .head(TOP_VARIABLES).round(3).to_string(index=False))
    recent = by_hour[by_hour["hours_before"] <= 2].groupby("group")["attention_share"].sum()
    print("\nShare of pooled attention on the last 3 hours (0-2 h before):")
    print(recent.round(3).to_string())


if __name__ == "__main__":
    main()
