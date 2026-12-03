"""Run every analysis in order, for the final results.

  1. common            fast utility checked against the official code
  2. seeds             mean and 95% CI over seed runs
  3. bootstrap         patient-level CIs and paired differences vs XGBoost
  4. lead_time         lead time, detection and risk around onset
  5. time_in_record    AUROC and AUPRC by record-hour band
  6. threshold_transfer  A threshold vs rate-matched vs B oracle at hospital B
  7. attention         pooling-attention summary (needs checkpoints/transformer_seed42.pt)
  8. running_time      training time from the logs, prediction time on this CPU

--models lists the single runs used by steps 3 to 6 (one run per model, for
example transformer_seed42). Seed aggregation (step 2) always reads all seeds.

Usage:
  python -m src.analysis.run_all
  python -m src.analysis.run_all --models logreg xgb_seed42 lstm_seed42 transformer_seed42 \
      --reference xgb_seed42
"""
import argparse
import sys
import time

from src.analysis import (
    attention, bootstrap, common, lead_time, running_time, seeds, threshold_transfer,
    time_in_record,
)
from src.analysis.common import MAIN_MODELS, ROOT


def run(name, module, argv):
    started = time.monotonic()
    print(f"\n===== {name} =====", flush=True)
    sys.argv = [name, *argv]
    module.main()
    print(f"===== {name}: {time.monotonic() - started:.0f}s =====", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--models", nargs="+", default=MAIN_MODELS)
    parser.add_argument("--reference", default="xgb")
    parser.add_argument("--reps", type=int, default=1000)
    args = parser.parse_args()
    models = ["--models", *args.models]

    run("common", common, [])
    run("seeds", seeds, [])
    run("bootstrap", bootstrap, [*models, "--reference", args.reference,
                                 "--reps", str(args.reps)])
    run("lead_time", lead_time, models)
    run("time_in_record", time_in_record, models)
    run("threshold_transfer", threshold_transfer, models)
    if (ROOT / "checkpoints" / "transformer_seed42.pt").exists():
        run("attention", attention, [])
        run("attention (full windows)", attention, ["--min-hour", "48"])
    else:
        print("\nskipping attention: checkpoints/transformer_seed42.pt not found")
    run("running_time", running_time, [])
    print("\nAll analyses finished. Tables: results/analysis/, figures: results/figures/analysis_*.png")


if __name__ == "__main__":
    main()
