#!/usr/bin/env bash
# Final runs, one job at a time (Mac/Linux version of run_final.ps1): everything in the
# final results and ablation tables. Transformer runs use the frozen config in
# configs/transformer.json. Skips any run whose B_test metrics already exist, so it can be
# stopped with Ctrl+C and restarted. Run from the repo root after the data steps in README.md.
set -u
PY="${PYTHON:-python}"
mkdir -p results/logs

run() {
    local name="$1"; shift
    if [ -f "results/metrics/${name}_B_test.json" ]; then
        echo "$name already done, skipping"
        return
    fi
    echo "$(date +%H:%M) starting $name"
    "$PY" -u -m "$@" > "results/logs/${name}.txt" 2>&1
    echo "$(date +%H:%M) finished $name (exit code $?)"
}

run logreg src.baselines.train_baselines --models logreg logreg_iculos xgb_iculos

for s in 42 43 44 45 46; do
    run "xgb_seed$s" src.baselines.train_baselines --models xgb --seed "$s" --name-suffix "_seed$s"
done
for s in 42 43 44 45 46; do
    run "transformer_seed$s" src.models.train_transformer --seed "$s" --model-name "transformer_seed$s"
done
for s in 42 43 44 45 46; do
    run "lstm_seed$s" src.baselines.train_lstm --seed "$s" --model-name "lstm_seed$s"
done
for s in 42 43 44; do
    run "transformer_L1_seed$s" src.models.train_transformer --seed "$s" --num-layers 1 --model-name "transformer_L1_seed$s"
    run "transformer_notime_seed$s" src.models.train_transformer --seed "$s" --no-time-embedding --model-name "transformer_notime_seed$s"
    run "transformer_grid_seed$s" src.models.train_transformer --seed "$s" --input grid --model-name "transformer_grid_seed$s"
done
echo "Final queue finished."
