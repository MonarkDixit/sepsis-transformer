#!/usr/bin/env bash
# One command to reproduce the reported results (Mac/Linux):
#   1. creates a virtual environment in .venv and installs requirements.txt
#   2. downloads the PhysioNet 2019 data (files already present are skipped)
#   3. builds the splits' processed files and checks them
#   4. runs every trained model in checkpoints/ on A_val, A_test and B_test, scores the
#      predictions and compares them with the reported tables (src/reproduce.py)
#
# Usage, from anywhere:   bash reproduce.sh              all 25 runs
#                         bash reproduce.sh --quick      seed 42 of each model (7 runs)
#                         bash reproduce.sh --device cpu
# Set PYTHON to choose the interpreter (Python 3.10 or newer), e.g. PYTHON=python3.10.
# Set SKIP_DOWNLOAD=1 if data/raw is already complete and there is no internet access.
set -euo pipefail
cd "$(dirname "$0")"

PYTHON="${PYTHON:-python3}"
step() { printf '\n==> %s\n' "$1"; }

"$PYTHON" -c 'import sys; sys.exit(sys.version_info < (3, 10))' \
    || { echo "Python 3.10 or newer is required (found: $("$PYTHON" --version 2>&1))."; exit 1; }

step "Setting up the environment in .venv"
[ -d .venv ] || "$PYTHON" -m venv .venv
VENV_PY=".venv/bin/python"
"$VENV_PY" -m pip install --quiet --upgrade pip
"$VENV_PY" -m pip install --quiet -r requirements.txt
if ! "$VENV_PY" -c "import xgboost" 2>/dev/null; then
    echo "XGBoost could not be loaded. On macOS install OpenMP first: brew install libomp"
    exit 1
fi

if [ "${SKIP_DOWNLOAD:-0}" != "1" ]; then
    step "Downloading the PhysioNet 2019 training data (about 20 minutes the first time)"
    "$VENV_PY" scripts/download_data.py --workers 32
fi

if [ ! -f data/processed/preprocess_stats.json ] || [ ! -f data/processed/triplets_B_test.parquet ]; then
    step "Preprocessing"
    "$VENV_PY" -m src.data.preprocess
fi
step "Checking the processed data"
"$VENV_PY" -m src.data.verify_preprocess

step "Reproducing the results from the trained checkpoints"
"$VENV_PY" -m src.reproduce "$@"
