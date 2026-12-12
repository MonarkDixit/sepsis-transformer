# Early Sepsis Prediction from ICU Time Series with a Transformer

Every hour a patient is in the ICU, predict whether they will meet Sepsis-3 onset within the
next 6 hours, using only data available up to that hour. A transformer adapted from STraTS reads
each measurement as a (time, variable, value) triplet from the last 48 hours, and is compared
with logistic regression, XGBoost and an LSTM. All models are trained on hospital A and tested
on hospital B, which no model sees during training.

**Course:** DATA/MSML 612, University of Maryland, Fall 2026 (Group 6)
**Code:** https://github.com/MonarkDixit/sepsis-transformer

Design decisions, data formats and run names are documented in `PROJECT_CONTEXT.md`. The
figures and tables of the interim and final reports are in `docs/`.

## Team and contributions

| Member | Contribution |
|---|---|
| Monark Dixit | Data download, EDA, patient-level splits, preprocessing (grid and triplet formats), evaluator with the official scorer, logistic regression and XGBoost baselines, ICULOS leak analysis, LSTM baseline, transformer tuning and all full GPU runs, final figures and tables, live demo |
| Keegan Sanctis | Transformer: triplet dataset, model, training script with causality check, seed, tuning and ablation options; grid-input ablation; analysis suite (`src/analysis/`: seed statistics, bootstrap, lead time, time in record, threshold transfer, attention, running time); smoke tests |

## Implementation tools

- Python 3.10, PyTorch (CUDA) for the transformer and the LSTM
- scikit-learn and XGBoost for the baselines
- pandas, NumPy, SciPy and Parquet (pyarrow) for the data pipeline and analyses
- Official PhysioNet 2019 scoring code for the utility metric, Matplotlib for figures
- Git and GitHub, with pull requests
- Hardware: all full runs on one laptop NVIDIA RTX 4060 GPU (Windows); smoke tests on a Mac (CPU)

## Model

The transformer is an independent PyTorch implementation of the STraTS design (Tipirneni and
Reddy 2022), adapted to hourly early warning. Each measurement in the last 48 hours becomes a
token: variable embedding + continuous value embedding + continuous time embedding (time
relative to the prediction hour). Two transformer encoder layers (d = 64, 4 heads) are pooled
by a learned attention, combined with an embedding of the 6 static features, and mapped to a
logit (87,905 parameters). During training, a causality check confirms that no prediction
changes when data outside its 48-hour window is changed.
Details: `PROJECT_CONTEXT.md`, section 6.8; code: `src/models/`.

## Results

Test sets, mean ± standard deviation over 5 seeds (logistic regression is deterministic: 1 run).
Utility is the official PhysioNet 2019 normalized utility; the alert threshold is chosen on
hospital A validation and then frozen.

| Model | A AUROC | A AUPRC | A utility | B AUROC | B AUPRC | B utility |
|---|---|---|---|---|---|---|
| Logistic regression | 0.758 | 0.069 | 0.307 | 0.685 | 0.038 | 0.114 |
| XGBoost | 0.795 ± 0.006 | 0.081 ± 0.003 | 0.356 ± 0.012 | 0.664 ± 0.034 | 0.032 ± 0.005 | 0.067 ± 0.028 |
| LSTM | 0.789 ± 0.009 | 0.091 ± 0.008 | 0.361 ± 0.014 | 0.740 ± 0.016 | 0.057 ± 0.007 | 0.186 ± 0.031 |
| Transformer | 0.810 ± 0.006 | 0.099 ± 0.008 | 0.417 ± 0.007 | 0.762 ± 0.020 | 0.053 ± 0.007 | 0.223 ± 0.020 |

Ablations (3 seeds each) are in `docs/final_report/tables/ablation.md`: grid input instead of
triplets lowers B utility from 0.21 to 0.16, removing the time embedding lowers it to 0.04, and
one encoder layer performs as well as two.

## Reproduce the reported results in one command

The trained models of every run in the results and ablation tables are in `checkpoints/`.
One script sets up the environment, downloads the data, preprocesses it, runs every model on
hospital A validation and test and hospital B, scores the predictions with the official
utility and compares every number with the reported tables:

    bash reproduce.sh          # Mac/Linux (needs Python 3.10+; on macOS also: brew install libomp)
    .\reproduce.ps1            # Windows PowerShell

It ends with `ALL RESULTS MATCH THE REPORT` (exit code 0) when every reproduced value is
within 0.001 of the reported one, and writes the comparison to
`results/reproduce/comparison.csv`. Add `--quick` to run only seed 42 of each model, and
`--device cpu` to force the CPU. A run on new hardware differs from the reported numbers only
by floating-point rounding. Training is not needed for this; retraining every model is
described below.

## Setup

Python 3.10. On a CUDA machine, install the CUDA build of PyTorch from pytorch.org first;
otherwise `pip` installs the CPU build.

    python -m venv .venv
    source .venv/bin/activate            # Windows: .venv\Scripts\Activate.ps1
    pip install -r requirements.txt

On macOS, XGBoost also needs OpenMP: `brew install libomp`.

Run everything from the repo root as modules (`python -m ...`).

## Retraining the models

This replaces the committed checkpoints. Training scripts write predictions to
`results/predictions/`, run the evaluator automatically (A_val first, which sets the alert
threshold) and save checkpoints to `checkpoints/`. Times are
for one NVIDIA RTX 4060 laptop GPU.

**1. Data** (about 20 minutes to download)

    python scripts/download_data.py --workers 32
    python -m src.data.splits              # reproduces configs/splits.json exactly
    python -m src.data.preprocess
    python -m src.data.verify_preprocess   # all checks must pass
    python -m src.data.eda                 # optional: summary statistics and EDA figures

**2. Logistic regression, and the ICULOS leak analysis** (CPU)

    python -m src.baselines.train_baselines --models logreg logreg_iculos xgb_iculos

**2 to 4 in one command.** After the data steps, `bash scripts/run_final.sh` (Mac/Linux) or
`scripts\run_final.ps1` (Windows) runs every model in the results and ablation tables, one
after the other (about 6 hours on one laptop GPU), and skips runs that are already done. The
individual commands follow.

**3. Seeded runs** for seeds 42 to 46. Transformer runs use the frozen config in
`configs/transformer.json`.

    for s in 42 43 44 45 46; do
      python -m src.baselines.train_baselines --models xgb --seed $s --name-suffix _seed$s
      python -m src.baselines.train_lstm --seed $s --model-name lstm_seed$s           # ~10 min
      python -m src.models.train_transformer --seed $s --model-name transformer_seed$s  # ~24 min
    done

**4. Ablations** for seeds 42 to 44

    for s in 42 43 44; do
      python -m src.models.train_transformer --seed $s --num-layers 1 --model-name transformer_L1_seed$s
      python -m src.models.train_transformer --seed $s --no-time-embedding --model-name transformer_notime_seed$s
      python -m src.models.train_transformer --seed $s --input grid --model-name transformer_grid_seed$s
    done

The tuning runs that chose the frozen config (validation only) are in `scripts/run_tuning.ps1`.

**5. Figures, tables and analyses**

    python -m src.eval.final_figures       # docs/final_report/figures and tables
    python -m src.analysis.run_all --models logreg xgb_seed42 lstm_seed42 transformer_seed42 \
        transformer_grid_seed42 --reference xgb_seed42

`run_all` writes tables to `results/analysis/` and figures to `results/figures/analysis_*.png`:
seed means and confidence intervals, a patient-level bootstrap, lead time, results by time in
record, threshold transfer, attention and running time.

**6. Live demo**: replays a hospital B patient hour by hour with `transformer_seed42`

    python -m src.demo.replay_patient --case caught    # also: --case quiet, --case missed, --summary

For a quick end-to-end check on a laptop, the transformer and LSTM scripts accept
`--train-frac 0.05 --max-epochs 1` (and `--device cpu` for the transformer), and the baseline
script accepts `--train-frac 0.05`.

**Reproducibility.** Splits are fixed in `configs/splits.json`, all normalization statistics
come from hospital A train only, every run is seeded, and the alert threshold is chosen on
hospital A validation before any test set is scored. Logistic regression and XGBoost retrain to the
same numbers; GPU training of the neural models is not bit-for-bit deterministic, so
retrained neural models can differ slightly from the tables, within the seed-to-seed
spread. The committed checkpoints reproduce the tables exactly (see the one-command section
above). scikit-learn and XGBoost are pinned to the versions that saved the baseline models.

## Data

PhysioNet/Computing in Cardiology Challenge 2019, training sets A and B: 40,336 ICU patients,
1,552,210 patient-hours, 40 variables per hour (vital signs, lab values, demographics)
(https://physionet.org/content/challenge-2019/1.0.0/, open access). The data is downloaded by
`scripts/download_data.py` and is not stored in this repo; all processed files are rebuilt
from it by `src/data/preprocess.py`.

## Credits

- Data: Reyna et al., Critical Care Medicine 2020; Goldberger et al., Circulation 2000.
- Official scoring code: github.com/physionetchallenges/evaluation-2019 (in `third_party/`, BSD 2-Clause).
- Transformer design adapted from STraTS (Tipirneni and Reddy, ACM TKDD 2022):
  github.com/sindhura97/STraTS. Independent implementation; no code copied.
