# PROJECT_CONTEXT.md

Read this before doing anything in this repo. It is the single source of truth for decisions and shared interfaces.

## 1. Project

**Early Sepsis Prediction from ICU Time Series with a Transformer** (DATA/MSML 612, University of Maryland, Fall 2026).

Predict, at every ICU hour, whether a patient will meet Sepsis-3 onset within the next 6 hours, using only data available up to that hour. Compare a transformer adapted from STraTS against logistic regression, XGBoost and an LSTM. Test generalization on a second hospital system.

Deliverables: proposal (done), interim report (2026-10-30, done), presentation (2026-12-04, done), final report (due 2026-12-11).

## 2. Team and roles

| Member | Role | Branch | Machine |
|---|---|---|---|
| Monark Dixit | Data download, EDA, patient-level splits, preprocessing (grid and triplet formats), evaluator, logistic regression and XGBoost baselines and the ICULOS leak analysis, LSTM baseline, transformer tuning and all full GPU runs, final figures and tables, live demo | `main` | Windows 10 laptop with NVIDIA GPU |
| Keegan Sanctis | Transformer code (triplet dataset, model, training script, seed/tuning/ablation flags), grid-input ablation, analysis suite in `src/analysis/` (seed aggregation, bootstrap, lead time, time in record, threshold transfer, attention, running time); smoke tests on a subset | `keegan/*` branches, merged by pull request | Mac (CPU or Apple MPS only, no CUDA) |

Handoff for the transformer: Keegan develops and smoke-tests on a subset on his Mac, pushes to `keegan/transformer`, and Monark pulls the branch and runs full training on his GPU. Therefore the transformer code must pick its device automatically (CUDA, then MPS, then CPU) and must not hard-code any device or OS-specific path.

**Update 2026-10-30 (agreed by both):** Keegan writes all transformer model code and owns it. Monark does not write transformer code. Workflow for the interim report (due 2026-10-30 23:59):
1. Keegan pushes his code to branch `keegan/transformer` on GitHub and messages Monark.
2. Monark reviews the branch (interfaces in sections 6.5 and 6.6, decision 8, no leakage, runs from the repo root, device selection).
3. Monark pulls the branch and runs the full training on his GPU. He does not change Keegan's model code; any needed fix goes back to Keegan, or is agreed with him and recorded.
4. Whatever result that run produces goes into the interim report, labeled preliminary. In the report, the transformer design and code are credited to Keegan; Monark is credited only with running the training on his GPU.

Note: these roles differ from the proposal (proposal: Monark owned the transformer, Keegan owned data and baselines). Reason: schedule (Keegan unavailable on 2026-10-29) and hardware (only Monark has a CUDA GPU). Recorded in the interim report under "Challenges and changes".

## 3. Environment

- Everything runs locally; code editor: Cursor. No Colab.
- Monark: Windows 10, PowerShell, Python 3.10, NVIDIA GeForce RTX 4060 Laptop GPU (8 GB), driver 610.78, CUDA driver version 13.3 (supports PyTorch CUDA 12.x builds). Call `.venv\Scripts\python.exe` directly.
- Keegan: Mac, `.venv/bin/python`. No CUDA.
- Code must be cross-platform: use `pathlib` for paths, no hard-coded drive letters or slashes.
- Packages: pandas, numpy, scipy, scikit-learn (1.7.2), xgboost (3.2.0), matplotlib, pyarrow, torch. scikit-learn and XGBoost are pinned to the versions that saved the baseline checkpoints. Monark: torch 2.14.1+cu132 (CUDA 13.2 build, works with driver CUDA 13.3), installed from the PyTorch cu132 index; torchvision 0.29.2 came with it and is unused. Keegan: default torch build on Mac.
- `requirements.txt` lists top-level packages only. Do not use `pip freeze` for it (it adds Windows-only packages).
- Installed versions (Monark, 2026-10-29): pandas 2.3.3, numpy 2.2.6, scikit-learn 1.7.2, xgboost 3.2.0, matplotlib 3.10.9, pyarrow 25.0.1.
- `.gitignore` patterns for top-level folders are anchored with a leading slash (`/data/`, `/results/`). Reason: an unanchored `data/` also ignores `src/data/`, which silently dropped our data code from git.

## 4. Data

- Source: PhysioNet/Computing in Cardiology Challenge 2019, public training sets A and B, downloaded file by file from `https://physionet.org/files/challenge-2019/1.0.0/training/` by `scripts/download_data.py` into `data/raw/training_setA/` and `data/raw/training_setB/` (gitignored). The old archive.physionet.org zip links return 404; do not use them.
- Verified counts: 20,336 files in set A (p000001 onward), 20,000 in set B (p100001 onward).
- One `.psv` (pipe-separated) file per patient, one row per ICU hour. Row index = hour since ICU admission.
- 40 variables plus `SepsisLabel`: 8 vital signs, 26 lab values, 6 demographic/administrative fields (Age, Gender, Unit1, Unit2, HospAdmTime, ICULOS).
- `SepsisLabel` is already shifted by the challenge: it is 1 for hours from 6 hours before Sepsis-3 onset onward. Do not shift it again.
- Expected size: about 20,336 patients in set A and 20,000 in set B. About 7% of patients ever have a positive label.

## 5. Design decisions (with reasons)

1. **Patient-level splits.** Split by patient, never by row, so no patient's hours leak between splits.
2. **Hospital A:** 70% train / 15% validation / 15% test, stratified by whether the patient ever has `SepsisLabel = 1`, random seed 42. **Hospital B:** entire set is an external test set. Reason: matches the challenge's cross-site generalization question.
3. **No tuning on test data.** Hyperparameters, early stopping and decision thresholds use hospital A validation only. Hospital A test and hospital B are touched only for final evaluation.
4. **Normalization statistics** (mean and std per variable) are computed on hospital A train only and saved to `data/processed/preprocess_stats.json` (section 6.3), then applied to every split.
5. **Outlier clipping.** Each dynamic variable is clipped to its 0.1th and 99.9th percentile of observed values in hospital A train. Reason: data-driven, reproducible, no hand-made range table. Clip bounds are saved with the normalization stats.
6. **Causality.** A prediction for hour t may use only rows up to and including hour t. Forward fill only, never backward fill, never across patients.
7. **Decision threshold** for binary metrics and the utility score is chosen to maximize utility on hospital A validation, then fixed.
8. **Record-length leak (decided 2026-10-29, Option 1).** EDA showed the dataset construction leaks the label through record length: in hospital A, 34.9% of ever-septic patients have records longer than 60 hours versus 0.03% of never-septic patients (B: 33.5% vs 1.2%), and septic records end 8 to 9 hours after the first positive label. Any feature revealing position in the record (ICULOS, absolute hour, history length) lets a model predict sepsis from record length. Therefore:
   - `ICULOS` is excluded from model inputs. Absolute hour is never a feature.
   - Baselines use current-hour features only (no cumulative counts, no time-in-record).
   - The transformer sees a fixed 48-hour lookback window, (t-48, t], with observation times expressed relative to the current hour (values in [-47, 0]).
   - Baselines are also trained once WITH `ICULOS` (feature set `with_iculos`) only to measure how much the leak inflates scores. These runs are reported as a leak analysis, never as the main result.
   - Records are NOT truncated at 60 hours, because that would delete most positive hours of long-stay septic patients.
9. **Patients positive at hour 0** (203 in A, 223 in B) are kept, as in the Challenge. No early warning is possible for them; mention this in the report.
10. **EtCO2 dropped (decided 2026-10-29).** EtCO2 has zero observed values in hospital A (so no clip bounds, mean or std can be computed from A_train) but about 8% observed hours in hospital B. A model trained on A could never learn to use it, and at B test time it would only inject an untrained input. It is removed from all formats, leaving 33 dynamic variables. This is a cross-site difference worth reporting.
11. **Time axis.** `ICULOS` always increases by exactly 1 per row, with a constant per-patient offset (records may start a few hours after ICU admission). The row index `hour` is the prediction time.

## 6. Shared interfaces (do not change without updating this file)

### 6.1 Split file
`configs/splits.json` (committed to git so both machines use identical IDs): `{"A_train": [...], "A_val": [...], "A_test": [...], "B_test": [...]}`, each a sorted list of patient IDs (file stem, for example `p000001`). Sizes: 14,235 / 3,050 / 3,051 / 20,000. Septic: 8.80% / 8.79% / 8.82% / 5.71%. Built by `src/data/splits.py` (stratified by ever-septic, random_state=42).

### 6.2 Variable groups
- Dynamic (33): vitals HR, O2Sat, Temp, SBP, MAP, DBP, Resp; labs BaseExcess, HCO3, FiO2, pH, PaCO2, SaO2, AST, BUN, Alkalinephos, Calcium, Chloride, Creatinine, Bilirubin_direct, Glucose, Lactate, Magnesium, Phosphate, Potassium, Bilirubin_total, TroponinI, Hct, Hgb, PTT, WBC, Fibrinogen, Platelets.
- Static (5): Age, Gender, Unit1, Unit2, HospAdmTime.
- Excluded from inputs: ICULOS (leak, see decision 8), kept only in the grid for the `with_iculos` leak analysis. EtCO2 (never observed in hospital A, see decision 10), dropped entirely.
- `data/processed/variables.json` maps each dynamic variable to an integer index 0 to 32 (order above).

### 6.3 Preprocessing stats
`data/processed/preprocess_stats.json`: per dynamic variable, clip low/high (0.1th/99.9th percentile), then mean and std after clipping; per static continuous variable (Age, HospAdmTime), mean and std; ICULOS mean and std. All computed on A_train only.
- Dynamic variables: computed over all observed (non-NaN) A_train values.
- Age, HospAdmTime: one value per A_train patient (patient-weighted), so long stays do not count more.
- ICULOS: computed over all A_train patient-hours, matching how it is used (an hourly feature).
- Std uses the population definition (ddof=0), matching scikit-learn's StandardScaler.

### 6.4 Grid format (baselines)
`data/processed/grid_<split>.parquet`, one row per patient-hour, sorted by patient_id then hour. Columns:
- `patient_id`, `hour`, `y` (SepsisLabel)
- for each dynamic variable `<v>`: `<v>` = clipped, z-scored value, forward-filled within patient, NaN if never observed so far; `<v>_measured` = 1 if observed this hour else 0; `<v>_hours_since` = hours since last observation, capped at 24, and 24 if never observed.
- static: `Age`, `HospAdmTime` z-scored; `Gender`; `Unit1`, `Unit2` with NaN filled as 0 plus `Unit_missing` = 1 if both were NaN.
- `ICULOS` z-scored (leak analysis only; never used by the main models).

### 6.5 Triplet format (transformer)
- `data/processed/triplets_<split>.parquet`: one row per observed dynamic value, columns `patient_id`, `hour`, `var_idx` (0 to 32), `value` (clipped, z-scored). No ICULOS, no EtCO2, no static variables.
- `data/processed/static_<split>.parquet`: one row per patient: `patient_id`, `Age`, `Gender`, `Unit1`, `Unit2`, `Unit_missing`, `HospAdmTime` (same encoding as the grid).
- `data/processed/labels_<split>.parquet`: one row per patient-hour: `patient_id`, `hour`, `y`.
- The model builds the 48-hour window and relative times itself (decision 8).

### 6.6 Predictions file (every model must write this)
`results/predictions/<model>_<split>.csv` with columns `patient_id, hour, y_true, y_prob`. One row per patient-hour, every hour of every patient in that split.

### 6.7 Evaluator
`src/eval/evaluate.py` reads a predictions file and reports AUROC, AUPRC (primary), precision, recall, F1 at the fixed threshold, and normalized utility computed with `third_party/evaluate_sepsis_score.py`. Writes `results/metrics/<model>_<split>.json` and ROC and precision-recall plots.

### 6.8 Transformer (as built, owner: Keegan)
Files: `src/models/dataset.py` (triplet windows), `src/models/grid_dataset.py` (hourly-grid windows, for the ablation), `src/models/transformer.py` (model), `src/models/train_transformer.py` (training, checks, predictions). An independent PyTorch implementation of the STraTS design (Tipirneni and Reddy 2022); no STraTS code is copied, so nothing is in `third_party/strats/`. Every model is trained from scratch on A_train; there is no self-supervised pretraining.

**Sample.** One sample = (patient p, hour t), for every row of `labels_<split>.parquet`. Input = all triplets of p with `hour` in (t-48, t], the 512 most recent if more. Relative time = hour - t, in [-47, 0], divided by 48 before its embedding. Absolute hour is never an input. A window may be empty (for example hour 0 before any measurement); the model then uses a learned "empty window" vector, so the prediction comes from the static features and is always finite. Batches are grouped by window length and padded to a multiple of 64.

**Model** (87,905 parameters with the frozen config).
- Token = variable embedding (Embedding(33, d)) + CVE(value) + CVE(time), where CVE = Linear(1, 8) -> tanh -> Linear(8, d, bias=False).
- Encoder: nn.TransformerEncoder, 2 layers, d = 64, 4 heads, feed-forward 128, key padding mask.
- Fusion attention: score = Linear(2d, 1)(tanh(Linear(d, 2d)(h))), masked softmax, weighted sum.
- Static: Linear(6, 2d) -> tanh -> Linear(2d, d) -> tanh.
- Head: concat(pooled, static) -> Linear(2d, 1) logit.

**Training** (frozen config `configs/transformer.json`, chosen on A_val AUPRC; see `docs/final_report/tables/tuning.md`).
- Every epoch uses all A_train hours. BCEWithLogitsLoss with pos_weight = negatives / positives in the full A_train (about 45.1).
- AdamW, lr 2.5e-4, weight decay 0.05, cosine decay to 0 over 10 epochs, dropout 0.3, batch 256, gradient clipping at norm 1.0.
- Early stopping on A_val AUPRC with patience 3; the best checkpoint is kept. Seed from `--seed`. Device: cuda, then mps, then cpu. Cached CUDA memory is released between training and validation.
- Before writing predictions, a causality check perturbs every input outside each window (later hours, earlier hours, other patients) and requires the prediction to stay unchanged.

**Options.** `--input grid` (one token per hour of the grid, 99 features, for the ablation), `--num-layers`, `--no-time-embedding`, `--eval-splits A_val` (tuning runs), `--train-frac` and `--max-train-batches` (smoke tests), `--overfit-batches` (overfit check), and overrides for the tuning settings.

**Outputs.** `results/predictions/<name>_<split>.csv` for A_val, A_test and B_test, evaluated with `src.eval.evaluate` (A_val first); `results/metrics/<name>_history.json`, `_run.json` and `_summary.csv`; `results/figures/<name>_loss.png`; `checkpoints/<name>.pt`.

**Known limitation.** The number of observations in a window grows during the first 48 hours of a record, so the model can roughly tell "early in the record" from "later". It cannot tell 50 hours from 300, so the 60-hour leak is blocked, but this weaker timing signal remains (the baselines have the same property through the 24-hour cap on hours_since). `src/analysis/time_in_record.py` measures it.

### 6.9 LSTM baseline
`src/baselines/train_lstm.py`: 2-layer LSTM (hidden 64, dropout 0.2) over the grid rows of the last 48 hours, with the 105 grid features (all grid columns except `patient_id`, `hour`, `y`, `ICULOS`, so static features included). Same loss weighting, early stopping and causality check as the transformer. AdamW, lr 1e-3, weight decay 0.01; not tuned.

### 6.10 Run names
- Main comparison, seeds 42 to 46: `xgb_seed<N>`, `lstm_seed<N>`, `transformer_seed<N>`. Logistic regression is deterministic and runs once as `logreg`.
- Ablations, seeds 42 to 44: `transformer_L1_seed<N>` (1 layer), `transformer_notime_seed<N>` (no time embedding), `transformer_grid_seed<N>` (grid input).
- Leak analysis, one run each: `logreg_iculos`, `xgb_iculos`.
- Tuning, A_val only: `tune_cos`, `tune_drop`, `tune_wd`, `tune_lr`, `tune_both`.

### 6.11 Analyses and demo
- `src/analysis/` reads the prediction and metric files and never retrains: seed means and 95% CIs, patient-level bootstrap with paired differences, lead time and risk around onset, results by time in record, threshold transfer to hospital B, attention, running time. `python -m src.analysis.run_all` runs them all; tables go to `results/analysis/`, figures to `results/figures/analysis_*.png`.
- `src/demo/replay_patient.py` replays one hospital B patient hour by hour with `transformer_seed42` and checks that its predictions match the evaluated ones.
- `src/reproduce.py` reruns inference for all 25 final runs from `checkpoints/`, evaluates them and compares them with `docs/final_report/tables/` (including `per_run_metrics.csv`, the reported metrics of each run). `reproduce.sh` / `reproduce.ps1` wrap it with environment setup, download and preprocessing.

## 7. Repo layout

```
scripts/        download_data.py; run_tuning.ps1, run_final.ps1 (Windows) and run_final.sh (Mac/Linux) run queues
data/           raw/, processed/  (gitignored)
src/data/       loading, EDA, splits, preprocessing, preprocessing checks
src/eval/       evaluator, interim report figures (report_figures.py), final figures and tables (final_figures.py)
src/baselines/  logistic regression, XGBoost, LSTM
src/models/     transformer (triplet and grid inputs)
src/analysis/   analyses of the saved predictions
src/demo/       live demo
src/reproduce.py  inference from the committed checkpoints and comparison with the reported tables
reproduce.sh, reproduce.ps1  one command: environment, data, preprocessing, src/reproduce.py
third_party/    official scoring script, with source and license
configs/        splits.json, transformer.json (frozen config)
results/        figures, metrics, predictions, logs (gitignored)
checkpoints/    trained models; only the 25 final runs are committed (see .gitignore)
docs/           interim_report/, final_report/ (figures and tables for each report)
```

## 8. Credits

- PhysioNet 2019 Challenge data: Reyna et al., Crit Care Med 2020; Goldberger et al., Circulation 2000.
- Official scoring code: github.com/physionetchallenges/evaluation-2019
- STraTS: Tipirneni and Reddy, ACM TKDD 2022; github.com/sindhura97/STraTS