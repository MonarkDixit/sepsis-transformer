# PROJECT_CONTEXT.md

Read this before doing anything in this repo. It is the single source of truth for decisions and shared interfaces.

## 1. Project

**Early Sepsis Prediction from ICU Time Series with a Transformer** (DATA/MSML 612, University of Maryland, Fall 2026).

Predict, at every ICU hour, whether a patient will meet Sepsis-3 onset within the next 6 hours, using only data available up to that hour. Compare a transformer adapted from STraTS against logistic regression and XGBoost (LSTM later). Test generalization on a second hospital system.

Deliverables: proposal (done), interim report (due 2026-10-30), presentation and final report (dates TBD).

## 2. Team and roles

| Member | Role | Branch | Machine |
|---|---|---|---|
| Monark Dixit | Data download, EDA, patient-level splits, preprocessing (grid and triplet formats), evaluation harness, logistic regression and XGBoost baselines. Runs all full GPU training runs, including the transformer | `main` (setup and data work, 2026-10-29) | Windows 10 laptop with NVIDIA GPU |
| Keegan Sanctis | Writes the transformer code (STraTS adaptation, causal hourly prediction) and smoke-tests it on a small subset; drafts report text | `keegan/transformer` (from 2026-10-30) | Mac (CPU or Apple MPS only, no CUDA) |

Handoff for the transformer: Keegan develops and smoke-tests on a subset on his Mac, pushes to `keegan/transformer`, and Monark pulls the branch and runs full training on his GPU. Therefore the transformer code must pick its device automatically (CUDA, then MPS, then CPU) and must not hard-code any device or OS-specific path.

Note: these roles differ from the proposal (proposal: Monark owned the transformer, Keegan owned data and baselines). Reason: schedule (Keegan unavailable on 2026-10-29) and hardware (only Monark has a CUDA GPU). Record this in the interim report under "Challenges and changes".

## 3. Environment

- Everything runs locally in Cursor. No Colab.
- Monark: Windows 10, PowerShell, Python 3.10, NVIDIA GeForce RTX 4060 Laptop GPU (8 GB), driver 610.78, CUDA driver version 13.3 (supports PyTorch CUDA 12.x builds). Call `.venv\Scripts\python.exe` directly.
- Keegan: Mac, `.venv/bin/python`. No CUDA.
- Code must be cross-platform: use `pathlib` for paths, no hard-coded drive letters or slashes.
- Packages: pandas, numpy, scikit-learn, xgboost, matplotlib, pyarrow, jupyter. PyTorch to be added for the transformer (CUDA build on Monark's machine, default build on Keegan's Mac).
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
4. **Normalization statistics** (mean and std per variable) are computed on hospital A train only and saved to `data/processed/norm_stats.json`, then applied to every split.
5. **Physiologically implausible values** are clipped to agreed ranges. Ranges: TO BE FILLED in the preprocessing step.
6. **Causality.** A prediction for hour t may use only rows up to and including hour t.
7. **Decision threshold** for binary metrics and the utility score is chosen to maximize utility on hospital A validation, then fixed.

## 6. Shared interfaces (do not change without updating this file)

### 6.1 Split file
`data/processed/splits.json`: `{"A_train": [...], "A_val": [...], "A_test": [...], "B_test": [...]}`, each a list of patient IDs (file stem, for example `p000001`).

### 6.2 Grid format (baselines)
TO BE FILLED in the preprocessing step: file path, columns, forward-fill rule, missingness masks.

### 6.3 Triplet format (transformer)
TO BE FILLED in the preprocessing step: file path, fields (patient_id, time, variable index, normalized value), hourly labels, variable index mapping.

### 6.4 Predictions file (every model must write this)
`results/predictions/<model>_<split>.csv` with columns `patient_id, hour, y_true, y_prob`. One row per patient-hour, every hour of every patient in that split.

### 6.5 Evaluator
`src/eval/evaluate.py` reads a predictions file and reports AUROC, AUPRC (primary), precision, recall, F1 at the fixed threshold, and normalized utility computed with `third_party/evaluate_sepsis_score.py`. Writes `results/metrics/<model>_<split>.json` and ROC and precision-recall plots.

## 7. Repo layout

```
scripts/        download_data.py
data/           raw/, processed/  (gitignored)
src/data/       loading, splits, preprocessing
src/eval/       evaluator
src/baselines/  logistic regression, XGBoost, later LSTM
src/models/     transformer
third_party/    official scoring script, STraTS code (each with source and license)
configs/        model and training settings
notebooks/      exploration; scratch scripts as notebooks/_*.py (gitignored)
results/        figures, metrics, predictions (gitignored)
docs/           proposal/, interim_report/ (report figures go in interim_report/figures/), final_report/
```

## 8. Working rules for the AI assistant

- Do only what the current prompt asks. Do not create extra files or features.
- Never silently change versions, defaults, or design decisions. List every deviation explicitly.
- When unsure about a library's behavior, read its installed source code and quote the relevant lines with file paths instead of guessing.
- Do not install or change packages unless the prompt says so.
- Never commit. Never run `git add .`.
- If something fails, stop and report the full error. Do not try workarounds unless asked.
- At the end of every task, list every file created or modified.

## 9. Credits

- PhysioNet 2019 Challenge data: Reyna et al., Crit Care Med 2020; Goldberger et al., Circulation 2000.
- Official scoring code: github.com/physionetchallenges/evaluation-2019
- STraTS: Tipirneni and Reddy, ACM TKDD 2022; github.com/sindhura97/STraTS