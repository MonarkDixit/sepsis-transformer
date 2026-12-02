# HANDOFF_FINAL.md: Monark, final results sprint (2026-12-01)

Hi Monark. This file covers everything we need for the final presentation (slides due Thu Dec 3, 23:59; presentation Fri Dec 4). Goal: all code and final runs done by **Thursday early afternoon**, so we can make slides Thursday afternoon. The final report (Dec 11) is out of scope for this file.

If you use Claude, paste this file plus `PROJECT_CONTEXT.md` into a new chat and start with the message in section 10. `PROJECT_CONTEXT.md` still wins on any shared interface or design decision.

---

## 1. Where we stand

- Nothing from the interim report's "Remaining work" table has been done yet. The latest results are the Oct 30 transformer run and the Oct 29 baselines.
- The A-site transformer gain (test AUPRC 0.096 vs 0.083 for XGBoost) is smaller than the epoch-to-epoch swing in validation AUPRC (0.074 to 0.087), so it is not a claim yet. The hospital B result (utility 0.212 vs 0.080) is our most interesting finding but is a single seed.
- So the priority is: make the comparisons hold up (seeds, confidence intervals, LSTM), then explain them (lead time, time in record, threshold transfer, ablations).

## 2. Split of work

**Keegan:** transformer code (`src/models/`) and CPU work.
- Slowdown fix, `--seed`, tuning and ablation flags in `train_transformer.py` (section 4).
- Analysis scripts in a **new folder `src/analysis/`**: lead time and risk curves around onset, results by time in record, threshold transfer and recalibration at B, seed aggregation with 95% CIs and patient-level bootstrap CIs, prediction time per patient-hour, attention interpretability.
- Triplet versus grid transformer ablation, if time allows.

**Monark:** GPU runs and baselines.
- Slowdown driver setting and verification (section 3).
- LSTM baseline (section 5).
- XGBoost seeds (section 6).
- Transformer tuning runs, then freeze the configuration (section 7).
- Final runs: transformer and LSTM seeds, ablations (section 8).
- Add the new models to `src/eval/report_figures.py`.

Rule from `PROJECT_CONTEXT.md` still applies: you do not edit `src/models/`; Keegan does not edit `src/data/`, `src/eval/`, `src/baselines/`. `src/analysis/` is new and Keegan's.

## 3. Training slowdown (do first)

Your `transformer_log.txt` shows a step change, not gradual throttling:

| | Seconds per 100 batches | Epoch train time |
|---|---|---|
| Epoch 1 | ~6.5 | 144 s |
| Epochs 2 to 5 | ~40 to 50, from the first batch of epoch 2 | 870 to 990 s |

The jump happens right after the first A_val prediction pass and never recovers. The likely cause is the Windows NVIDIA driver silently spilling GPU memory into much slower shared system memory once the 8 GB card is full (the validation pass leaves memory cached).

Fixes:
1. **You:** NVIDIA Control Panel → Manage 3D settings → **CUDA - Sysmem Fallback Policy → Prefer No Sysmem Fallback**. Set it globally or as a program setting for `.venv\Scripts\python.exe`. With this set, a real out-of-memory raises an error instead of silently slowing down; if that happens, tell Keegan.
2. **Keegan:** frees cached GPU memory after each validation pass (pushed tonight, section 4).

Verify with the 5% subset for 3 epochs once Keegan's change is on `main`:
```
.venv\Scripts\python.exe -m src.models.train_transformer --train-frac 0.05 --max-epochs 3 --eval-splits A_val --model-name speedcheck
```
Batch speed in epochs 2 and 3 should match epoch 1. Watch `nvidia-smi` during the run: "Dedicated GPU memory" should stay under 8 GB and "Shared GPU memory" in Task Manager should stay near 0. Expected full run after the fix: about 3 min per epoch, about 15 to 25 min per run including evaluation.

## 4. New transformer flags (Keegan, on `main` by Tuesday evening)

Done and tested; on `main` once Keegan's PR is merged. Each epoch line now also prints the learning rate and peak GPU memory for training and validation (`gpu_peak_mb train=... val=...`), and the same values go into `<model>_history.json`. With the defaults, the model is identical to the Oct 30 one, and old checkpoints still load.

| Flag | Default | Purpose |
|---|---|---|
| `--seed` | 42 | Seed for torch, numpy, random and epoch sampling |
| `--model-name` | `transformer` | Already exists. Names all output files |
| `--eval-splits` | `A_val A_test B_test` | Use `A_val` only for tuning runs, so the test sets are not touched |
| `--dropout` | 0.2 | |
| `--weight-decay` | 0.01 | |
| `--learning-rate` | 5e-4 | |
| `--lr-schedule` | `none` | `none` or `cosine`. Cosine decays the learning rate to 0 over `--max-epochs`, so use it with `--max-epochs 10` |
| `--max-epochs` | 30 | Already exists |
| `--device` | `auto` | `auto` picks cuda, then mps, then cpu |
| `--num-layers` | 2 | Ablation |
| `--no-time-embedding` | off | Ablation |
| `--negative-fraction` | 1.0 | Already exists |

## 5. LSTM baseline (new, `src/baselines/train_lstm.py`)

Proposal promised a two-layer LSTM on the hourly grid. It must follow decision 8 (record-length leak), or it will look better than it is:

- **Input:** for patient p at hour t, the grid rows of p for hours (t-48, t], same feature set as the main baselines (every grid column except `patient_id`, `hour`, `y`, `ICULOS`), NaN filled with 0 as for logistic regression. **No absolute hour, no ICULOS, no history beyond 48 hours.** Hours before the record starts are left-padded and masked (or use packed sequences).
- **Model:** 2-layer LSTM, hidden 64, dropout 0.2, plus the 6 static features concatenated at the output if not already in the grid row, linear head to 1 logit at hour t.
- **Training:** BCEWithLogitsLoss with pos_weight from full A_train (about 45), AdamW, lr 1e-3, batch 256, gradient clipping 1.0, early stopping on A_val AUPRC with patience 3, max 30 epochs. Device: cuda, then mps, then cpu.
- **CLI:** `--seed`, `--model-name` (default `lstm`), `--train-frac`, `--eval-splits`, same meaning as the transformer.
- **Outputs:** `results/predictions/<model-name>_<split>.csv` in the standard format (one row per row of `labels_<split>.parquet`), evaluated with `src.eval.evaluate` (A_val first), plus `<model-name>_history.json` and `<model-name>_run.json` like the transformer.
- **Checks before the full run:** windows match a direct filter on random samples, overfit 2 batches, and a causality check (changing rows after hour t does not change the prediction at t).

## 6. XGBoost seeds

`train_xgboost` uses `subsample=0.8` and `colsample_bytree=0.8`, so the seed matters. Add `--seed` (default 42, used as `random_state`) and a model-name suffix to `train_baselines.py`, and run seeds 42 to 46 for `xgb`. Logistic regression (lbfgs) is deterministic, so one run is enough; confirm by running two seeds and checking the predictions are identical. ICULOS variants stay at one seed (leak analysis only).

## 7. Tuning, then freeze (target: Wednesday 15:00)

All tuning uses **A_val only** (`--eval-splits A_val`). Choose by best A_val AUPRC; break near-ties (within 0.002) by A_val utility from `results/metrics/<name>_A_val.json`. Suggested configs, seed 42:

| Name | Dropout | Weight decay | Learning rate | Schedule |
|---|---|---|---|---|
| `tune_base` | 0.2 | 0.01 | 5e-4 | none |
| `tune_cos` | 0.2 | 0.01 | 5e-4 | cosine |
| `tune_lr` | 0.2 | 0.01 | 2.5e-4 | cosine |
| `tune_drop` | 0.3 | 0.01 | 5e-4 | cosine |
| `tune_wd` | 0.2 | 0.05 | 5e-4 | cosine |
| `tune_both` | 0.3 | 0.05 | 2.5e-4 | cosine |

Cosine runs use `--max-epochs 10`. Example:
```
.venv\Scripts\python.exe -m src.models.train_transformer --model-name tune_both --dropout 0.3 --weight-decay 0.05 --learning-rate 2.5e-4 --lr-schedule cosine --max-epochs 10 --eval-splits A_val
```

Then write the chosen values into `configs/transformer.json` (tell Keegan, since that file is his; he can commit it or approve your commit) and record the tuning table in `docs/final_report/`. **After the freeze, no more tuning**: every seed and ablation uses the frozen config.

## 8. Final runs (Wednesday afternoon into Thursday morning)

Naming convention: `<model>_seed<N>` for seeds 42 to 46. Each name gets its own threshold from its own A_val, as the evaluator already does.

| Runs | Names | Count |
|---|---|---|
| Transformer, frozen config | `transformer_seed42` … `transformer_seed46` | 5 |
| LSTM | `lstm_seed42` … `lstm_seed46` | 5 |
| XGBoost | `xgb_seed42` … `xgb_seed46` | 5 (CPU) |
| Ablation: 1 layer | `transformer_L1_seed42` … | 3 seeds if time, else 1 |
| Ablation: no time embedding | `transformer_notime_seed42` … | 3 seeds if time, else 1 |
| Ablation: grid input (if Keegan finishes it) | `transformer_grid_seed42` … | 3 seeds if time, else 1 |

Priority order if time runs short: transformer seeds, LSTM seeds, XGBoost seeds, then ablations. XGBoost runs on CPU, so it can run alongside GPU jobs.

When done, zip and send Keegan the whole `results/` folder plus the final transformer checkpoint. He runs the analyses Thursday morning.

## 9. Timeline

| When | Monark | Keegan |
|---|---|---|
| Tue evening | Driver setting; start the LSTM | Push slowdown fix and flags |
| Wed morning | Speed check, tuning runs, LSTM checks | Analysis scripts on the Oct predictions |
| **Wed 15:00** | **Freeze transformer config** | Attention analysis, grid ablation if time |
| Wed afternoon to night | Final runs (section 8), overnight if needed | |
| Thu morning | Send final `results/` | Run all analyses on final predictions, make figures |
| Thu afternoon | Slides (both) | Slides (both) |

Please send Keegan `checkpoints/transformer.pt` (the Oct 30 run) today, so he can build the attention analysis.

## 10. Suggested first message for your Claude chat

"I'm Monark. I've pasted HANDOFF_FINAL.md and PROJECT_CONTEXT.md for the final sprint of our sepsis prediction project. Please read both, summarize my tasks and the interfaces I must respect, then help me with section 3 (training slowdown) first, then the LSTM baseline in section 5."
