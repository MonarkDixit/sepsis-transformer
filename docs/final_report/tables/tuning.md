| run | description | best_epoch | epochs_run | A_val_AUPRC | A_val_utility |
| --- | --- | --- | --- | --- | --- |
| transformer | dropout 0.2, wd 0.01, lr 5e-4, no schedule | 2 | 5 | 0.087 | 0.387 |
| tune_cos | + cosine schedule | 2 | 5 | 0.088 | 0.401 |
| tune_drop | + cosine, dropout 0.3 | 2 | 5 | 0.088 | 0.388 |
| tune_wd | + cosine, weight decay 0.05 | 3 | 6 | 0.087 | 0.372 |
| tune_lr | + cosine, lr 2.5e-4 | 4 | 7 | 0.090 | 0.397 |
| tune_both | + cosine, dropout 0.3, weight decay 0.05, lr 2.5e-4 (chosen) | 5 | 8 | 0.097 | 0.394 |
