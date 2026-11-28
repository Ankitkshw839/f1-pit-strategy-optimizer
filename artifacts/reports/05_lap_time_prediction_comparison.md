# 5. Lap-Time Prediction Model Comparison

## Single-Lap Held-Out Race Performance

| model | train_mae | val_mae | test_mae | test_rmse | test_r2 | test_medae | overfit_gap_mae | train_time_s | inference_ms_per_1k |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| catboost | 1.0379 | 1.2965 | 1.9991 | 4.0752 | 0.8999 | 0.8436 | 0.9612 | 2.0632 | 2.2429 |
| random_forest | 0.9043 | 1.4288 | 2.1260 | 4.5018 | 0.8778 | 0.6792 | 1.2217 | 16.6640 | 4.4521 |
| extra_trees | 0.9384 | 1.4187 | 2.1587 | 4.9672 | 0.8513 | 0.8053 | 1.2204 | 3.3356 | 4.5828 |
| xgboost | 0.7498 | 1.4062 | 2.5093 | 4.9627 | 0.8515 | 1.0636 | 1.7595 | 1.0087 | 2.3316 |
| lightgbm | 0.9835 | 1.4055 | 2.8725 | 10.9050 | 0.2831 | 0.9886 | 1.8890 | 0.7665 | 4.3299 |
| linear_regression | 3.4541 | 3.0839 | 4.0577 | 6.2200 | 0.7668 | 2.8350 | 0.6036 | 0.3632 | 1.8579 |
| ridge_regression | 3.4252 | 3.0827 | 4.0793 | 6.0962 | 0.7760 | 2.8568 | 0.6541 | 0.2435 | 1.6863 |
| rolling_median_baseline | 5.4030 | 3.1383 | 7.7191 | 52.7707 | -15.7868 | 0.5455 | 2.3161 | 0.0004 | 0.0304 |

## Recursive Multi-Horizon Rollout Error

| horizon | n_samples | mae_sec | medae_sec |
| --- | --- | --- | --- |
| 1_laps | 100 | 1.4110 | 1.1547 |
| 3_laps | 100 | 2.3223 | 2.2531 |
| 5_laps | 96 | 2.3064 | 1.8061 |
| 10_laps | 86 | 2.4406 | 1.9720 |
| full_remaining_stint_total | 100 | 48.2888 | 25.3841 |
