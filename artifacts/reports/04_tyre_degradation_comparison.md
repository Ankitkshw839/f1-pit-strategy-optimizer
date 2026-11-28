# 4. Tyre Degradation Model Comparison

Inferred fuel-adjusted lap-time degradation (seconds vs fresh early-stint baseline).

## Model Comparison (Chronological Race Holdout)

| model | train_rmse | val_rmse | test_mae | test_rmse | test_r2 | test_medae | overfit_gap_rmse | train_time_s | inference_ms_per_1k |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| lightgbm | 0.9306 | 1.6084 | 1.3331 | 2.2626 | 0.0822 | 0.7570 | 1.3320 | 0.4708 | 3.4160 |
| catboost | 1.0473 | 1.8436 | 1.3237 | 2.2634 | 0.0816 | 0.7410 | 1.2161 | 1.4482 | 1.6647 |
| xgboost | 0.8654 | 1.6175 | 1.3623 | 2.3019 | 0.0501 | 0.7614 | 1.4365 | 0.6672 | 2.0073 |
| ridge_regression | 1.6716 | 1.6254 | 1.4937 | 2.3712 | -0.0080 | 0.9168 | 0.6996 | 0.1362 | 1.4515 |
| linear_regression | 1.6717 | 1.6375 | 1.5112 | 2.3850 | -0.0198 | 0.9317 | 0.7133 | 0.2014 | 1.4648 |
| random_forest | 0.9126 | 1.8923 | 1.4081 | 2.3940 | -0.0275 | 0.7407 | 1.4815 | 4.1147 | 4.5362 |
| spline_gam_ridge | 1.6364 | 1.7182 | 1.5357 | 2.4462 | -0.0728 | 0.9253 | 0.8098 | 0.8823 | 9.7705 |
| compound_linear_baseline | 1.8986 | 1.5401 | 1.4581 | 2.4512 | -0.0772 | 0.7897 | 0.5526 | 0.0100 | 0.3467 |
| polynomial_ridge | 1.2317 | 1.8640 | 1.6500 | 2.5756 | -0.1893 | 1.0272 | 1.3438 | 5.0191 | 21.7207 |

## Season-Awareness & 2026 Regulation Transfer Experiment

| experiment | n_train_laps | n_test_2026_laps | xgb_test_mae | xgb_test_rmse | xgb_test_r2 |
| --- | --- | --- | --- | --- | --- |
| recent_2024_2025 | 40278 | 10117 | 1.7981 | 2.9042 | -0.4687 |
| all_2023_2025 | 59598 | 10117 | 1.8766 | 2.9066 | -0.4711 |
| recency_weighted_2023_2026_early | 68402 | 10117 | 1.9193 | 2.8926 | -0.4570 |
| current_gen_2026_early_only | 8804 | 10117 | 1.7633 | 2.6491 | -0.2220 |

## SHAP Feature Importance (Top Drivers of Predicted Degradation)

| feature | mean_abs_shap |
| --- | --- |
| num__humidity_clean | 0.5244 |
| num__track_air_temp_diff | 0.1775 |
| num__stint_number_clean | 0.1446 |
| num__lap_number | 0.1395 |
| num__compound_softness | 0.1169 |
| cat__driver_code_clean | 0.0967 |
| num__track_temp_clean | 0.0920 |
| cat__circuit_key_name | 0.0819 |
| num__tyre_age_clean | 0.0677 |
| num__fuel_remaining_proxy | 0.0652 |
| num__lap_in_stint_clean | 0.0562 |
| num__race_progress | 0.0411 |

_Note: Feature importance reflects predictive contribution in historical data, not direct causal proof of physical wear._
