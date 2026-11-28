# 8. Historical Race Backtesting Report

Evaluates causal strategy recommendations (using only pre-lap-9 observations) on completely held-out races.

## Backtest Results

| season | circuit | driver | race_laps | actual_strategy | baseline_strategy | recommended_strategy | actual_race_time_s | sim_actual_time_s | sim_time_error_s | sim_baseline_time_s | opt_expected_time_s | stop_count_match |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2026 | Baku | ANT | 51 | 2-stop (M -> S -> S) @ L[30,36] | 1-stop (M -> H) @ L[25] | 1-stop (H -> M) @ L[29] | 5897.12 | 5614.41 | -282.70 | 5599.36 | 5755.78 | 0 |
| 2026 | Singapore | ANT | 62 | 2-stop (S -> M -> S) @ L[23,39] | 1-stop (M -> H) @ L[31] | 1-stop (H -> M) @ L[35] | 6145.74 | 6125.26 | -20.48 | 6105.60 | 6207.30 | 0 |
| 2026 | Austin | ANT | 56 | 1-stop (M -> H) @ L[24] | 1-stop (M -> H) @ L[28] | 1-stop (M -> H) @ L[26] | 5717.11 | 5654.38 | -62.73 | 5655.11 | 5762.53 | 1 |
| 2026 | Mexico City | ALB | 71 | 4-stop (S -> S -> M -> S -> S) @ L[18,41,44,45] | 1-stop (M -> H) @ L[35] | 2-stop (M -> M -> H) @ L[23,44] | 8456.69 | 5956.12 | -2500.57 | 5904.26 | 6012.38 | 0 |

## Unseen Lusail Circuit Holdout Degradation Evaluation

| model | train_rmse | val_rmse | test_mae | test_rmse | test_r2 | test_medae | overfit_gap_rmse | train_time_s | inference_ms_per_1k |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| compound_linear_baseline | 1.8667 | 1.9978 | 0.6587 | 1.0836 | -0.0793 | 0.4105 | -0.7831 | 0.0075 | 0.3525 |
| xgboost | 0.8523 | 2.0763 | 0.9011 | 1.2912 | -0.5323 | 0.6468 | 0.4388 | 0.7048 | 4.5742 |
| lightgbm | 0.9267 | 2.1099 | 0.9160 | 1.2955 | -0.5426 | 0.6705 | 0.3688 | 0.4678 | 6.9937 |
| catboost | 1.0550 | 2.1920 | 1.1630 | 1.6038 | -1.3642 | 0.8366 | 0.5488 | 1.7009 | 4.7414 |
| spline_gam_ridge | 1.6072 | 2.0968 | 1.3076 | 1.6409 | -1.4747 | 1.2045 | 0.0337 | 0.8238 | 10.8198 |
| ridge_regression | 1.6379 | 2.1003 | 1.2908 | 1.6413 | -1.4761 | 1.1266 | 0.0034 | 0.1332 | 3.4916 |
| linear_regression | 1.6379 | 2.1103 | 1.3154 | 1.6672 | -1.5548 | 1.1521 | 0.0293 | 0.2241 | 2.5821 |
| random_forest | 0.9293 | 2.2485 | 1.2534 | 1.8570 | -2.1697 | 0.8221 | 0.9277 | 4.5318 | 26.3834 |
| polynomial_ridge | 1.1909 | 2.4568 | 1.6521 | 2.1811 | -3.3725 | 1.3139 | 0.9901 | 4.8832 | 20.8438 |

_Note: Real teams react to live traffic, undercut threats, and private telemetry; lower simulated mean time does not imply real-world superiority over team pit walls._
