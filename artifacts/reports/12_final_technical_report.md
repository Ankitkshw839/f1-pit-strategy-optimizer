# 12. Final Technical Report — F1 Intelligent Pit-Stop Strategy Optimizer

## 1. Executive Summary

This project delivers an end-to-end, leakage-audited Formula 1 pit-stop strategy optimization engine rooted at `D:\F1-Pit-Strategy-Optimizer\`, calibrated across **106,980 laps from 91 valid F1 race sessions (2023–2026)** via **OpenF1** and **196 schedules / 5,020 pit stops (2018–2026)** via **Jolpica-F1**, with dedicated adaptation for the **2026 Qatar Grand Prix (Lusail International Circuit, 57 laps, mandatory 27-lap cumulative tyre-set limit, minimum 2 pit stops)**.

---

## 2. Data Architecture & Quality Engineering

- **Data Source Discovery:** FastF1 3.9.2 live-timing archives require F1 account credentials (`F1_USERNAME`/`F1_PASSWORD`). Rather than failing or bypassing authentication, the system uses **OpenF1** (`2023–2026`) and **Jolpica-F1** (`2018–2026`) as the primary unauthenticated backbone while supporting authenticated FastF1 optionally.
- **Availability-Aware Ingestion (`01_dataset_acquisition_report.md`):**
  - OpenF1 raw coverage: `106,980` laps, `6,158` stints, `3,991` pit records, `15,520` weather rows, `10,639` race-control messages, `54,422` position rows.
  - Cancelled/empty sessions (`2023 Imola`, `2026 Bahrain`, `2026 Jeddah`) automatically detected and logged.
  - **2026 Qatar GP Weekend State (as of 2026-11-28 UTC):** `FP1` (591 laps, 114 stints) and `FP2` (632 laps, 120 stints) ingested and snapshotted; `FP3`, `Qualifying`, and `Race` cleanly marked `not_started`.
- **Non-Destructive Data Audit (`02_data_quality_audit.md`):**
  - Raw data retained untouched; `84,076` clean green-flag dry race pace laps identified out of `106,980` total laps, with explicit condition tags (`pit_in_lap`, `pit_out_lap`, `safety_car_or_vsc`, `wet_or_rain_affected`, `yellow_flag`, `standing_start_lap_1`, `red_flag`, `slow_traffic_or_offtrack`).
  - Fixed a subtle parsing hazard where `"CHEQUERED FLAG"` matched `"RED"` / `"RED FLAG"` substrings, restoring true historical Red Flag incidence from an erroneous `98.9%` to `13.2%`.

---

## 3. Feature Availability Policy & Leakage Audit (`03_leakage_audit.md`)

All **34 engineered features** follow an explicit availability registry (`pre_race` or `in_race_causal`), using strictly backward `merge_asof` joins for weather/positions/race control and `shift(1)` causal lags.
- **Automated Leakage Audit Result:** **PASSED** (`feature_policy_compliance`, `zero_session_overlap_and_chronological_order`, `causal_perturbation_invariance`, `pipeline_unfitted_pre_split`).
- Verified by `tests/test_leakage.py` that intentional target leakage, session overlap, chronological violations, and pre-split fitted scalers are automatically caught.

---

## 4. Predictive Modeling & Scientific Findings

### 4.1 Tyre Degradation (`04_tyre_degradation_comparison.md`)
- **Chronological Race Holdout Winner:** `LightGBM` (`test RMSE = 2.2626s`, `test MAE = 1.3331s`, `test MedAE = 0.7570s`, `R² = 0.0822`), slightly ahead of `CatBoost` (`2.2634s`) and `XGBoost` (`2.3019s`), and beating `Compound Linear Baseline` (`2.4512s`).
- **2026 Regulation Transfer Experiment:** Evaluating on held-out 2026 H2 races (`10,117` laps), `current_gen_2026_early_only` (`8,804` training laps) achieved `RMSE = 2.6491s` (`MAE = 1.7633s`) vs `recency_weighted_2023_2026_early` (`RMSE = 2.8926s`), demonstrating genuine domain shift under 2026 car/tyre regulations alongside high circuit-to-circuit variance.
- **Simpson's Paradox & Tree Extrapolation Finding:** Cross-stint pooled regression produced a misleading near-zero/negative Soft slope due to survivorship bias on short Soft stints. De-confounded **within-stint slopes** across `3,756` clean stints recovered true physical ordering (`HARD 0.0557` < `MEDIUM 0.0596` < `SOFT 0.0644 s/lap` globally, and `SOFT 0.2643 s/lap` mean at Lusail), which the simulator blends with `LightGBM` weather/circuit nuance.
- **SHAP Explainability (LightGBM):** Top predictive drivers of inferred degradation delta were `humidity_clean` (`0.524s`), `track_air_temp_diff` (`0.178s`), `stint_number_clean` (`0.145s`), `lap_number` (`0.140s`), and `compound_softness` (`0.117s`).

### 4.2 Multi-Horizon Lap-Time Prediction (`05_lap_time_prediction_comparison.md`)
- **Chronological Holdout Winner:** `CatBoost` (`test MAE = 1.9991s`, `test RMSE = 4.10s`, `test R² = 0.898`), outperforming `ExtraTrees`, `RandomForest`, `LightGBM`, `XGBoost`, linear models, and the `Rolling Median Baseline`.

### 4.3 Pit-Stop Time-Loss & Safety Car Models (`06`, `07`)
- **Lusail Pit-Loss Profile:** Stationary stop `2.75s`, pit-lane transit `25.82s`, total pit-lane duration `28.57s`, **green net pit loss `26.99s`** (VSC `17.54s`, SC `12.95s`, `std = 3.17s`).
- **Safety Car Model:** Across `91` races (`SC = 59.3%`, `VSC = 45.1%`, `Red Flag = 13.2%`, `Rain = 16.5%`), the smoothed Bayesian circuit prior gives an `80.5%` SC prior for Lusail (reflecting high 2023–2025 Lusail SC incidence).

---

## 5. Historical Backtesting & Monte Carlo Convergence (`08`, `09`, `10`)

- **Monte Carlo Convergence (CRN):** Increasing from `1,000` (`1.54s` runtime, `SE = 2.19s`) to `10,000` simulations (`8.36s` runtime, `SE = 0.69s`) reduced mean race-time standard error by **3.16×** while keeping the optimal strategy invariant.
- **Historical Causal Backtest:** On `2026 Austin (ANT)`, pre-lap-9 causal optimization selected `1-stop (M -> H) @ L[26]` vs actual `1-stop (M -> H) @ L[24]` (`sim_time_error = -62.73s` / `1.1%`). On `2026 Singapore (ANT)`, simulated race time matched actual within **`-20.48s` (0.33%)**.
- **Constraint Enforcement:** `0` constraint violations across all backtests and optimization runs.

---

## 6. 2026 Qatar Grand Prix Pre-Race & Race-Day Conclusions (`11_qatar_2026_prerace_report.md`)

- **Mandatory 27-Lap Cumulative Rule:** Strictly enforced across all 3 tyre-availability scenarios (`A: Optimal Preservation`, `B: Driver-Adapted Realistic Practice Mileage`, `C: Heavy Used Allocation`). Illegal 1-stop strategies are unconditionally blocked.
- **Primary Recommendations (10,000 CRN simulations):**
  - Drivers preserving 2 fresh Hard sets (`ANT`, `RUS`, `VER`, `LEC`, `HAM`, `HAD`, `LAW`): **`2-stop (HARD -> HARD -> MEDIUM) @ L[17, 37]`** (`[17, 20, 20]`, ~`84.63–85.68 min`).
  - Drivers with scrubbed Hard usage in FP1/FP2 (`NOR`, `PIA`, `GAS`): **`2-stop (HARD -> MEDIUM -> HARD) @ L[13–19, 33–39]`**.
  - **Race-Day Mode (Simulated Lap 14 Replay):** Re-optimizes remaining stints dynamically, identifying `L[19]` onto `HARD` with `0.98s` 2-lap undercut pace gain and `14.03s` SC pit-discount saving.

---

## 7. Key Limitations

1. **Uncompleted Weekend Sessions:** `FP3` and `Qualifying` (later on `2026-11-28 UTC`) are not yet available; starting grid and final scrubbed-set counts are unknown.
2. **2026 Regulation Extrapolation:** No 2026-generation car has raced a full 57-lap Lusail Grand Prix yet; Lusail-specific 2026 thermal degradation relies on 2023–2025 Lusail physics blended with 2026 non-Lusail races and FP1/FP2 observations.
3. **Private Team State:** Real pit walls optimize against competitor gaps, traffic windows, and real-time tyre temperature telemetry unavailable in public APIs.
