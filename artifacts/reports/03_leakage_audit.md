# 3. Leakage Audit Report

- **Overall Status:** `PASSED`
- **Audited Feature Count:** 34

## Check Results

| Check | Status |
|---|---|
| `feature_policy_compliance` | `PASS` |
| `zero_session_overlap_and_chronological_order` | `PASS` |
| `causal_perturbation_invariance` | `PASS` |
| `pipeline_unfitted_pre_split` | `PASS` |

## Violations

- None detected.

## Audited Feature Availability Registry

| Feature | Source | Availability | Description |
|---|---|---|---|
| `circuit_key_name` | OpenF1 sessions | `pre_race` | Circuit identifier |
| `is_2026_gen` | OpenF1 sessions | `pre_race` | 2026 technical regulation indicator |
| `driver_code_clean` | OpenF1 drivers | `pre_race` | Driver 3-letter code |
| `team_name_clean` | OpenF1 drivers | `pre_race` | Constructor name |
| `compound` | OpenF1 stints | `in_race_causal` | Current stint tyre compound |
| `compound_softness` | Derived from compound | `in_race_causal` | Ordinal softness index |
| `tyre_age_clean` | OpenF1 stints | `in_race_causal` | Cumulative laps on current tyre set |
| `tyre_age_sq` | Derived from tyre_age | `in_race_causal` | Quadratic tyre age term |
| `tyre_age_log1p` | Derived from tyre_age | `in_race_causal` | Log tyre age term |
| `lap_in_stint_clean` | OpenF1 stints | `in_race_causal` | Current stint lap counter |
| `stint_number_clean` | OpenF1 stints | `in_race_causal` | Current stint index |
| `is_used_tyre_at_stint_start` | OpenF1 stints | `in_race_causal` | Whether set had prior mileage |
| `lap_number` | OpenF1 laps | `in_race_causal` | Current lap number |
| `race_progress` | Derived from lap_number / scheduled_race_laps | `in_race_causal` | Fraction of race completed |
| `fuel_remaining_proxy` | Derived 1 - race_progress | `in_race_causal` | Remaining fuel load proxy |
| `track_temp_clean` | OpenF1 weather (backward asof) | `in_race_causal` | Track temperature at lap start |
| `air_temp_clean` | OpenF1 weather (backward asof) | `in_race_causal` | Air temperature at lap start |
| `humidity_clean` | OpenF1 weather (backward asof) | `in_race_causal` | Relative humidity at lap start |
| `track_air_temp_diff` | Derived weather | `in_race_causal` | Track minus air temperature |
| `grid_position_clean` | Jolpica results (grid) | `pre_race` | Starting grid position |
| `quali_position_clean` | Jolpica qualifying | `pre_race` | Qualifying rank |
| `laps_remaining` | Derived scheduled_race_laps - lap_number | `in_race_causal` | Laps remaining in race |
| `wind_speed_clean` | OpenF1 weather (backward asof) | `in_race_causal` | Wind speed at lap start |
| `rainfall_clean` | OpenF1 weather (backward asof) | `in_race_causal` | Rain flag at lap start |
| `track_status_clean` | OpenF1 race_control (backward asof) | `in_race_causal` | Track status at lap start |
| `position_at_lap_start_clean` | OpenF1 position (backward asof) | `in_race_causal` | Track position at lap start |
| `prev_lap_duration` | OpenF1 laps (shift 1) | `in_race_causal` | Previous lap duration |
| `prev2_lap_duration` | OpenF1 laps (shift 2) | `in_race_causal` | Lap t-2 duration |
| `prev3_lap_duration` | OpenF1 laps (shift 3) | `in_race_causal` | Lap t-3 duration |
| `rolling_3_lap_mean` | OpenF1 laps (causal rolling 3) | `in_race_causal` | Mean of previous 3 laps |
| `rolling_5_lap_median` | OpenF1 laps (causal rolling 5) | `in_race_causal` | Median of previous 5 laps |
| `recent_pace_trend` | OpenF1 laps (shift 1 - shift 3) | `in_race_causal` | Recent 2-lap pace delta |
| `causal_session_pace_ref` | OpenF1 laps (expanding < t) | `in_race_causal` | Expanding green-lap session median up to t-1 |
| `prev_lap_delta_to_session` | Derived causal | `in_race_causal` | Previous lap delta vs causal session ref |