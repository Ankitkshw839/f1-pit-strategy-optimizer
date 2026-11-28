# 2. Data-Quality Audit Report

## Summary Metrics

- **Raw downloaded lap records:** 106,980
- **Duplicate (session, driver, lap) records removed:** 0 (0.000%)
- **Invalid lap numbers (< 1) removed:** 0
- **Invalid/missing lap start timestamps:** 68
- **Processed lap records retained (all sessions):** 106,980
- **Clean green-flag dry race pace laps:** 84,076
- **Valid Race sessions:** 91

## Lap Condition Classification (Non-Destructive)

| Classification | Count | Share (%) |
|---|---|---|
| `clean_green_dry_pace` | 86,992 | 81.32% |
| `wet_or_rain_affected` | 4,586 | 4.29% |
| `pit_in_lap` | 3,586 | 3.35% |
| `pit_out_lap` | 2,911 | 2.72% |
| `yellow_flag` | 1,989 | 1.86% |
| `safety_car_or_vsc` | 1,910 | 1.79% |
| `standing_start_lap_1` | 1,692 | 1.58% |
| `extreme_slow_traffic_damage_or_error` | 1,488 | 1.39% |
| `slow_traffic_or_offtrack` | 1,212 | 1.13% |
| `missing_or_nonpositive_lap_time` | 589 | 0.55% |
| `red_flag` | 23 | 0.02% |
| `missing_compound` | 2 | 0.00% |

## Season Coverage (Race Sessions)

| Season | Race Sessions |
|---|---|
| 2023 | 22 |
| 2024 | 24 |
| 2025 | 24 |
| 2026 | 21 |

## Compound Coverage (All Processed Laps)

| Compound | Lap Count |
|---|---|
| `HARD` | 45,284 |
| `MEDIUM` | 35,679 |
| `SOFT` | 15,928 |
| `INTERMEDIATE` | 4,757 |
| `UNKNOWN` | 256 |
| `WET` | 84 |

## Missing Value Profile (Top 15 Columns)

| Column | Missing Count | Missing % |
|---|---|---|
| `stop_duration` | 105,517 | 98.63% |
| `pit_duration` | 103,169 | 96.44% |
| `lane_duration` | 103,169 | 96.44% |
| `i1_speed` | 15,679 | 14.66% |
| `st_speed` | 8,675 | 8.11% |
| `quali_position` | 6,159 | 5.76% |
| `circuit_id` | 5,932 | 5.54% |
| `round` | 5,932 | 5.54% |
| `grid_position` | 5,932 | 5.54% |
| `duration_sector_1` | 1,364 | 1.27% |
| `i2_speed` | 1,227 | 1.15% |
| `lap_duration` | 589 | 0.55% |
| `duration_sector_3` | 522 | 0.49% |
| `duration_sector_2` | 320 | 0.30% |
| `tyre_age_at_start` | 256 | 0.24% |