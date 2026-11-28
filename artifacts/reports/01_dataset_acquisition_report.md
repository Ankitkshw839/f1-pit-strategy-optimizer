# 1. Dataset Acquisition Report

- **Timestamp (UTC):** 2026-11-28T09:17:02.607241+00:00
- **FastF1 Authenticated:** `False` (2026 schedule verified: 23 events). Note: FastF1 3.9+ live-timing archives require F1 account credentials (`F1_USERNAME`/`F1_PASSWORD`), so OpenF1 API + Jolpica-F1 serve as the primary unauthenticated data backbone.
- **OpenF1 Requests:** 0 downloaded, 810 served from cache, 4 future sessions skipped.

## OpenF1 Raw Table Counts (2023–2026)

| Table | Row Count |
|---|---|
| `openf1_sessions` | 495 |
| `openf1_laps` | 106,980 |
| `openf1_stints` | 6,158 |
| `openf1_pit` | 3,991 |
| `openf1_weather` | 15,520 |
| `openf1_race_control` | 10,639 |
| `openf1_drivers` | 2,083 |
| `openf1_results` | 2,083 |
| `openf1_positions` | 54,422 |

## Jolpica-F1 Historical Table Counts (2018–2026)

| Table | Row Count |
|---|---|
| `jolpica_schedules` | 196 |
| `jolpica_results` | 3,920 |
| `jolpica_qualifying` | 3,912 |
| `jolpica_pitstops` | 5,020 |

## Empty / Anomalous OpenF1 Sessions Detected

- Season 2023 | sk=9086 | Italy (Imola) | Race
- Season 2026 | sk=11261 | Bahrain (Sakhir) | Race
- Season 2026 | sk=11269 | Saudi Arabia (Jeddah) | Race

## 2026 Qatar GP Weekend Availability

| Session | Session Key | Status | Drivers | Laps | Stints | Weather | Race Control |
|---|---|---|---|---|---|---|---|
| FP1 | 11421 | `available` | 22 | 591 | 114 | 82 | 49 |
| FP2 | 11422 | `available` | 22 | 632 | 120 | 97 | 89 |
| FP3 | 11423 | `not_started` | 0 | 0 | 0 | 0 | 0 |
| Qualifying | 11424 | `not_started` | 0 | 0 | 0 | 0 | 0 |
| Race | 11428 | `not_started` | 0 | 0 | 0 | 0 | 0 |