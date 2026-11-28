# 11. 2026 Qatar Grand Prix Pre-Race Strategy Report

- **Monte Carlo Simulations per Strategy:** 10,000 (with Common Random Numbers)
- **Estimated Lusail Net Pit Loss:** Green=26.99s | VSC=17.54s | SC=12.95s
- **Calibrated Lusail Safety Car Probability:** 80.5%

## A. Confirmed Information
- Event: 2026 Qatar Grand Prix, Lusail International Circuit, 57 laps (2026-11-29 16:00 UTC).
- Pirelli/FIA regulation: C1 Hard, C2 Medium, C3 Soft; mandatory 27 cumulative laps maximum per tyre set across all sessions.
- Mandatory minimum 2 pit stops and minimum 2 distinct dry compounds in dry conditions.
- Pit lane speed limit: 80 km/h.
- Ingested 2026 Qatar weekend sessions: ['FP1', 'FP2']. Pending/not yet completed: ['FP3', 'Qualifying', 'Race'].
- Observed FP2 evening conditions: track=27.0 degC, air=24.4 degC, humidity=76%.

## B. Model-Derived Estimates & C. Explicit Assumptions
- Forecast dry race (rain_prob=0.01) with track cooling 27.0 -> 24.5 degC.
- Pit-loss baseline from historical Lusail races: green=26.99s, VSC=17.54s, SC=12.95s.
- Individual physical tyre-set serial histories are represented across 3 explicit availability scenarios (A, B, C).

## D. Unknown Information & Limitations
- FP3 and Qualifying results/stints (scheduled later on 2026-11-28 UTC).
- Exact team-by-team new vs scrubbed tyre-set allocation remaining before race start.
- 2026-regulation Lusail specific race-stint thermal degradation (only 2026 FP1/FP2 and non-Lusail 2026 races observed so far).

## Driver Strategy Recommendations (Scenario B: Realistic Practice Mileage)

| driver | team | rel_pace_offset_s | recommended_strategy | pit_laps | compounds | stint_lengths | expected_time_min | adv_over_2nd_s | win_prob_pct | conservative_alt | aggressive_alt |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ANT | Mercedes | -1.200 | 2-stop (H -> H -> M) @ L[17,37] | [17, 37] | HARD -> HARD -> MEDIUM | [17, 20, 20] | 84.629 | 0.004 | 7.890 | 2-stop (H -> M -> H) @ L[19,39] | 2-stop (H -> H -> M) @ L[19,37] |
| RUS | Mercedes | -1.200 | 2-stop (H -> H -> M) @ L[17,37] | [17, 37] | HARD -> HARD -> MEDIUM | [17, 20, 20] | 84.629 | 0.004 | 7.890 | 2-stop (H -> M -> H) @ L[19,39] | 2-stop (H -> H -> M) @ L[19,37] |
| VER | Red Bull Racing | -1.153 | 2-stop (H -> H -> M) @ L[17,37] | [17, 37] | HARD -> HARD -> MEDIUM | [17, 20, 20] | 84.675 | 0.004 | 7.890 | 2-stop (H -> M -> H) @ L[17,37] | 2-stop (H -> H -> M) @ L[19,37] |
| NOR | McLaren | -1.082 | 2-stop (H -> M -> H) @ L[15,35] | [15, 35] | HARD -> MEDIUM -> HARD | [15, 20, 22] | 84.723 | 0.007 | 46.330 | 2-stop (H -> M -> H) @ L[17,37] | 2-stop (H -> H -> M) @ L[15,37] |
| LEC | Ferrari | -1.000 | 2-stop (H -> H -> M) @ L[17,37] | [17, 37] | HARD -> HARD -> MEDIUM | [17, 20, 20] | 84.824 | 0.004 | 7.890 | 2-stop (H -> M -> H) @ L[19,39] | 2-stop (H -> H -> M) @ L[19,37] |
| PIA | McLaren | -0.916 | 2-stop (H -> M -> H) @ L[13,33] | [13, 33] | HARD -> MEDIUM -> HARD | [13, 20, 24] | 84.893 | 0.022 | 16.470 | 2-stop (H -> H -> M) @ L[23,37] | 2-stop (H -> H -> M) @ L[15,37] |
| HAM | Ferrari | -0.900 | 2-stop (H -> H -> M) @ L[17,37] | [17, 37] | HARD -> HARD -> MEDIUM | [17, 20, 20] | 84.922 | 0.004 | 7.890 | 2-stop (H -> M -> H) @ L[19,39] | 2-stop (H -> H -> M) @ L[19,37] |
| HAD | Red Bull Racing | -0.817 | 2-stop (H -> H -> M) @ L[17,37] | [17, 37] | HARD -> HARD -> MEDIUM | [17, 20, 20] | 85.002 | 0.004 | 7.890 | 2-stop (H -> M -> H) @ L[19,39] | 2-stop (H -> H -> M) @ L[19,37] |
| LAW | Racing Bulls | -0.124 | 2-stop (H -> H -> M) @ L[17,37] | [17, 37] | HARD -> HARD -> MEDIUM | [17, 20, 20] | 85.679 | 0.004 | 7.890 | 2-stop (H -> H -> M) @ L[17,37] | 2-stop (H -> H -> M) @ L[19,37] |
| GAS | Alpine | -0.003 | 2-stop (H -> M -> H) @ L[19,39] | [19, 39] | HARD -> MEDIUM -> HARD | [19, 20, 18] | 85.714 | 0.008 | 77.610 | 2-stop (H -> H -> M) @ L[19,37] | 2-stop (H -> H -> M) @ L[19,37] |

## Tyre-Set Allocation Scenario Sensitivity (Unknown Set History Mitigation)

| driver | tyre_scenario | best_strategy | expected_time_min | p90_time_min | n_feasible |
| --- | --- | --- | --- | --- | --- |
| ANT | Scenario_A_Optimal_Preservation | 2-stop (M -> M -> H) @ L[17,35] | 84.548 | 85.704 | 14822 |
| ANT | Scenario_B_Realistic_Practice_Mileage | 2-stop (H -> H -> M) @ L[17,37] | 84.628 | 85.782 | 13680 |
| ANT | Scenario_C_Heavy_Used_Allocation | 2-stop (M -> H -> H) @ L[19,37] | 84.827 | 85.984 | 3558 |
| RUS | Scenario_A_Optimal_Preservation | 2-stop (M -> M -> H) @ L[17,35] | 84.548 | 85.704 | 14822 |
| RUS | Scenario_B_Realistic_Practice_Mileage | 2-stop (H -> H -> M) @ L[17,37] | 84.628 | 85.782 | 13680 |
| RUS | Scenario_C_Heavy_Used_Allocation | 2-stop (M -> H -> H) @ L[19,37] | 84.827 | 85.984 | 3558 |
| VER | Scenario_A_Optimal_Preservation | 2-stop (M -> M -> H) @ L[17,35] | 84.594 | 85.751 | 14822 |
| VER | Scenario_B_Realistic_Practice_Mileage | 2-stop (H -> H -> M) @ L[17,37] | 84.674 | 85.828 | 13680 |
| VER | Scenario_C_Heavy_Used_Allocation | 2-stop (M -> H -> H) @ L[19,37] | 84.873 | 86.031 | 3558 |

## Detailed Recommendation Example (ANT)

```
Recommended strategy for ANT (2026 Qatar Grand Prix): 2-stop (HARD -> HARD -> MEDIUM) pitting on lap(s) 17, 37.

Expected total race time: 84.63 minutes (5077.77s ± 55.53s).
Expected advantage over second-best strategy (2-stop (H -> H -> M) @ L[19,37]): 0.00 seconds.
Probability of outperforming second-best strategy: 7.9%.

Main reasons:
- Predicted tyre degradation across [17, 20, 20] stint laps under 27.0->24.5 degC track temperature.
- Estimated net pit-lane loss: 26.99s (green), 17.54s (VSC), 12.95s (SC).
- Tyre-set allocation and cumulative mileage constraints satisfied with assigned sets ['H1', 'H2', 'M2'].
- Calibrated Safety Car (80.5%) & VSC (25.0%) scenario weighting across 10,000 Monte Carlo races.

Conservative (min P90) alternative: 2-stop (H -> M -> H) @ L[19,39] (P90=85.78 min).
Aggressive (min P05) alternative: 2-stop (H -> H -> M) @ L[19,37] (P05=82.90 min).
```