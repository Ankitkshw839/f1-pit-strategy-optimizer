# 10. Strategy Optimizer Evaluation

- **Backtested Races Evaluated:** 4
- **Constraint Violations Across All Returned Strategies:** 0 (enforced by independent validator)
- **Mean Simulated Race Time Error vs Actual:** 716.62s

## Strategy Comparison Metrics

| season | circuit | driver | actual_strategy | recommended_strategy | sim_time_error_s | stop_count_match |
| --- | --- | --- | --- | --- | --- | --- |
| 2026 | Baku | ANT | 2-stop (M -> S -> S) @ L[30,36] | 1-stop (H -> M) @ L[29] | -282.70 | 0 |
| 2026 | Singapore | ANT | 2-stop (S -> M -> S) @ L[23,39] | 1-stop (H -> M) @ L[35] | -20.48 | 0 |
| 2026 | Austin | ANT | 1-stop (M -> H) @ L[24] | 1-stop (M -> H) @ L[26] | -62.73 | 1 |
| 2026 | Mexico City | ALB | 4-stop (S -> S -> M -> S -> S) @ L[18,41,44,45] | 2-stop (M -> M -> H) @ L[23,44] | -2500.57 | 0 |
