# 9. Monte Carlo Simulation Report

Evaluates variance reduction via Common Random Numbers (CRN) and convergence from 1,000 to 10,000 simulations.

| n_simulations | runtime_sec | best_strategy | mean_time_s | std_time_s | se_mean_s | p90_time_s |
| --- | --- | --- | --- | --- | --- | --- |
| 1000 | 1.4820 | 1-stop (M -> H) @ L[23] | 4985.7270 | 69.2420 | 2.1896 | 5081.4070 |
| 10000 | 8.1350 | 1-stop (H -> M) @ L[32] | 4985.1820 | 69.0100 | 0.6901 | 5080.8580 |
