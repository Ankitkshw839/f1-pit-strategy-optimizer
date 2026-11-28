# 6. Pit-Stop Time-Loss Estimation Report

Separates stationary tyre-change duration, pit-lane transit time, and net race-time loss vs staying on track.

## Model Comparison

| model | mae | rmse | r2 | medae |
| --- | --- | --- | --- | --- |
| random_forest | 3.5140 | 5.3804 | 0.1127 | 2.3520 |
| gradient_boosting | 3.6755 | 5.3327 | 0.1284 | 2.7590 |
| ridge_regression | 3.9852 | 5.9740 | -0.0938 | 2.3814 |
| circuit_empirical_median | 4.1246 | 6.3447 | -0.2338 | 2.5188 |

## Lusail Circuit Empirical Pit-Loss Profile

```json
{
  "circuit": "Lusail",
  "stationary_stop_sec": 2.75,
  "pit_lane_transit_sec": 25.8215,
  "total_pit_lane_duration_sec": 28.5715,
  "green_net_pit_loss_sec": 26.98899999999999,
  "vsc_net_pit_loss_sec": 17.542849999999994,
  "sc_net_pit_loss_sec": 12.954719999999995,
  "net_loss_std_sec": 3.1696058192385177
}
```
