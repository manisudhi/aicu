# AICUXORA (PS-03) — Final Evaluation Report

## 1. Evaluation Protocol & Modeling Assumptions
- **Demand split**: Unseen test demand (`split="test"`), scenarios `['cars_light', 'mixed', 'rush_asymmetric', 'spillback_stress', 'ambulance_frequent']`, seeds `[100, 101, 102, 103, 104]`, horizon `1800 s`.
- **Total evaluated runs**: `175` (`7` controllers × `5` scenarios × `5` seeds). **Zero seeds were dropped**, and deadlocked runs (`backlog > 50`, `teleports > 0`, or zero throughput with queued vehicles) are flagged directly (`deadlocked_runs = 0`).
- **Physics & constraints**: `--time-to-teleport -1` (no teleporting), `--lateral-resolution 0.8` (`SL2015` sublane physics), `bluelight` device **OFF** everywhere (`has.bluelight.device=false`), identical `.rou.xml` demand verified by SHA-256 across all controllers, and no retraining or tuning on test demand.
- **Unfinished & uninserted accounting**: Per `env/metrics.py`, `avg_passenger_wait`, `ambulance_delay`, and `corridor_time` include finished, active (unfinished), and pending uninserted (`backlog`) vehicles so gridlock cannot artificially improve delay.
- **Modeling assumptions (`env/config.py`)**: PCU values `{'two_wheeler': 0.5, 'auto_rickshaw': 1.2, 'car': 1.0, 'bus': 3.0, 'ambulance': 1.0}` and passenger weights `{'two_wheeler': 1.2, 'auto_rickshaw': 2.5, 'car': 2.0, 'bus': 40.0, 'ambulance': 1.0}` are modeling assumptions, not empirical field measurements.

## 2. Overall Test Results (All Scenarios & Seeds Combined, Mean ± Std)

| Controller | PaxWait (s/pax) | AmbDelay (s/amb) | CorridorTime (s) | AvgQueue (veh) | MaxQueue (veh) | Throughput (veh) | Backlog (veh) | Teleports |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Fixed-Time** | 93.44 ± 8.92 | 75.91 ± 12.43 | 152.86 ± 14.43 | 34.39 ± 13.73 | 65.4 ± 21.7 | 908.4 ± 306.9 | 0.04 ± 0.20 | 0.00 ± 0.00 |
| **Actuated** | 77.09 ± 4.31 | 65.50 ± 6.25 | 142.92 ± 8.74 | 25.55 ± 8.98 | 54.8 ± 15.2 | 918.5 ± 315.1 | 0.04 ± 0.20 | 0.00 ± 0.00 |
| **Max-Pressure** | 93.77 ± 61.58 | 63.75 ± 50.40 | 140.31 ± 48.34 | 48.12 ± 52.19 | 109.3 ± 131.3 | 860.1 ± 248.8 | 1.08 ± 3.53 | 0.00 ± 0.00 |
| **IPPO** | 55.77 ± 5.46 | 23.22 ± 5.59 | 101.30 ± 5.97 | 22.57 ± 9.07 | 46.0 ± 15.5 | 922.6 ± 315.4 | 0.04 ± 0.20 | 0.00 ± 0.00 |
| **IPPO-coop** | 55.28 ± 5.04 | 23.92 ± 5.56 | 102.10 ± 7.30 | 23.15 ± 8.94 | 45.2 ± 14.9 | 922.1 ± 315.4 | 0.04 ± 0.20 | 0.00 ± 0.00 |
| **MAPPO** | 61.35 ± 4.56 | 23.65 ± 4.86 | 101.77 ± 6.75 | 26.09 ± 9.46 | 50.6 ± 15.9 | 918.5 ± 315.3 | 0.04 ± 0.20 | 0.00 ± 0.00 |
| **MAPPO+Preempt** | 60.94 ± 5.38 | 10.93 ± 3.09 | 89.43 ± 4.85 | 25.84 ± 9.74 | 50.0 ± 16.1 | 917.2 ± 313.6 | 0.04 ± 0.20 | 0.00 ± 0.00 |

## 3. Per-Scenario Breakdown (Mean ± Std across Test Seeds)

### Scenario: `cars_light`

| Controller | PaxWait (s) | AmbDelay (s) | CorridorTime (s) | AvgQueue | MaxQueue | Throughput | Backlog | Teleports |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Fixed-Time | 85.50 ± 3.44 | 71.89 ± 16.64 | 151.42 ± 19.34 | 14.76 ± 0.37 | 33.2 ± 2.0 | 418.8 ± 6.9 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Actuated | 70.45 ± 2.48 | 64.19 ± 4.39 | 144.75 ± 6.45 | 11.69 ± 0.29 | 30.0 ± 2.2 | 419.6 ± 5.9 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Max-Pressure | 49.76 ± 2.99 | 37.28 ± 5.83 | 117.81 ± 7.28 | 9.24 ± 0.46 | 20.0 ± 1.3 | 422.4 ± 7.8 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| IPPO | 48.48 ± 1.23 | 16.08 ± 2.86 | 97.40 ± 5.67 | 8.61 ± 0.37 | 22.8 ± 2.8 | 423.8 ± 7.2 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| IPPO-coop | 49.34 ± 1.75 | 22.45 ± 4.61 | 103.84 ± 6.99 | 9.52 ± 0.43 | 23.4 ± 3.0 | 421.4 ± 7.0 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| MAPPO | 56.28 ± 3.22 | 22.23 ± 1.46 | 103.51 ± 3.89 | 11.31 ± 0.37 | 26.8 ± 2.6 | 420.4 ± 7.4 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| MAPPO+Preempt | 54.52 ± 3.34 | 8.71 ± 1.78 | 90.46 ± 4.50 | 10.82 ± 0.82 | 25.4 ± 5.6 | 420.2 ± 6.7 | 0.00 ± 0.00 | 0.00 ± 0.00 |

### Scenario: `mixed`

| Controller | PaxWait (s) | AmbDelay (s) | CorridorTime (s) | AvgQueue | MaxQueue | Throughput | Backlog | Teleports |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Fixed-Time | 92.19 ± 4.63 | 78.22 ± 16.34 | 156.90 ± 18.88 | 29.22 ± 0.96 | 59.4 ± 6.4 | 814.6 ± 27.2 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Actuated | 77.29 ± 1.48 | 69.32 ± 8.17 | 148.09 ± 11.17 | 22.17 ± 0.56 | 53.0 ± 4.2 | 821.0 ± 27.6 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Max-Pressure | 64.62 ± 4.28 | 42.32 ± 4.32 | 121.59 ± 3.58 | 23.95 ± 0.97 | 45.4 ± 3.8 | 817.2 ± 24.3 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| IPPO | 52.34 ± 1.37 | 20.33 ± 2.94 | 99.61 ± 4.82 | 18.92 ± 0.69 | 39.6 ± 3.8 | 822.2 ± 25.3 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| IPPO-coop | 51.44 ± 1.11 | 20.39 ± 7.82 | 99.81 ± 10.30 | 19.35 ± 0.58 | 38.4 ± 3.4 | 823.8 ± 28.7 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| MAPPO | 57.47 ± 1.36 | 22.67 ± 4.91 | 101.97 ± 7.20 | 22.56 ± 0.99 | 45.2 ± 2.1 | 818.2 ± 24.5 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| MAPPO+Preempt | 56.54 ± 1.64 | 9.81 ± 2.33 | 89.24 ± 5.09 | 22.37 ± 0.81 | 44.2 ± 1.5 | 818.8 ± 27.8 | 0.00 ± 0.00 | 0.00 ± 0.00 |

### Scenario: `rush_asymmetric`

| Controller | PaxWait (s) | AmbDelay (s) | CorridorTime (s) | AvgQueue | MaxQueue | Throughput | Backlog | Teleports |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Fixed-Time | 93.54 ± 4.67 | 76.11 ± 10.35 | 150.65 ± 12.58 | 40.16 ± 1.64 | 76.0 ± 2.3 | 1077.6 ± 17.0 | 0.20 ± 0.40 | 0.00 ± 0.00 |
| Actuated | 78.52 ± 1.08 | 60.39 ± 2.81 | 135.06 ± 5.07 | 30.25 ± 0.60 | 60.4 ± 2.2 | 1085.4 ± 13.6 | 0.20 ± 0.40 | 0.00 ± 0.00 |
| Max-Pressure | 94.29 ± 43.20 | 50.24 ± 11.64 | 124.45 ± 12.98 | 47.38 ± 23.95 | 93.0 ± 61.0 | 1054.0 ± 66.8 | 3.00 ± 5.51 | 0.00 ± 0.00 |
| IPPO | 57.39 ± 1.32 | 24.14 ± 1.12 | 99.30 ± 3.47 | 27.22 ± 0.90 | 55.6 ± 5.9 | 1093.8 ± 14.5 | 0.20 ± 0.40 | 0.00 ± 0.00 |
| IPPO-coop | 56.65 ± 1.63 | 22.18 ± 3.87 | 97.57 ± 6.18 | 28.08 ± 0.74 | 54.8 ± 5.4 | 1093.6 ± 12.9 | 0.20 ± 0.40 | 0.00 ± 0.00 |
| MAPPO | 62.50 ± 1.45 | 20.14 ± 5.23 | 95.45 ± 7.50 | 30.78 ± 1.02 | 58.8 ± 3.5 | 1088.4 ± 17.8 | 0.20 ± 0.40 | 0.00 ± 0.00 |
| MAPPO+Preempt | 62.22 ± 1.47 | 10.70 ± 2.98 | 86.71 ± 5.34 | 31.19 ± 0.57 | 59.6 ± 6.4 | 1084.6 ± 17.7 | 0.20 ± 0.40 | 0.00 ± 0.00 |

### Scenario: `spillback_stress`

| Controller | PaxWait (s) | AmbDelay (s) | CorridorTime (s) | AvgQueue | MaxQueue | Throughput | Backlog | Teleports |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Fixed-Time | 104.86 ± 11.18 | 79.22 ± 8.98 | 155.81 ± 9.78 | 55.53 ± 6.36 | 97.4 ± 8.1 | 1344.2 ± 34.3 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Actuated | 82.21 ± 1.81 | 66.74 ± 7.02 | 144.01 ± 8.92 | 38.73 ± 1.38 | 75.8 ± 5.6 | 1372.4 ± 41.4 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Max-Pressure | 191.48 ± 63.97 | 146.96 ± 61.34 | 219.58 ± 59.63 | 133.86 ± 55.79 | 338.6 ± 118.3 | 1109.0 ± 95.2 | 2.40 ± 4.80 | 0.00 ± 0.00 |
| IPPO | 62.93 ± 2.04 | 29.51 ± 5.36 | 107.41 ± 6.87 | 35.88 ± 1.43 | 67.4 ± 1.2 | 1375.0 ± 42.5 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| IPPO-coop | 62.57 ± 1.82 | 27.79 ± 3.28 | 105.46 ± 5.03 | 36.17 ± 1.81 | 65.2 ± 5.9 | 1372.8 ± 41.1 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| MAPPO | 67.67 ± 1.28 | 25.36 ± 4.28 | 103.20 ± 5.97 | 39.84 ± 1.49 | 73.8 ± 6.3 | 1371.8 ± 43.1 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| MAPPO+Preempt | 68.03 ± 1.09 | 13.58 ± 3.93 | 91.56 ± 5.03 | 39.99 ± 2.02 | 71.8 ± 2.1 | 1367.2 ± 40.2 | 0.00 ± 0.00 | 0.00 ± 0.00 |

### Scenario: `ambulance_frequent`

| Controller | PaxWait (s) | AmbDelay (s) | CorridorTime (s) | AvgQueue | MaxQueue | Throughput | Backlog | Teleports |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Fixed-Time | 91.13 ± 4.18 | 74.12 ± 2.32 | 149.50 ± 3.63 | 32.30 ± 1.36 | 60.8 ± 3.7 | 886.8 ± 33.1 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Actuated | 77.01 ± 2.75 | 66.88 ± 2.47 | 142.72 ± 4.19 | 24.91 ± 0.77 | 54.6 ± 3.1 | 894.2 ± 31.4 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Max-Pressure | 68.73 ± 3.65 | 41.95 ± 2.64 | 118.13 ± 3.39 | 26.18 ± 1.23 | 49.4 ± 3.7 | 898.0 ± 29.8 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| IPPO | 57.70 ± 4.17 | 26.03 ± 1.37 | 102.79 ± 1.43 | 22.24 ± 0.94 | 44.8 ± 2.7 | 898.2 ± 35.3 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| IPPO-coop | 56.42 ± 3.20 | 26.80 ± 2.29 | 103.81 ± 2.18 | 22.64 ± 1.02 | 44.0 ± 3.2 | 898.8 ± 36.1 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| MAPPO | 62.84 ± 1.95 | 27.87 ± 3.21 | 104.72 ± 3.90 | 25.94 ± 1.15 | 48.6 ± 1.9 | 893.8 ± 33.8 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| MAPPO+Preempt | 63.37 ± 3.06 | 11.87 ± 0.76 | 89.15 ± 2.10 | 24.82 ± 1.29 | 49.0 ± 2.8 | 895.0 ± 34.9 | 0.00 ± 0.00 | 0.00 ± 0.00 |

## 4. Plots & Learning Curves

### Passenger Wait by Scenario
![Passenger Wait Comparison](eval_passenger_wait.png)

### Emergency Ambulance Delay & Corridor Time
![Ambulance Metrics Comparison](eval_ambulance_metrics.png)

### Network Queue & Throughput
![Queue and Throughput Comparison](eval_queue_throughput.png)

### IPPO vs IPPO-coop vs MAPPO Learning Curves (Validation)
![IPPO vs MAPPO Learning Curves](learning_curves.png)

## 5. Honest Limits & Where MARL Loses

- **Overall best passenger wait**: `IPPO-coop` (55.28 s/pax); **overall best ambulance delay**: `MAPPO+Preempt` (10.93 s/amb).
- **MAPPO vs IPPO**: MAPPO (61.35 s pax wait, 23.65 s amb delay) loses to IPPO (55.77 s pax wait, 23.22 s amb delay) at the 26,880-step training budget, consistent with Turn T4's finding that IPPO's compact local critic learns faster per sample and unmixed local rewards give sharper ambulance credit assignment.
- **Preemption trade-off (`MAPPO+Preempt` vs `MAPPO`)**: Ambulance delay changes from 23.65 s to 10.93 s while overall passenger wait changes from 61.35 s to 60.94 s because holding/forcing an ambulance corridor delays cross-street passengers (while still respecting `min_green=10 s` + `3 s` yellow + `2 s` all-red).
- **Per-scenario passenger-wait losses vs baselines**: `mappo` (56.28s) > `maxpressure` (49.76s) on `cars_light`; `mappo_preempt` (54.52s) > `maxpressure` (49.76s) on `cars_light`.
- **Deadlocked runs**: `0` deadlocked runs flagged (totals across all runs: `backlog=33`, `teleports=0`).
- **Generalization & scope limits**: All policies were trained with a single RL seed (`seed=0`) on a synthetic 2×3 left-hand grid without pedestrians, roadside parking, or sensor noise; PCU and passenger weights remain modeling assumptions.
