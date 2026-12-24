# Phase 1 matched priority benchmark

phase1_20261224T045701Z · SUMO 1.29.0 · base 859e25f plus local Phase 1 edits.

Run python -m scripts.phase1 from the repository root. Each controller runs alone and with the same LivePreemptionWrapper. Native actuated signals finish clearance before local takeover and restart on the same green after release.

All 12 runs per case are checked against the route XML hash and ambulance count. Means weight episodes equally. Arrival counts are pooled. Times are seconds. Wait counts speed below 0.1 m/s plus pending insertion time. Delay counts fractional speed loss plus pending time. Passenger weights include ambulance weight 1. Legacy CSV fields avg_passenger_wait, avg_vehicle_wait and p95_wait are speed-loss metrics.

Multi-ambulance demand ends at 300 s with 300 s additional clearance. Test and peak use fixed 1800 s windows. Incomplete trips contribute observed time only. Trip measures elapsed time from scheduled departure. Timeouts count scheduler releases. Deadlock flags use the backlog/teleport/zero-throughput heuristic.

Paired differences subtract MAPPO with priority from the named policy with priority. Negative favors the named policy. Descriptive 95% paired bootstrap intervals resample five seeds within each scenario 10,000 times. These intervals exclude training variability.

## multi_amb · 30 pairs · 600 s

| Controller | Priority | Pax wait | Pax delay | Amb wait | Amb delay | Amb trip | Throughput | Amb arrived | Timeouts |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| fixed | off | 62.96 | 98.29 | 73.23 | 88.10 | 168.15 | 161.80 | 235/235 | 0 |
| fixed | on | 68.32 | 103.21 | 1.92 | 8.19 | 88.25 | 161.67 | 235/235 | 0 |
| actuated | off | 49.56 | 85.35 | 61.82 | 77.40 | 157.37 | 162.20 | 235/235 | 0 |
| actuated | on | 49.49 | 84.23 | 5.33 | 15.21 | 95.31 | 162.23 | 235/235 | 3 |
| maxpressure | off | 32.21 | 62.26 | 32.49 | 43.55 | 123.60 | 162.13 | 235/235 | 0 |
| maxpressure | on | 34.16 | 64.68 | 2.11 | 7.79 | 87.89 | 162.10 | 235/235 | 0 |
| ippo | off | 23.64 | 55.01 | 9.52 | 16.81 | 96.86 | 161.80 | 235/235 | 0 |
| ippo | on | 24.65 | 56.12 | 1.97 | 7.73 | 87.79 | 161.77 | 235/235 | 0 |
| ippo_coop | off | 22.56 | 53.48 | 8.75 | 16.05 | 96.11 | 161.80 | 235/235 | 0 |
| ippo_coop | on | 23.93 | 55.11 | 2.08 | 7.50 | 87.57 | 161.80 | 235/235 | 0 |
| mappo | off | 26.21 | 57.82 | 7.53 | 14.17 | 94.23 | 161.33 | 235/235 | 0 |
| mappo | on | 27.51 | 59.34 | 2.07 | 7.48 | 87.54 | 161.50 | 235/235 | 0 |

**ippo vs MAPPO, both with priority**

- Passenger wait difference -2.86 [-4.43, -1.37], lower in 23/30 pairs
- Passenger delay difference -3.22 [-5.15, -1.37], lower in 20/30 pairs
- Ambulance wait difference -0.10 [-0.64, +0.44], lower in 13/30 pairs
- Ambulance delay difference +0.25 [-0.66, +1.15], lower in 12/30 pairs

**ippo_coop vs MAPPO, both with priority**

- Passenger wait difference -3.58 [-5.05, -2.17], lower in 25/30 pairs
- Passenger delay difference -4.23 [-6.03, -2.52], lower in 22/30 pairs
- Ambulance wait difference +0.01 [-0.34, +0.37], lower in 13/30 pairs
- Ambulance delay difference +0.02 [-0.67, +0.71], lower in 15/30 pairs


## test · 25 pairs · 1800 s

| Controller | Priority | Pax wait | Pax delay | Amb wait | Amb delay | Amb trip | Throughput | Amb arrived | Timeouts |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| fixed | off | 61.20 | 93.44 | 62.34 | 75.91 | 152.86 | 908.40 | 795/866 | 0 |
| fixed | on | 65.04 | 97.27 | 2.45 | 10.42 | 88.89 | 907.84 | 830/866 | 11 |
| actuated | off | 44.88 | 77.09 | 51.18 | 65.50 | 142.92 | 918.52 | 803/866 | 0 |
| actuated | on | 49.62 | 81.53 | 5.98 | 16.99 | 95.34 | 916.88 | 829/866 | 22 |
| maxpressure | off | 37.17 | 65.70 | 37.24 | 48.73 | 126.51 | 917.52 | 811/866 | 0 |
| maxpressure | on | 37.96 | 66.64 | 2.56 | 9.39 | 87.85 | 917.68 | 833/866 | 1 |
| ippo | off | 26.05 | 55.47 | 14.79 | 23.49 | 101.60 | 923.40 | 824/866 | 0 |
| ippo | on | 26.30 | 55.59 | 2.13 | 8.41 | 86.87 | 922.36 | 832/866 | 0 |
| ippo_coop | off | 26.30 | 55.21 | 16.02 | 24.02 | 102.17 | 920.88 | 822/866 | 0 |
| ippo_coop | on | 26.34 | 55.28 | 2.51 | 8.49 | 86.99 | 922.60 | 830/866 | 8 |
| mappo | off | 31.87 | 61.43 | 15.95 | 24.01 | 102.20 | 919.16 | 822/866 | 0 |
| mappo | on | 30.72 | 60.35 | 2.12 | 8.20 | 86.67 | 920.48 | 833/866 | 3 |

**ippo vs MAPPO, both with priority**

- Passenger wait difference -4.41 [-5.20, -3.51], lower in 23/25 pairs
- Passenger delay difference -4.76 [-5.66, -3.75], lower in 23/25 pairs
- Ambulance wait difference +0.01 [-0.40, +0.42], lower in 12/25 pairs
- Ambulance delay difference +0.21 [-0.36, +0.77], lower in 11/25 pairs

**ippo_coop vs MAPPO, both with priority**

- Passenger wait difference -4.38 [-4.90, -3.85], lower in 25/25 pairs
- Passenger delay difference -5.07 [-5.73, -4.40], lower in 24/25 pairs
- Ambulance wait difference +0.38 [-0.04, +0.81], lower in 11/25 pairs
- Ambulance delay difference +0.29 [-0.26, +0.84], lower in 13/25 pairs


## peak_test · 5 pairs · 1800 s

| Controller | Priority | Pax wait | Pax delay | Amb wait | Amb delay | Amb trip | Throughput | Amb arrived | Timeouts |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| fixed | off | 79.69 | 119.25 | 61.04 | 78.39 | 150.72 | 1841.40 | 194/225 | 0 |
| fixed | on | 107.12 | 145.62 | 10.56 | 22.31 | 96.59 | 1761.80 | 200/225 | 4 |
| actuated | off | 49.29 | 84.53 | 45.68 | 61.70 | 134.19 | 1886.60 | 196/225 | 0 |
| actuated | on | 64.18 | 100.15 | 6.15 | 19.06 | 94.38 | 1866.00 | 208/225 | 10 |
| maxpressure | off | 55.39 | 89.40 | 46.49 | 60.89 | 134.65 | 1869.00 | 199/225 | 0 |
| maxpressure | on | 60.74 | 95.46 | 2.89 | 12.25 | 87.93 | 1860.20 | 208/225 | 7 |
| ippo | off | 36.91 | 71.14 | 23.49 | 35.61 | 110.01 | 1889.20 | 204/225 | 0 |
| ippo | on | 38.27 | 72.51 | 2.60 | 11.65 | 87.21 | 1890.60 | 206/225 | 1 |
| ippo_coop | off | 37.12 | 70.55 | 23.57 | 34.81 | 109.54 | 1888.80 | 205/225 | 0 |
| ippo_coop | on | 36.73 | 70.27 | 1.98 | 9.40 | 84.95 | 1892.20 | 208/225 | 2 |
| mappo | off | 49.30 | 83.69 | 21.30 | 32.77 | 106.99 | 1851.40 | 204/225 | 0 |
| mappo | on | 42.02 | 76.10 | 2.76 | 11.25 | 86.76 | 1880.60 | 207/225 | 0 |

**ippo vs MAPPO, both with priority**

- Passenger wait difference -3.75 [-6.05, -0.66], lower in 4/5 pairs
- Passenger delay difference -3.59 [-5.94, -0.39], lower in 4/5 pairs
- Ambulance wait difference -0.15 [-0.47, +0.16], lower in 3/5 pairs
- Ambulance delay difference +0.40 [-0.13, +1.08], lower in 2/5 pairs

**ippo_coop vs MAPPO, both with priority**

- Passenger wait difference -5.29 [-6.92, -3.15], lower in 5/5 pairs
- Passenger delay difference -5.82 [-7.44, -3.76], lower in 5/5 pairs
- Ambulance wait difference -0.78 [-1.25, -0.29], lower in 4/5 pairs
- Ambulance delay difference -1.84 [-2.42, -1.13], lower in 5/5 pairs


## Recorded events

- conflict_green_events 0
- teleports 0
- deadlock_events 0
- invalid_route_events 0
- invalid_phase_requests 0
- preemption_timeout_events 72

## File hashes at report generation

- results/phase1/runs.csv 7b287213b74a08f62dbce8787af7eccaf9115e363fa3ed5210d3c62be25120c6
- checkpoints/ippo_best.pt 48f9e192f0bae478031a4b16f67dc4ac93fcc02642715a2c3104c0a41798a189
- checkpoints/ippo_coop_best.pt 00405771b657514b51d540df6c2358592b925605212078facf5d80e61facb8ff
- checkpoints/mappo_best.pt a8e01dbe5a3ef7e0e46e32af6058eea25182adae4006872b958ace8a818eaee4
- sumo_net/grid_2x3.net.xml 6326f7da795b8cc624bcd996d8cebc3c5f1d7ed0c348edb3d6d0a23f113ff39b
- scripts/phase1.py 44bf048ff92d58ef888f61635af055cec1b8dceb22e978ee3cfe9912ad56e3c3
- scripts/evaluate_v2.py 9d615991193852aed00f1e15dcc43ea353818b854188b580ebb002eea1ebf8c3
- env/traffic_env.py 980782310fefd88ff7738a06521fc8e78886702ecef7d65681b9dccf293bffc9
- env/metrics.py d878a91ab136f2f8dd4fc2396a904c127f453eade79cdc092e568442bdbd60f0
- backend/preemption.py 6770eb9af1cf40b83361cebb292614f08ce38415618f09b638246efad7e26cef
- baselines/emergency.py c82c84d70f4845eacde3c0156ed5a3d28af49ddbee2119bed9b1856db49cb3fc
