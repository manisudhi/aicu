# AICUXORA · corridor benchmark

All times in seconds. Equal weight per episode. Arrivals and release counts are pooled. Wait includes stopped time below 0.1 m/s and insertion backlog. Delay is fractional speed loss. Trips unfinished at cutoff contribute observed time only.

Plain learned names with _live are Phase 1. p2 uses sublane forecasting. p3 adds reservations and trains with the priority scheduler. Advisory uses the same Phase 3 weights and forecasts without forced downstream pre-clearing. p4 adds graph attention over three samples of upstream history. p5 is a follow-up IPPO trained with randomized demand and vehicle dynamics after the first results were inspected. The same evaluation demand was reused. Fixed and actuated run without priority.

Demand, horizons, ambulance counts and simulator version match across controllers per case. Standard and peak use 1800 s. Multi-ambulance uses 300 s plus 300 s clearance. Stress seeds 300–304 and unseen seeds 400–404 use 600 s plus 300 s clearance. Each policy was trained once with seed 0. These results do not estimate training variability.

## test · 25 matched cases

| Controller | Wait | Passenger delay | Ambulance delay | Amb trip | Arrived | Hold releases | Pre-clear steps |
|---|---:|---:|---:|---:|---:|---:|---:|
| actuated | 44.88 | 77.09 | 65.50 | 142.92 | 803/866 | 0 | 0 |
| actuated_live | 49.62 | 81.53 | 16.99 | 95.34 | 829/866 | 22 | 0 |
| fixed | 61.20 | 93.44 | 75.91 | 152.86 | 795/866 | 0 | 0 |
| fixed_live | 65.04 | 97.27 | 10.42 | 88.89 | 830/866 | 11 | 0 |
| ippo_coop_live | 26.34 | 55.28 | 8.49 | 86.99 | 830/866 | 8 | 0 |
| ippo_live | 26.30 | 55.59 | 8.41 | 86.87 | 832/866 | 0 | 0 |
| mappo_live | 30.72 | 60.35 | 8.20 | 86.67 | 833/866 | 3 | 0 |
| maxpressure_live | 37.96 | 66.64 | 9.39 | 87.85 | 833/866 | 1 | 0 |
| p2_ippo_coop_live | 25.97 | 54.62 | 8.40 | 86.89 | 830/866 | 3 | 0 |
| p2_ippo_live | 22.97 | 50.88 | 8.25 | 86.74 | 832/866 | 2 | 0 |
| p2_mappo_live | 27.32 | 56.73 | 8.81 | 87.28 | 832/866 | 1 | 0 |
| p3_ippo | 21.91 | 50.05 | 9.95 | 88.42 | 833/866 | 3 | 433 |
| p3_ippo_advisory | 21.63 | 49.83 | 9.65 | 88.16 | 834/866 | 1 | 0 |
| p3_ippo_coop | 24.47 | 53.02 | 9.45 | 87.95 | 832/866 | 4 | 369 |
| p3_ippo_coop_advisory | 24.76 | 53.27 | 9.73 | 88.21 | 829/866 | 4 | 0 |
| p3_mappo | 24.65 | 53.36 | 9.80 | 88.31 | 832/866 | 3 | 403 |
| p3_mappo_advisory | 23.92 | 52.52 | 9.16 | 87.64 | 831/866 | 3 | 0 |
| p4_mappo | 24.23 | 53.04 | 9.66 | 88.16 | 832/866 | 5 | 408 |
| p5_ippo | 25.66 | 55.09 | 10.16 | 88.65 | 832/866 | 3 | 459 |

## peak_test · 5 matched cases

| Controller | Wait | Passenger delay | Ambulance delay | Amb trip | Arrived | Hold releases | Pre-clear steps |
|---|---:|---:|---:|---:|---:|---:|---:|
| actuated | 49.29 | 84.53 | 61.70 | 134.19 | 196/225 | 0 | 0 |
| actuated_live | 64.18 | 100.15 | 19.06 | 94.38 | 208/225 | 10 | 0 |
| fixed | 79.69 | 119.25 | 78.39 | 150.72 | 194/225 | 0 | 0 |
| fixed_live | 107.12 | 145.62 | 22.31 | 96.59 | 200/225 | 4 | 0 |
| ippo_coop_live | 36.73 | 70.27 | 9.40 | 84.95 | 208/225 | 2 | 0 |
| ippo_live | 38.27 | 72.51 | 11.65 | 87.21 | 206/225 | 1 | 0 |
| mappo_live | 42.02 | 76.10 | 11.25 | 86.76 | 207/225 | 0 | 0 |
| maxpressure_live | 60.74 | 95.46 | 12.25 | 87.93 | 208/225 | 7 | 0 |
| p2_ippo_coop_live | 37.11 | 71.23 | 10.64 | 86.13 | 207/225 | 2 | 0 |
| p2_ippo_live | 37.59 | 71.81 | 11.60 | 87.16 | 206/225 | 1 | 0 |
| p2_mappo_live | 44.72 | 79.97 | 12.18 | 87.77 | 208/225 | 1 | 0 |
| p3_ippo | 36.82 | 71.43 | 12.52 | 88.03 | 207/225 | 4 | 169 |
| p3_ippo_advisory | 35.44 | 69.64 | 13.43 | 88.84 | 207/225 | 4 | 0 |
| p3_ippo_coop | 39.55 | 73.73 | 11.71 | 87.36 | 207/225 | 1 | 152 |
| p3_ippo_coop_advisory | 37.54 | 71.60 | 11.77 | 87.45 | 207/225 | 2 | 0 |
| p3_mappo | 36.53 | 70.22 | 11.20 | 86.80 | 207/225 | 1 | 167 |
| p3_mappo_advisory | 36.42 | 70.15 | 11.91 | 87.59 | 208/225 | 2 | 0 |
| p4_mappo | 39.38 | 73.89 | 11.94 | 87.40 | 207/225 | 5 | 188 |
| p5_ippo | 39.80 | 74.81 | 11.96 | 87.39 | 207/225 | 4 | 200 |

## multi_amb · 30 matched cases

| Controller | Wait | Passenger delay | Ambulance delay | Amb trip | Arrived | Hold releases | Pre-clear steps |
|---|---:|---:|---:|---:|---:|---:|---:|
| actuated | 49.56 | 85.35 | 77.40 | 157.37 | 235/235 | 0 | 0 |
| actuated_live | 49.49 | 84.23 | 15.21 | 95.31 | 235/235 | 3 | 0 |
| fixed | 62.96 | 98.29 | 88.10 | 168.15 | 235/235 | 0 | 0 |
| fixed_live | 68.32 | 103.21 | 8.19 | 88.25 | 235/235 | 0 | 0 |
| ippo_coop_live | 23.93 | 55.11 | 7.50 | 87.57 | 235/235 | 0 | 0 |
| ippo_live | 24.65 | 56.12 | 7.73 | 87.79 | 235/235 | 0 | 0 |
| mappo_live | 27.51 | 59.34 | 7.48 | 87.54 | 235/235 | 0 | 0 |
| maxpressure_live | 34.16 | 64.68 | 7.79 | 87.89 | 235/235 | 0 | 0 |
| p2_ippo_coop_live | 26.48 | 58.44 | 8.22 | 88.31 | 235/235 | 0 | 0 |
| p2_ippo_live | 23.18 | 54.85 | 8.18 | 88.26 | 235/235 | 0 | 0 |
| p2_mappo_live | 27.91 | 59.77 | 8.03 | 88.10 | 235/235 | 0 | 0 |
| p3_ippo | 20.07 | 51.28 | 10.11 | 90.18 | 235/235 | 0 | 70 |
| p3_ippo_advisory | 19.70 | 50.91 | 9.63 | 89.71 | 235/235 | 0 | 0 |
| p3_ippo_coop | 24.38 | 56.29 | 8.83 | 88.93 | 235/235 | 0 | 64 |
| p3_ippo_coop_advisory | 24.02 | 55.81 | 8.83 | 88.93 | 235/235 | 0 | 0 |
| p3_mappo | 22.82 | 53.85 | 9.23 | 89.34 | 235/235 | 0 | 72 |
| p3_mappo_advisory | 22.96 | 54.12 | 8.64 | 88.72 | 235/235 | 0 | 0 |
| p4_mappo | 23.10 | 54.77 | 10.02 | 90.11 | 235/235 | 0 | 92 |
| p5_ippo | 22.84 | 54.46 | 9.59 | 89.67 | 235/235 | 0 | 80 |

## stress · 20 matched cases

| Controller | Wait | Passenger delay | Ambulance delay | Amb trip | Arrived | Hold releases | Pre-clear steps |
|---|---:|---:|---:|---:|---:|---:|---:|
| actuated | 50.93 | 96.60 | 78.95 | 162.16 | 108/108 | 0 | 0 |
| fixed | 66.36 | 112.33 | 95.79 | 179.07 | 108/108 | 0 | 0 |
| maxpressure_live | 42.13 | 84.22 | 16.37 | 99.74 | 108/108 | 0 | 0 |
| p2_ippo_live | 30.74 | 73.06 | 16.12 | 99.49 | 108/108 | 0 | 0 |
| p3_ippo | 26.51 | 68.54 | 17.91 | 101.28 | 108/108 | 0 | 54 |
| p3_ippo_coop | 31.16 | 73.88 | 16.64 | 99.96 | 108/108 | 0 | 58 |
| p3_mappo | 30.67 | 72.99 | 16.63 | 99.98 | 108/108 | 0 | 55 |
| p4_mappo | 29.30 | 72.05 | 16.81 | 100.13 | 108/108 | 0 | 58 |
| p5_ippo | 29.50 | 72.43 | 16.06 | 99.44 | 108/108 | 0 | 69 |

## unseen · 20 matched cases

| Controller | Wait | Passenger delay | Ambulance delay | Amb trip | Arrived | Hold releases | Pre-clear steps |
|---|---:|---:|---:|---:|---:|---:|---:|
| actuated | 49.71 | 85.09 | 70.27 | 149.97 | 261/261 | 0 | 0 |
| fixed | 61.68 | 97.14 | 73.41 | 153.08 | 260/261 | 0 | 0 |
| ippo_live | 28.67 | 60.49 | 8.99 | 88.79 | 261/261 | 1 | 0 |
| maxpressure_live | 40.27 | 71.92 | 9.03 | 88.81 | 261/261 | 2 | 0 |
| p2_ippo_coop_live | 29.51 | 61.87 | 8.81 | 88.58 | 261/261 | 1 | 0 |
| p2_ippo_live | 27.15 | 59.31 | 9.06 | 88.82 | 261/261 | 1 | 0 |
| p3_ippo | 26.74 | 58.98 | 10.51 | 90.28 | 261/261 | 1 | 119 |
| p3_ippo_coop | 28.56 | 60.84 | 9.98 | 89.74 | 261/261 | 1 | 122 |
| p3_mappo | 27.82 | 59.51 | 9.30 | 89.05 | 261/261 | 2 | 128 |
| p4_mappo | 26.88 | 58.92 | 10.71 | 90.49 | 261/261 | 2 | 157 |
| p5_ippo | 29.47 | 62.30 | 9.87 | 89.64 | 261/261 | 3 | 120 |

## stress / bus_stop · 5 matched cases

| Controller | Wait | Passenger delay | Ambulance delay | Amb trip | Arrived | Hold releases | Pre-clear steps |
|---|---:|---:|---:|---:|---:|---:|---:|
| actuated | 62.30 | 98.58 | 73.37 | 156.56 | 27/27 | 0 | 0 |
| fixed | 77.12 | 113.82 | 87.84 | 171.17 | 27/27 | 0 | 0 |
| maxpressure_live | 52.08 | 84.61 | 9.24 | 92.66 | 27/27 | 0 | 0 |
| p2_ippo_live | 39.90 | 72.58 | 12.71 | 96.07 | 27/27 | 0 | 0 |
| p3_ippo | 37.13 | 69.96 | 13.84 | 97.24 | 27/27 | 0 | 11 |
| p3_ippo_coop | 42.57 | 75.78 | 10.11 | 93.45 | 27/27 | 0 | 18 |
| p3_mappo | 40.53 | 72.88 | 10.76 | 94.20 | 27/27 | 0 | 19 |
| p4_mappo | 39.33 | 72.37 | 10.83 | 94.17 | 27/27 | 0 | 11 |
| p5_ippo | 38.96 | 72.34 | 11.81 | 95.15 | 27/27 | 0 | 17 |

## stress / motorcycles · 5 matched cases

| Controller | Wait | Passenger delay | Ambulance delay | Amb trip | Arrived | Hold releases | Pre-clear steps |
|---|---:|---:|---:|---:|---:|---:|---:|
| actuated | 43.66 | 72.21 | 68.77 | 152.05 | 27/27 | 0 | 0 |
| fixed | 54.15 | 83.09 | 81.05 | 164.36 | 27/27 | 0 | 0 |
| maxpressure_live | 31.86 | 56.40 | 8.99 | 92.41 | 27/27 | 0 | 0 |
| p2_ippo_live | 31.06 | 57.51 | 8.20 | 91.62 | 27/27 | 0 | 0 |
| p3_ippo | 22.66 | 48.76 | 9.45 | 92.82 | 27/27 | 0 | 13 |
| p3_ippo_coop | 27.97 | 55.05 | 9.11 | 92.48 | 27/27 | 0 | 10 |
| p3_mappo | 30.06 | 56.78 | 10.66 | 94.06 | 27/27 | 0 | 14 |
| p4_mappo | 24.77 | 51.22 | 7.86 | 91.21 | 27/27 | 0 | 15 |
| p5_ippo | 27.05 | 53.94 | 8.45 | 91.88 | 27/27 | 0 | 18 |

## stress / rain · 5 matched cases

| Controller | Wait | Passenger delay | Ambulance delay | Amb trip | Arrived | Hold releases | Pre-clear steps |
|---|---:|---:|---:|---:|---:|---:|---:|
| actuated | 46.15 | 128.49 | 99.11 | 182.30 | 27/27 | 0 | 0 |
| fixed | 69.25 | 151.83 | 115.72 | 198.88 | 27/27 | 0 | 0 |
| maxpressure_live | 45.13 | 124.40 | 35.11 | 118.32 | 27/27 | 0 | 0 |
| p2_ippo_live | 24.21 | 102.02 | 32.99 | 116.24 | 27/27 | 0 | 0 |
| p3_ippo | 23.52 | 100.61 | 36.77 | 120.02 | 27/27 | 0 | 17 |
| p3_ippo_coop | 27.35 | 105.74 | 35.75 | 119.01 | 27/27 | 0 | 12 |
| p3_mappo | 28.64 | 107.64 | 32.86 | 116.02 | 27/27 | 0 | 9 |
| p4_mappo | 25.17 | 103.88 | 37.12 | 120.39 | 27/27 | 0 | 18 |
| p5_ippo | 24.84 | 103.28 | 33.84 | 117.20 | 27/27 | 0 | 19 |

## stress / surge · 5 matched cases

| Controller | Wait | Passenger delay | Ambulance delay | Amb trip | Arrived | Hold releases | Pre-clear steps |
|---|---:|---:|---:|---:|---:|---:|---:|
| actuated | 51.61 | 87.10 | 74.53 | 157.74 | 27/27 | 0 | 0 |
| fixed | 64.95 | 100.59 | 98.57 | 181.85 | 27/27 | 0 | 0 |
| maxpressure_live | 39.46 | 71.46 | 12.14 | 95.56 | 27/27 | 0 | 0 |
| p2_ippo_live | 27.80 | 60.11 | 10.60 | 94.01 | 27/27 | 0 | 0 |
| p3_ippo | 22.72 | 54.81 | 11.58 | 95.04 | 27/27 | 0 | 13 |
| p3_ippo_coop | 26.73 | 58.94 | 11.59 | 94.90 | 27/27 | 0 | 18 |
| p3_mappo | 23.46 | 54.65 | 12.26 | 95.64 | 27/27 | 0 | 13 |
| p4_mappo | 27.93 | 60.74 | 11.45 | 94.75 | 27/27 | 0 | 14 |
| p5_ippo | 27.14 | 60.15 | 10.14 | 93.54 | 27/27 | 0 | 15 |

## unseen / ambulance_frequent · 5 matched cases

| Controller | Wait | Passenger delay | Ambulance delay | Amb trip | Arrived | Hold releases | Pre-clear steps |
|---|---:|---:|---:|---:|---:|---:|---:|
| actuated | 49.34 | 83.49 | 75.09 | 156.27 | 144/144 | 0 | 0 |
| fixed | 58.90 | 92.00 | 75.13 | 156.36 | 144/144 | 0 | 0 |
| ippo_live | 28.50 | 58.43 | 11.04 | 92.29 | 144/144 | 1 | 0 |
| maxpressure_live | 38.20 | 68.71 | 10.55 | 91.83 | 144/144 | 2 | 0 |
| p2_ippo_coop_live | 29.79 | 60.33 | 11.10 | 92.39 | 144/144 | 1 | 0 |
| p2_ippo_live | 25.71 | 55.81 | 10.44 | 91.74 | 144/144 | 1 | 0 |
| p3_ippo | 26.54 | 56.86 | 12.61 | 93.94 | 144/144 | 1 | 51 |
| p3_ippo_coop | 28.58 | 59.33 | 12.08 | 93.32 | 144/144 | 1 | 52 |
| p3_mappo | 29.42 | 59.79 | 12.08 | 93.37 | 144/144 | 2 | 59 |
| p4_mappo | 27.10 | 57.46 | 11.99 | 93.31 | 144/144 | 2 | 57 |
| p5_ippo | 29.50 | 60.48 | 11.78 | 93.10 | 144/144 | 3 | 49 |

## unseen / mixed · 5 matched cases

| Controller | Wait | Passenger delay | Ambulance delay | Amb trip | Arrived | Hold releases | Pre-clear steps |
|---|---:|---:|---:|---:|---:|---:|---:|
| actuated | 49.29 | 84.14 | 75.05 | 155.57 | 18/18 | 0 | 0 |
| fixed | 60.32 | 95.41 | 53.96 | 134.71 | 18/18 | 0 | 0 |
| ippo_live | 26.00 | 57.63 | 6.49 | 87.21 | 18/18 | 0 | 0 |
| maxpressure_live | 34.94 | 65.94 | 6.29 | 86.92 | 18/18 | 0 | 0 |
| p2_ippo_coop_live | 26.87 | 58.96 | 5.65 | 86.28 | 18/18 | 0 | 0 |
| p2_ippo_live | 24.05 | 56.16 | 6.36 | 87.01 | 18/18 | 0 | 0 |
| p3_ippo | 22.67 | 54.17 | 6.27 | 86.90 | 18/18 | 0 | 9 |
| p3_ippo_coop | 25.42 | 57.58 | 5.36 | 86.05 | 18/18 | 0 | 9 |
| p3_mappo | 23.84 | 54.33 | 5.28 | 85.86 | 18/18 | 0 | 6 |
| p4_mappo | 22.79 | 54.43 | 7.54 | 88.15 | 18/18 | 0 | 10 |
| p5_ippo | 26.02 | 58.91 | 6.14 | 86.78 | 18/18 | 0 | 11 |

## unseen / peak · 5 matched cases

| Controller | Wait | Passenger delay | Ambulance delay | Amb trip | Arrived | Hold releases | Pre-clear steps |
|---|---:|---:|---:|---:|---:|---:|---:|
| actuated | 52.31 | 88.59 | 66.88 | 143.63 | 64/64 | 0 | 0 |
| fixed | 67.60 | 105.01 | 77.43 | 153.84 | 63/64 | 0 | 0 |
| ippo_live | 34.79 | 68.42 | 7.33 | 84.15 | 64/64 | 0 | 0 |
| maxpressure_live | 49.43 | 82.98 | 8.33 | 85.13 | 64/64 | 0 | 0 |
| p2_ippo_coop_live | 35.24 | 69.40 | 8.45 | 85.23 | 64/64 | 0 | 0 |
| p2_ippo_live | 33.34 | 67.39 | 8.90 | 85.65 | 64/64 | 0 | 0 |
| p3_ippo | 32.70 | 67.19 | 10.83 | 87.59 | 64/64 | 0 | 36 |
| p3_ippo_coop | 34.79 | 68.92 | 10.86 | 87.62 | 64/64 | 0 | 42 |
| p3_mappo | 33.11 | 66.94 | 10.26 | 87.03 | 64/64 | 0 | 40 |
| p4_mappo | 32.80 | 66.76 | 10.43 | 87.23 | 64/64 | 0 | 54 |
| p5_ippo | 36.05 | 70.64 | 10.34 | 87.13 | 64/64 | 0 | 39 |

## unseen / rush_asymmetric · 5 matched cases

| Controller | Wait | Passenger delay | Ambulance delay | Amb trip | Arrived | Hold releases | Pre-clear steps |
|---|---:|---:|---:|---:|---:|---:|---:|
| actuated | 47.90 | 84.15 | 64.09 | 144.41 | 35/35 | 0 | 0 |
| fixed | 59.89 | 96.15 | 87.11 | 167.43 | 35/35 | 0 | 0 |
| ippo_live | 25.37 | 57.47 | 11.09 | 91.50 | 35/35 | 0 | 0 |
| maxpressure_live | 38.51 | 70.06 | 10.94 | 91.35 | 35/35 | 0 | 0 |
| p2_ippo_coop_live | 26.14 | 58.79 | 10.03 | 90.45 | 35/35 | 0 | 0 |
| p2_ippo_live | 25.50 | 57.89 | 10.53 | 90.90 | 35/35 | 0 | 0 |
| p3_ippo | 25.05 | 57.69 | 12.33 | 92.68 | 35/35 | 0 | 23 |
| p3_ippo_coop | 25.43 | 57.53 | 11.64 | 91.98 | 35/35 | 0 | 19 |
| p3_mappo | 24.91 | 56.96 | 9.57 | 89.93 | 35/35 | 0 | 23 |
| p4_mappo | 24.84 | 57.03 | 12.89 | 93.27 | 35/35 | 0 | 36 |
| p5_ippo | 26.31 | 59.19 | 11.23 | 91.55 | 35/35 | 0 | 21 |

## Event counts across the 880 new runs

- conflict_green_events 0
- teleports 0
- deadlock_events 0
- invalid_route_events 0
- invalid_phase_requests 0
- preemption_timeout_events 63
- preclear_steps 4266
- contested_steps 59
