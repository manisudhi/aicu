# AICUXORA (PS-03) — Previous Prompt Report & Complete Evaluation Report

Generated: 2026-12-23  
Repository HEAD: `fd66a91` (`[Stabilization] Bounded preemption, sublane config, WS epoch sync and UI polish`) + uncommitted working-tree upgrades (diverse 13-model 3D city, metric scaling/UX, `keepClear="true"`, tuned SL2015 sublane config).

---

## Part 1 — Previous Prompt Report (Old vs. New Evaluation Comparison)

### What Changed Between Runs
- **`0f40286` (pre-curved straight grid) vs. `9230037` (curved road only):** `git diff --stat 0f40286..HEAD -- results/eval.csv` returned **empty (0 lines changed)**. Because Stage 1 curved roads preserved edge lengths within `4.51%`, the stored `results/eval.csv` and `results/report.md` match the straight-grid baseline (`elapsed_sec = 1026.62 s`, `deadlocked_runs = 3`).
- **Current working tree (New Evaluation):** Runs on the **curved road network** with:
  - `keepClear="true"` on all connections (`scripts/build_network.py`)
  - `--collision.action warn` and `--time-to-teleport -1` (honest physics, no teleporting)
  - Tuned SL2015 sublane parameters (`lcSpeedGain`, `lcSublane`, `lcKeepRight="0"`) across `scripts/make_demand.py`, `sumo_net/vtypes.add.xml`, and `sumo_net/demand/peak/peak_seed0..4.rou.xml`
  - Unchanged RL code/weights (`git diff --stat -- marl/ checkpoints/ baselines/ scripts/train.py` is **empty**)
- **Uncommitted Frontend Changes (no effect on SUMO metrics):** 7 new CC0 `mint.gg` building GLBs logged in `docs/ASSETS.md` (13 total unique building models), anti-repetition road-facing city layout with pocket parks in `frontend/src/scene/cityProps.ts`, metric Box3 scale normalization, and interactive junction/ambulance camera UX.

### Side-by-Side Delta Summary — 175-Run Unseen Test Split (`5` scenarios × `5` seeds `100..104`, `1800 s`)

| Controller | PaxWait (Old → New, Δ) | AmbDelay (Old → New, Δ) | CorridorTime (Old → New) | AvgQueue (Old → New) | Throughput (Old → New) | Teleports (Old → New) |
|---|---:|---:|---:|---:|---:|---:|
| **Fixed-Time** | 94.20 → 93.44 (**-0.76**) | 76.30 → 75.91 (**-0.39**) | 153.24 → 152.86 | 34.51 → 34.39 | 907.9 → 908.4 | 0.00 → 0.00 |
| **Actuated** | 77.93 → 77.09 (**-0.83**) | 65.20 → 65.50 (+0.30) | 142.72 → 142.92 | 25.54 → 25.55 | 918.8 → 918.5 | 0.00 → 0.00 |
| **Max-Pressure** | 91.77 → 93.77 (+2.01) | 59.94 → 63.75 (+3.81) | 136.69 → 140.31 | 46.33 → 48.12 | 860.0 → 860.1 | 0.04 → **0.00** |
| **IPPO** | 55.35 → 55.77 (+0.42) | 22.57 → 23.22 (+0.65) | 100.74 → 101.30 | 22.40 → 22.57 | 922.5 → 922.6 | 0.04 → **0.00** |
| **IPPO-coop** | 56.28 → **55.28** (**-0.99**) | 25.27 → 23.92 (**-1.35**) | 103.43 → 102.10 | 23.48 → 23.15 | 921.5 → 922.1 | 0.00 → 0.00 |
| **MAPPO** | 62.04 → 61.35 (**-0.69**) | 23.24 → 23.65 (+0.41) | 101.49 → 101.77 | 26.28 → 26.09 | 918.8 → 918.5 | 0.04 → **0.00** |
| **MAPPO+Preempt** | 61.88 → 60.94 (**-0.94**) | 11.19 → **10.93** (**-0.25**) | 89.65 → **89.43** | 26.26 → 25.84 | 917.4 → 917.2 | 0.00 → 0.00 |

- **Deadlocked runs flagged:** **3 → 0**
- **Wall-clock evaluation time:** **1026.62 s → 156.92 s**

### Side-by-Side Delta Summary — Heavy Indian Rush-Hour (`peak`, `4100 veh/hr`, `5` seeds `0..4`, `1800 s`)

| Controller | PaxWait (Old → New, Δ) | AmbDelay (Old → New, Δ) | CorridorTime (Old → New) | AvgQueue (Old → New) | MaxQueue (Old → New) | Throughput (Old → New) | Teleports (Old → New) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Fixed-Time** | 112.81 → 106.94 (**-5.87**) | 95.19 → 89.95 (**-5.24**) | 171.65 → 166.66 | 82.57 → 78.34 | 148.4 → 141.4 | 1793.6 → 1804.8 | 0.20 → **0.00** |
| **Actuated** | 84.28 → 84.23 (**-0.05**) | 70.77 → 67.23 (**-3.54**) | 147.95 → 144.78 | 55.20 → 55.49 | 109.8 → 101.4 | 1843.0 → 1843.8 | 0.20 → **0.00** |
| **Max-Pressure** | 278.18 → 248.38 (**-29.80**) | 179.74 → 174.49 (**-5.26**) | 245.04 → 241.36 | 266.61 → 238.95 | 695.2 → 630.6 | 1230.4 → 1297.4 | 0.00 → 0.00 |
| **IPPO** | 70.69 → **66.50** (**-4.19**) | 39.76 → 36.04 (**-3.72**) | 117.66 → 114.02 | 53.88 → 49.88 | 100.8 → 89.0 | 1848.4 → 1854.6 | 0.00 → 0.00 |
| **IPPO-coop** | 68.32 → 68.32 (0.00) | 40.74 → 36.68 (**-4.06**) | 118.90 → 114.71 | 53.27 → 52.54 | 94.0 → 93.4 | 1849.2 → 1845.8 | 0.00 → 0.00 |
| **MAPPO** | 100.31 → 74.24 (**-26.06**) | 56.93 → 35.91 (**-21.02**) | 133.25 → 113.92 | 83.99 → 58.15 | 194.0 → 104.8 | 1747.0 → 1838.8 | 0.00 → 0.00 |
| **MAPPO+Preempt** | 79.85 → 73.83 (**-6.01**) | 20.17 → **17.04** (**-3.13**) | 97.78 → **95.31** | 61.69 → 57.35 | 132.8 → 108.0 | 1811.8 → 1846.0 | 0.00 → 0.00 |

- **`MAPPO+Preempt (LiveEngine)`** (`LivePreemptionWrapper`, 5 peak runs): `PaxWait = 74.70 ± 2.44 s`, `AmbDelay = 22.70 ± 5.24 s`, `CorridorTime = 100.91 ± 7.87 s`, `AvgQueue = 59.14 ± 4.01`, `MaxQueue = 107.60 ± 11.59`, `Throughput = 1831.40 ± 27.13`, `Backlog = 0.20 ± 0.40`, `Teleports = 0.00 ± 0.00`.

---

## Part 2 — Complete Previous Evaluation Report (`0f40286` / `9230037` Snapshot)

Source snapshot: `scratch/prev_eval/report.md`, `scratch/prev_eval/peak_report.md`, `scratch/prev_eval/eval_summary.json`.

### 2.1 Evaluation Protocol & Modeling Assumptions
- **Demand split:** Unseen test demand (`split="test"`), scenarios `['cars_light', 'mixed', 'rush_asymmetric', 'spillback_stress', 'ambulance_frequent']`, seeds `[100, 101, 102, 103, 104]`, horizon `1800 s`.
- **Total evaluated runs:** `175` (`7` controllers × `5` scenarios × `5` seeds). Zero seeds dropped; `deadlocked_runs = 3`.
- **Elapsed time:** `1026.62 s`.
- **Physics & constraints:** `--time-to-teleport -1`, `--lateral-resolution 0.8` (`SL2015`), `has.bluelight.device=false`, identical `.rou.xml` SHA-256 across all controllers, no retraining or tuning on test demand.
- **Unfinished & uninserted accounting:** Per `env/metrics.py`, `avg_passenger_wait`, `ambulance_delay`, and `corridor_time` include finished, active (unfinished), and pending uninserted (`backlog`) vehicles.
- **Modeling assumptions (`env/config.py`):** PCU values `{'two_wheeler': 0.5, 'auto_rickshaw': 1.2, 'car': 1.0, 'bus': 3.0, 'ambulance': 1.0}` and passenger weights `{'two_wheeler': 1.2, 'auto_rickshaw': 2.5, 'car': 2.0, 'bus': 40.0, 'ambulance': 1.0}`.

### 2.2 Overall Test Results (Previous, Mean ± Std)

| Controller | PaxWait (s/pax) | AmbDelay (s/amb) | CorridorTime (s) | AvgQueue (veh) | MaxQueue (veh) | Throughput (veh) | Backlog (veh) | Teleports |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Fixed-Time** | 94.20 ± 10.74 | 76.30 ± 12.11 | 153.24 ± 14.09 | 34.51 ± 14.19 | 66.1 ± 23.8 | 907.9 ± 306.2 | 0.04 ± 0.20 | 0.00 ± 0.00 |
| **Actuated** | 77.93 ± 4.94 | 65.20 ± 6.66 | 142.72 ± 8.46 | 25.54 ± 9.24 | 55.7 ± 15.8 | 918.8 ± 313.5 | 0.04 ± 0.20 | 0.00 ± 0.00 |
| **Max-Pressure** | 91.77 ± 56.24 | 59.94 ± 33.87 | 136.69 ± 31.82 | 46.33 ± 46.27 | 109.0 ± 125.5 | 860.0 ± 248.0 | 1.16 ± 3.86 | 0.04 ± 0.20 |
| **IPPO** | 55.35 ± 5.46 | 22.57 ± 6.16 | 100.74 ± 6.65 | 22.40 ± 8.80 | 45.6 ± 16.1 | 922.5 ± 315.8 | 0.04 ± 0.20 | 0.04 ± 0.20 |
| **IPPO-coop** | 56.28 ± 4.60 | 25.27 ± 5.38 | 103.43 ± 7.02 | 23.48 ± 9.05 | 45.2 ± 14.0 | 921.5 ± 315.9 | 0.04 ± 0.20 | 0.00 ± 0.00 |
| **MAPPO** | 62.04 ± 5.19 | 23.24 ± 5.98 | 101.49 ± 7.09 | 26.28 ± 9.45 | 51.6 ± 18.1 | 918.8 ± 315.7 | 0.04 ± 0.20 | 0.04 ± 0.20 |
| **MAPPO+Preempt** | 61.88 ± 6.28 | 11.19 ± 3.00 | 89.65 ± 4.74 | 26.26 ± 10.29 | 51.8 ± 19.2 | 917.4 ± 313.4 | 0.04 ± 0.20 | 0.00 ± 0.00 |

### 2.3 Per-Scenario Breakdown (Previous, Mean ± Std)

#### Scenario: `cars_light`
| Controller | PaxWait (s) | AmbDelay (s) | CorridorTime (s) | AvgQueue | MaxQueue | Throughput | Backlog | Teleports |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Fixed-Time | 85.90 ± 3.74 | 71.91 ± 16.57 | 151.43 ± 19.28 | 14.73 ± 0.36 | 32.6 ± 2.3 | 418.8 ± 6.9 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Actuated | 70.75 ± 2.24 | 64.38 ± 4.80 | 144.78 ± 6.94 | 11.59 ± 0.53 | 30.4 ± 2.9 | 421.6 ± 7.9 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Max-Pressure | 49.63 ± 4.07 | 37.88 ± 6.61 | 118.29 ± 6.41 | 9.27 ± 0.50 | 22.0 ± 2.2 | 422.8 ± 7.6 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| IPPO | 47.38 ± 1.52 | 17.25 ± 3.82 | 98.75 ± 6.28 | 8.69 ± 0.20 | 21.0 ± 1.3 | 423.0 ± 7.9 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| IPPO-coop | 49.86 ± 2.27 | 22.44 ± 5.25 | 104.04 ± 7.17 | 9.43 ± 0.07 | 22.8 ± 2.5 | 422.2 ± 7.5 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| MAPPO | 56.53 ± 3.18 | 19.37 ± 2.98 | 100.95 ± 3.86 | 11.27 ± 0.56 | 26.0 ± 3.3 | 420.2 ± 9.4 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| MAPPO+Preempt | 54.45 ± 3.01 | 9.80 ± 1.71 | 91.48 ± 3.25 | 10.87 ± 0.43 | 25.8 ± 3.0 | 421.6 ± 6.2 | 0.00 ± 0.00 | 0.00 ± 0.00 |

#### Scenario: `mixed`
| Controller | PaxWait (s) | AmbDelay (s) | CorridorTime (s) | AvgQueue | MaxQueue | Throughput | Backlog | Teleports |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Fixed-Time | 92.67 ± 5.21 | 78.28 ± 16.45 | 156.94 ± 19.02 | 29.12 ± 0.99 | 59.6 ± 5.5 | 814.0 ± 27.7 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Actuated | 78.71 ± 3.28 | 67.61 ± 10.11 | 146.48 ± 12.49 | 21.80 ± 0.64 | 54.6 ± 6.2 | 821.4 ± 25.8 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Max-Pressure | 64.84 ± 3.81 | 46.36 ± 7.13 | 125.82 ± 8.10 | 24.03 ± 1.43 | 46.0 ± 3.3 | 817.6 ± 25.3 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| IPPO | 53.71 ± 3.76 | 19.41 ± 2.86 | 98.82 ± 5.25 | 19.37 ± 1.32 | 42.2 ± 4.0 | 821.8 ± 29.3 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| IPPO-coop | 54.27 ± 2.30 | 25.62 ± 2.87 | 104.96 ± 4.97 | 20.05 ± 0.60 | 42.0 ± 3.6 | 821.0 ± 24.2 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| MAPPO | 58.65 ± 1.50 | 22.70 ± 8.96 | 102.17 ± 10.70 | 22.82 ± 0.64 | 45.0 ± 6.0 | 817.4 ± 27.0 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| MAPPO+Preempt | 57.54 ± 1.96 | 9.77 ± 3.84 | 89.08 ± 6.46 | 22.61 ± 0.59 | 47.2 ± 7.1 | 815.4 ± 25.0 | 0.00 ± 0.00 | 0.00 ± 0.00 |

#### Scenario: `rush_asymmetric`
| Controller | PaxWait (s) | AmbDelay (s) | CorridorTime (s) | AvgQueue | MaxQueue | Throughput | Backlog | Teleports |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Fixed-Time | 92.91 ± 3.93 | 75.37 ± 8.05 | 149.93 ± 10.12 | 39.83 ± 1.37 | 75.8 ± 1.7 | 1078.6 ± 18.1 | 0.20 ± 0.40 | 0.00 ± 0.00 |
| Actuated | 78.56 ± 1.27 | 59.55 ± 4.35 | 134.86 ± 6.78 | 30.13 ± 1.07 | 61.2 ± 5.5 | 1089.2 ± 14.3 | 0.20 ± 0.40 | 0.00 ± 0.00 |
| Max-Pressure | 93.68 ± 45.27 | 55.31 ± 19.66 | 130.13 ± 19.51 | 48.53 ± 26.29 | 95.0 ± 62.5 | 1052.0 ± 68.4 | 2.00 ± 3.52 | 0.00 ± 0.00 |
| IPPO | 56.24 ± 1.95 | 21.73 ± 2.07 | 97.11 ± 3.74 | 26.94 ± 0.33 | 55.0 ± 6.3 | 1094.2 ± 13.5 | 0.20 ± 0.40 | 0.00 ± 0.00 |
| IPPO-coop | 57.16 ± 0.73 | 22.15 ± 4.77 | 97.57 ± 7.07 | 27.46 ± 0.69 | 50.6 ± 2.2 | 1091.8 ± 15.1 | 0.20 ± 0.40 | 0.00 ± 0.00 |
| MAPPO | 63.50 ± 2.17 | 23.58 ± 6.10 | 99.22 ± 8.08 | 31.51 ± 0.95 | 62.0 ± 7.0 | 1089.0 ± 14.9 | 0.20 ± 0.40 | 0.00 ± 0.00 |
| MAPPO+Preempt | 62.87 ± 0.70 | 11.19 ± 2.25 | 87.20 ± 4.34 | 31.12 ± 0.71 | 57.2 ± 3.7 | 1090.0 ± 18.0 | 0.20 ± 0.40 | 0.00 ± 0.00 |

#### Scenario: `spillback_stress`
| Controller | PaxWait (s) | AmbDelay (s) | CorridorTime (s) | AvgQueue | MaxQueue | Throughput | Backlog | Teleports |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Fixed-Time | 108.82 ± 14.35 | 81.23 ± 8.13 | 157.76 ± 9.21 | 56.65 ± 7.61 | 101.8 ± 15.1 | 1341.4 ± 31.6 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Actuated | 83.10 ± 2.42 | 67.34 ± 5.21 | 144.49 ± 4.67 | 39.32 ± 1.78 | 77.2 ± 4.7 | 1367.6 ± 40.6 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Max-Pressure | 182.95 ± 48.22 | 115.20 ± 35.75 | 188.02 ± 34.51 | 124.32 ± 40.24 | 335.0 ± 90.3 | 1111.4 ± 82.0 | 3.80 ± 7.11 | 0.20 ± 0.40 |
| IPPO | 62.54 ± 2.28 | 30.25 ± 6.77 | 107.90 ± 7.15 | 35.23 ± 1.51 | 67.4 ± 6.8 | 1375.2 ± 41.8 | 0.00 ± 0.00 | 0.20 ± 0.40 |
| IPPO-coop | 62.35 ± 2.36 | 28.91 ± 4.88 | 106.72 ± 6.52 | 36.82 ± 2.09 | 64.4 ± 6.5 | 1375.6 ± 39.0 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| MAPPO | 68.59 ± 4.50 | 25.03 ± 4.08 | 102.99 ± 5.83 | 39.39 ± 2.54 | 76.2 ± 10.5 | 1372.0 ± 44.8 | 0.00 ± 0.00 | 0.20 ± 0.40 |
| MAPPO+Preempt | 71.06 ± 3.96 | 13.72 ± 3.26 | 91.71 ± 4.58 | 41.89 ± 2.77 | 81.6 ± 11.4 | 1365.2 ± 41.7 | 0.00 ± 0.00 | 0.00 ± 0.00 |

#### Scenario: `ambulance_frequent`
| Controller | PaxWait (s) | AmbDelay (s) | CorridorTime (s) | AvgQueue | MaxQueue | Throughput | Backlog | Teleports |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Fixed-Time | 90.71 ± 3.94 | 74.72 ± 2.55 | 150.16 ± 3.82 | 32.19 ± 1.24 | 60.6 ± 2.4 | 886.6 ± 32.9 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Actuated | 78.51 ± 4.39 | 67.14 ± 2.00 | 142.99 ± 1.60 | 24.84 ± 1.20 | 55.0 ± 3.6 | 894.0 ± 30.1 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Max-Pressure | 67.74 ± 4.01 | 44.94 ± 2.22 | 121.19 ± 3.29 | 25.53 ± 1.72 | 46.8 ± 4.1 | 896.2 ± 31.3 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| IPPO | 56.88 ± 1.72 | 24.20 ± 4.03 | 101.10 ± 4.11 | 21.76 ± 0.79 | 42.6 ± 1.4 | 898.2 ± 35.3 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| IPPO-coop | 57.76 ± 2.00 | 27.22 ± 5.26 | 103.88 ± 5.43 | 23.65 ± 1.20 | 46.0 ± 2.0 | 896.8 ± 34.7 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| MAPPO | 62.96 ± 3.11 | 25.51 ± 3.45 | 102.12 ± 3.71 | 26.40 ± 1.34 | 48.6 ± 2.2 | 895.2 ± 36.6 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| MAPPO+Preempt | 63.47 ± 2.44 | 11.44 ± 1.19 | 88.76 ± 2.35 | 24.80 ± 0.78 | 47.0 ± 2.4 | 894.6 ± 35.8 | 0.00 ± 0.00 | 0.00 ± 0.00 |

### 2.4 Previous Heavy Indian Rush-Hour (`peak`, 35 Runs)
5 seeds (`0..4`), `1800 s`, `4100 veh/hr` (48% two-wheelers, 27% auto-rickshaws, 17% cars, 6% buses, 2% ambulances).

| Controller | PaxWait (s/pax) | AmbDelay (s/amb) | CorridorTime (s) | AvgQueue (veh) | MaxQueue (veh) | Throughput (veh) | Backlog | Teleports |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Fixed-Time** | 112.81 ± 4.80 | 95.19 ± 12.97 | 171.65 ± 15.16 | 82.57 ± 5.52 | 148.4 ± 14.4 | 1793.6 ± 6.7 | 0.20 ± 0.40 | 0.20 ± 0.40 |
| **Actuated** | 84.28 ± 1.65 | 70.77 ± 6.59 | 147.95 ± 8.28 | 55.20 ± 1.82 | 109.8 ± 7.7 | 1843.0 ± 16.7 | 0.20 ± 0.40 | 0.20 ± 0.40 |
| **Max-Pressure** | 278.18 ± 38.65 | 179.74 ± 50.28 | 245.04 ± 52.13 | 266.61 ± 41.69 | 695.2 ± 106.5 | 1230.4 ± 98.5 | 34.80 ± 6.18 | 0.00 ± 0.00 |
| **IPPO** | 70.69 ± 1.19 | 39.76 ± 3.07 | 117.66 ± 5.16 | 53.88 ± 1.66 | 100.8 ± 5.7 | 1848.4 ± 12.8 | 0.20 ± 0.40 | 0.00 ± 0.00 |
| **IPPO-coop** | 68.32 ± 1.92 | 40.74 ± 5.73 | 118.90 ± 8.02 | 53.27 ± 3.33 | 94.0 ± 10.4 | 1849.2 ± 13.7 | 0.20 ± 0.40 | 0.00 ± 0.00 |
| **MAPPO** | 100.31 ± 41.03 | 56.93 ± 31.81 | 133.25 ± 30.29 | 83.99 ± 41.10 | 194.0 ± 142.0 | 1747.0 ± 135.5 | 9.80 ± 19.10 | 0.00 ± 0.00 |
| **MAPPO+Preempt** | 79.85 ± 9.41 | 20.17 ± 5.15 | 97.78 ± 5.17 | 61.69 ± 5.95 | 132.8 ± 47.8 | 1811.8 ± 46.0 | 0.20 ± 0.40 | 0.00 ± 0.00 |

### 2.5 Honest Limits (Previous Run)
- **Overall best passenger wait:** `IPPO` (`55.35 s/pax`); **overall best ambulance delay:** `MAPPO+Preempt` (`11.19 s/amb`).
- **MAPPO vs. IPPO:** MAPPO (`62.04 s` pax wait, `23.24 s` amb delay) lost to IPPO (`55.35 s` pax wait, `22.57 s` amb delay) at the 26,880-step training budget.
- **Per-scenario passenger-wait losses vs. baselines:** `ippo_coop` (`49.86 s`) > `maxpressure` (`49.63 s`) on `cars_light`; `mappo` (`56.53 s`) > `maxpressure` (`49.63 s`) on `cars_light`; `mappo_preempt` (`54.45 s`) > `maxpressure` (`49.63 s`) on `cars_light`.
- **Deadlocked runs flagged (3):**
  - `maxpressure` / `spillback_stress` / `seed 104` (`backlog=1`, `teleports=1`, `throughput=1039`)
  - `ippo` / `spillback_stress` / `seed 102` (`backlog=0`, `teleports=1`, `throughput=1386`)
  - `mappo` / `spillback_stress` / `seed 101` (`backlog=0`, `teleports=1`, `throughput=1291`)
  - Totals across all runs: `backlog=35`, `teleports=3`.
- **Scope limits:** All policies trained with a single RL seed (`seed=0`) on a synthetic 2×3 left-hand grid without pedestrians, roadside parking, or sensor noise.

---

## Part 3 — Complete New Evaluation Report (Curved Road + `keepClear="true"` + Tuned SL2015)

Source outputs: `scratch/new_eval.csv`, `scratch/new_eval_summary.json`, `scratch/new_eval_peak.csv`, `scratch/new_eval_peak_live_preempt.csv`.

### 3.1 Evaluation Protocol
- **Demand split:** Identical unseen test split (`split="test"`), same 5 scenarios, seeds `[100, 101, 102, 103, 104]`, horizon `1800 s`, **identical `.rou.xml` SHA-256 demand hashes** verified against the previous run.
- **Total evaluated runs:** `175` unseen test runs (`elapsed_sec = 156.92 s`) + `40` `peak` runs (`elapsed_sec = 114.3 s`).
- **Deadlocked runs flagged:** **`0`** (zero teleports across all `215` runs).
- **Network / physics changes vs. previous run:** Curved road network with `keepClear="true"` on all connections, `--collision.action warn`, `--time-to-teleport -1`, `--lateral-resolution 0.8`, tuned SL2015 `lcSpeedGain`/`lcSublane`/`lcKeepRight="0"`, and runtime TraCI lateral alignment.

### 3.2 Overall Test Results (New, Mean ± Std, Population Std `pstdev`)

| Controller | PaxWait (s/pax) | AmbDelay (s/amb) | CorridorTime (s) | AvgQueue (veh) | MaxQueue (veh) | Throughput (veh) | Backlog (veh) | Teleports |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Fixed-Time** | 93.44 ± 8.92 | 75.91 ± 12.43 | 152.86 ± 14.43 | 34.39 ± 13.73 | 65.36 ± 21.73 | 908.40 ± 306.88 | 0.04 ± 0.20 | 0.00 ± 0.00 |
| **Actuated** | 77.09 ± 4.31 | 65.50 ± 6.25 | 142.92 ± 8.74 | 25.55 ± 8.98 | 54.76 ± 15.23 | 918.52 ± 315.14 | 0.04 ± 0.20 | 0.00 ± 0.00 |
| **Max-Pressure** | 93.77 ± 61.58 | 63.75 ± 50.40 | 140.31 ± 48.34 | 48.12 ± 52.19 | 109.28 ± 131.33 | 860.12 ± 248.78 | 1.08 ± 3.53 | 0.00 ± 0.00 |
| **IPPO** | 55.77 ± 5.46 | 23.22 ± 5.59 | 101.30 ± 5.97 | 22.57 ± 9.07 | 46.04 ± 15.47 | 922.60 ± 315.41 | 0.04 ± 0.20 | 0.00 ± 0.00 |
| **IPPO-coop** | 55.28 ± 5.04 | 23.92 ± 5.56 | 102.10 ± 7.30 | 23.15 ± 8.94 | 45.16 ± 14.90 | 922.08 ± 315.43 | 0.04 ± 0.20 | 0.00 ± 0.00 |
| **MAPPO** | 61.35 ± 4.56 | 23.65 ± 4.86 | 101.77 ± 6.75 | 26.09 ± 9.46 | 50.64 ± 15.95 | 918.52 ± 315.31 | 0.04 ± 0.20 | 0.00 ± 0.00 |
| **MAPPO+Preempt** | 60.94 ± 5.38 | 10.93 ± 3.09 | 89.43 ± 4.85 | 25.84 ± 9.74 | 50.00 ± 16.09 | 917.16 ± 313.58 | 0.04 ± 0.20 | 0.00 ± 0.00 |

### 3.3 Per-Scenario Breakdown (New, Mean ± Std)

#### Scenario: `cars_light`
| Controller | PaxWait (s) | AmbDelay (s) | CorridorTime (s) | AvgQueue | MaxQueue | Throughput | Backlog | Teleports |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Fixed-Time | 85.50 ± 3.44 | 71.89 ± 16.64 | 151.42 ± 19.34 | 14.76 ± 0.37 | 33.20 ± 2.04 | 418.80 ± 6.85 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Actuated | 70.45 ± 2.48 | 64.19 ± 4.39 | 144.75 ± 6.45 | 11.69 ± 0.29 | 30.00 ± 2.19 | 419.60 ± 5.92 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Max-Pressure | 49.76 ± 2.99 | 37.28 ± 5.83 | 117.81 ± 7.28 | 9.24 ± 0.46 | 20.00 ± 1.26 | 422.40 ± 7.81 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| IPPO | 48.48 ± 1.23 | 16.08 ± 2.86 | 97.40 ± 5.67 | 8.61 ± 0.37 | 22.80 ± 2.79 | 423.80 ± 7.19 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| IPPO-coop | 49.34 ± 1.75 | 22.45 ± 4.61 | 103.84 ± 6.99 | 9.52 ± 0.43 | 23.40 ± 3.01 | 421.40 ± 7.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| MAPPO | 56.28 ± 3.22 | 22.23 ± 1.46 | 103.51 ± 3.89 | 11.31 ± 0.37 | 26.80 ± 2.64 | 420.40 ± 7.39 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| MAPPO+Preempt | 54.52 ± 3.34 | 8.71 ± 1.78 | 90.46 ± 4.50 | 10.82 ± 0.82 | 25.40 ± 5.64 | 420.20 ± 6.68 | 0.00 ± 0.00 | 0.00 ± 0.00 |

#### Scenario: `mixed`
| Controller | PaxWait (s) | AmbDelay (s) | CorridorTime (s) | AvgQueue | MaxQueue | Throughput | Backlog | Teleports |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Fixed-Time | 92.19 ± 4.63 | 78.22 ± 16.34 | 156.90 ± 18.88 | 29.22 ± 0.96 | 59.40 ± 6.37 | 814.60 ± 27.22 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Actuated | 77.29 ± 1.48 | 69.32 ± 8.17 | 148.09 ± 11.17 | 22.17 ± 0.56 | 53.00 ± 4.20 | 821.00 ± 27.62 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Max-Pressure | 64.62 ± 4.28 | 42.32 ± 4.32 | 121.59 ± 3.58 | 23.95 ± 0.97 | 45.40 ± 3.83 | 817.20 ± 24.33 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| IPPO | 52.34 ± 1.37 | 20.33 ± 2.94 | 99.61 ± 4.82 | 18.92 ± 0.69 | 39.60 ± 3.83 | 822.20 ± 25.27 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| IPPO-coop | 51.44 ± 1.11 | 20.39 ± 7.82 | 99.81 ± 10.30 | 19.35 ± 0.58 | 38.40 ± 3.44 | 823.80 ± 28.73 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| MAPPO | 57.47 ± 1.36 | 22.67 ± 4.91 | 101.97 ± 7.20 | 22.56 ± 0.99 | 45.20 ± 2.14 | 818.20 ± 24.50 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| MAPPO+Preempt | 56.54 ± 1.64 | 9.81 ± 2.33 | 89.24 ± 5.09 | 22.37 ± 0.81 | 44.20 ± 1.47 | 818.80 ± 27.79 | 0.00 ± 0.00 | 0.00 ± 0.00 |

#### Scenario: `rush_asymmetric`
| Controller | PaxWait (s) | AmbDelay (s) | CorridorTime (s) | AvgQueue | MaxQueue | Throughput | Backlog | Teleports |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Fixed-Time | 93.54 ± 4.67 | 76.11 ± 10.35 | 150.65 ± 12.58 | 40.16 ± 1.64 | 76.00 ± 2.28 | 1077.60 ± 16.97 | 0.20 ± 0.40 | 0.00 ± 0.00 |
| Actuated | 78.52 ± 1.08 | 60.39 ± 2.81 | 135.06 ± 5.07 | 30.25 ± 0.60 | 60.40 ± 2.15 | 1085.40 ± 13.57 | 0.20 ± 0.40 | 0.00 ± 0.00 |
| Max-Pressure | 94.29 ± 43.20 | 50.24 ± 11.64 | 124.45 ± 12.98 | 47.38 ± 23.95 | 93.00 ± 61.03 | 1054.00 ± 66.76 | 3.00 ± 5.51 | 0.00 ± 0.00 |
| IPPO | 57.39 ± 1.32 | 24.14 ± 1.12 | 99.30 ± 3.47 | 27.22 ± 0.90 | 55.60 ± 5.89 | 1093.80 ± 14.47 | 0.20 ± 0.40 | 0.00 ± 0.00 |
| IPPO-coop | 56.65 ± 1.63 | 22.18 ± 3.87 | 97.57 ± 6.18 | 28.08 ± 0.74 | 54.80 ± 5.38 | 1093.60 ± 12.91 | 0.20 ± 0.40 | 0.00 ± 0.00 |
| MAPPO | 62.50 ± 1.45 | 20.14 ± 5.23 | 95.45 ± 7.50 | 30.78 ± 1.02 | 58.80 ± 3.49 | 1088.40 ± 17.82 | 0.20 ± 0.40 | 0.00 ± 0.00 |
| MAPPO+Preempt | 62.22 ± 1.47 | 10.70 ± 2.98 | 86.71 ± 5.34 | 31.19 ± 0.57 | 59.60 ± 6.41 | 1084.60 ± 17.72 | 0.20 ± 0.40 | 0.00 ± 0.00 |

#### Scenario: `spillback_stress`
| Controller | PaxWait (s) | AmbDelay (s) | CorridorTime (s) | AvgQueue | MaxQueue | Throughput | Backlog | Teleports |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Fixed-Time | 104.86 ± 11.18 | 79.22 ± 8.98 | 155.81 ± 9.78 | 55.53 ± 6.36 | 97.40 ± 8.14 | 1344.20 ± 34.34 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Actuated | 82.21 ± 1.81 | 66.74 ± 7.02 | 144.01 ± 8.92 | 38.73 ± 1.38 | 75.80 ± 5.64 | 1372.40 ± 41.42 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Max-Pressure | 191.48 ± 63.97 | 146.96 ± 61.34 | 219.58 ± 59.63 | 133.86 ± 55.79 | 338.60 ± 118.32 | 1109.00 ± 95.18 | 2.40 ± 4.80 | 0.00 ± 0.00 |
| IPPO | 62.93 ± 2.04 | 29.51 ± 5.36 | 107.41 ± 6.87 | 35.88 ± 1.43 | 67.40 ± 1.20 | 1375.00 ± 42.46 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| IPPO-coop | 62.57 ± 1.82 | 27.79 ± 3.28 | 105.46 ± 5.03 | 36.17 ± 1.81 | 65.20 ± 5.88 | 1372.80 ± 41.13 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| MAPPO | 67.67 ± 1.28 | 25.36 ± 4.28 | 103.20 ± 5.97 | 39.84 ± 1.49 | 73.80 ± 6.31 | 1371.80 ± 43.13 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| MAPPO+Preempt | 68.03 ± 1.09 | 13.58 ± 3.93 | 91.56 ± 5.03 | 39.99 ± 2.02 | 71.80 ± 2.14 | 1367.20 ± 40.17 | 0.00 ± 0.00 | 0.00 ± 0.00 |

#### Scenario: `ambulance_frequent`
| Controller | PaxWait (s) | AmbDelay (s) | CorridorTime (s) | AvgQueue | MaxQueue | Throughput | Backlog | Teleports |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Fixed-Time | 91.13 ± 4.18 | 74.12 ± 2.32 | 149.50 ± 3.63 | 32.30 ± 1.36 | 60.80 ± 3.66 | 886.80 ± 33.10 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Actuated | 77.01 ± 2.75 | 66.88 ± 2.47 | 142.72 ± 4.19 | 24.91 ± 0.77 | 54.60 ± 3.14 | 894.20 ± 31.38 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| Max-Pressure | 68.73 ± 3.65 | 41.95 ± 2.64 | 118.13 ± 3.39 | 26.18 ± 1.23 | 49.40 ± 3.72 | 898.00 ± 29.82 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| IPPO | 57.70 ± 4.17 | 26.03 ± 1.37 | 102.79 ± 1.43 | 22.24 ± 0.94 | 44.80 ± 2.71 | 898.20 ± 35.32 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| IPPO-coop | 56.42 ± 3.20 | 26.80 ± 2.29 | 103.81 ± 2.18 | 22.64 ± 1.02 | 44.00 ± 3.16 | 898.80 ± 36.12 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| MAPPO | 62.84 ± 1.95 | 27.87 ± 3.21 | 104.72 ± 3.90 | 25.94 ± 1.15 | 48.60 ± 1.85 | 893.80 ± 33.84 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| MAPPO+Preempt | 63.37 ± 3.06 | 11.87 ± 0.76 | 89.15 ± 2.10 | 24.82 ± 1.29 | 49.00 ± 2.83 | 895.00 ± 34.89 | 0.00 ± 0.00 | 0.00 ± 0.00 |

### 3.4 New Heavy Indian Rush-Hour (`peak`, 35 + 5 Runs)
40 runs completed in `114.3 s` (`5` seeds `0..4`, `1800 s`).

| Controller | PaxWait (s/pax) | AmbDelay (s/amb) | CorridorTime (s) | AvgQueue (veh) | MaxQueue (veh) | Throughput (veh) | Backlog | Teleports |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Fixed-Time** | 106.94 ± 3.08 | 89.95 ± 12.33 | 166.66 ± 14.66 | 78.34 ± 3.25 | 141.40 ± 10.52 | 1804.80 ± 6.31 | 0.20 ± 0.40 | 0.00 ± 0.00 |
| **Actuated** | 84.23 ± 1.37 | 67.23 ± 4.31 | 144.78 ± 5.97 | 55.49 ± 0.97 | 101.40 ± 9.97 | 1843.80 ± 16.92 | 0.20 ± 0.40 | 0.00 ± 0.00 |
| **Max-Pressure** | 248.38 ± 20.83 | 174.49 ± 51.14 | 241.36 ± 51.80 | 238.95 ± 21.42 | 630.60 ± 58.51 | 1297.40 ± 52.96 | 28.00 ± 13.61 | 0.00 ± 0.00 |
| **IPPO** | 66.50 ± 2.16 | 36.04 ± 4.08 | 114.02 ± 6.90 | 49.88 ± 1.36 | 89.00 ± 6.96 | 1854.60 ± 19.38 | 0.20 ± 0.40 | 0.00 ± 0.00 |
| **IPPO-coop** | 68.32 ± 2.70 | 36.68 ± 5.84 | 114.71 ± 8.05 | 52.54 ± 1.69 | 93.40 ± 5.50 | 1845.80 ± 13.73 | 0.20 ± 0.40 | 0.00 ± 0.00 |
| **MAPPO** | 74.24 ± 2.97 | 35.91 ± 6.70 | 113.92 ± 9.08 | 58.15 ± 2.10 | 104.80 ± 5.38 | 1838.80 ± 6.97 | 0.20 ± 0.40 | 0.00 ± 0.00 |
| **MAPPO+Preempt** | 73.83 ± 2.56 | 17.04 ± 2.89 | 95.31 ± 5.22 | 57.35 ± 2.63 | 108.00 ± 7.18 | 1846.00 ± 11.66 | 0.20 ± 0.40 | 0.00 ± 0.00 |
| **MAPPO+Preempt (LiveEngine)** | 74.70 ± 2.44 | 22.70 ± 5.24 | 100.91 ± 7.87 | 59.14 ± 4.01 | 107.60 ± 11.59 | 1831.40 ± 27.13 | 0.20 ± 0.40 | 0.00 ± 0.00 |

### 3.5 Honest Limits & Trade-Offs (New Run)
- **Overall best passenger wait (175-run test):** `IPPO-coop` (`55.28 s/pax`), narrowly ahead of `IPPO` (`55.77 s/pax`).
- **Overall best passenger wait (`peak`):** `IPPO` (`66.50 s/pax`).
- **Overall best ambulance delay:** `MAPPO+Preempt` (`10.93 s/amb` test; `17.04 s/amb` peak).
- **Live bounded preemption trade-off:** `MAPPO+Preempt (LiveEngine)` adds stall-escape watchdogs, max-hold caps, cooldowns, and downstream spillback guards (`backend/preemption.py`), trading `+5.66 s` of peak `AmbDelay` (`17.04 → 22.70 s`) for zero phase-lock risk.
- **Per-scenario passenger-wait loss vs. `Max-Pressure`:** On `cars_light`, `mappo` (`56.28 s`) and `mappo_preempt` (`54.52 s`) remain above `maxpressure` (`49.76 s`).
- **Deadlocks & teleports:** `0` across all `215` runs (`175` test + `40` peak).

---

## Part 4 — Guardrail & Working-Tree Audit

### Protected Paths (`marl/`, `checkpoints/`, `baselines/`, `scripts/train.py`)
`git diff --stat -- marl/ checkpoints/ baselines/ scripts/train.py` returned **empty (0 files modified)**.

### Modified Tracked Files (`git diff --stat`)
```text
docs/ASSETS.md                          |  12 +
frontend/src/main.ts                    | 280 +++++++++--
frontend/src/scene/city.ts              |  63 ++-
frontend/src/scene/cityProps.ts         | 858 ++++++++++++++------------------
frontend/src/scene/glbUtils.ts          |  18 +-
frontend/src/scene/vehicles.ts          |  81 ++-
frontend/src/style.css                  |  16 +
scripts/build_network.py                |  73 ++-
scripts/make_demand.py                  |  13 +-
sumo_net/demand/peak/peak_seed0.rou.xml |  10 +-
sumo_net/demand/peak/peak_seed1.rou.xml |  10 +-
sumo_net/demand/peak/peak_seed2.rou.xml |  10 +-
sumo_net/demand/peak/peak_seed3.rou.xml |  10 +-
sumo_net/demand/peak/peak_seed4.rou.xml |  10 +-
sumo_net/vtypes.add.xml                 |  10 +-
15 files changed, 864 insertions(+), 610 deletions(-)
```

### Raw Data Files (Repo `results/` Not Yet Overwritten)
- Previous snapshots:
  - `scratch/prev_eval/eval.csv`
  - `scratch/prev_eval/eval_peak.csv`
  - `scratch/prev_eval/eval_summary.json`
  - `scratch/prev_eval/report.md`
  - `scratch/prev_eval/peak_report.md`
- New evaluation outputs:
  - `scratch/new_eval.csv`
  - `scratch/new_eval_summary.json`
  - `scratch/new_eval_peak.csv`
  - `scratch/new_eval_peak_live_preempt.csv`
