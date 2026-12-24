# Phase 2 compared with Phase 1

360 matched SUMO runs. Each cell shows Phase 1 → Phase 2. Lower times are better. Wait measures time below 0.1 m/s plus pending time. Delay measures fractional speed loss plus pending time. Means weight episodes equally. Completion is pooled. Timeouts are maximum-hold releases.

The original 107 inputs are augmented with four approach blocks of 22 values. Each block contains 12 lateral footprint cells, four fleet fractions, near-line motorcycle count, stopped bus width load, slow queue tail, queued PCUs and two clearance predictions. Global state has 1,184 values.

The ridge model predicts time for the current slow cohort within 25 m to leave the incoming approach, separately for through/left and right turns. Labels come from 20-second green holds and are capped at 20 seconds. Newly arriving vehicles are excluded.

Fitted on 5312 cohorts from seeds 0–3. On 2642 cohorts from validation seeds 4–5 the mean absolute error was 0.479 s vs 0.523 s for count, tail distance and movement alone. P95 absolute error was 1.44 s.

All policies started fresh at seed 0. The README training budget, actions, rewards, curriculum and passenger-delay checkpoint criterion were retained. Validation chose these checkpoints before evaluation.

- ippo selected step 24576 of 26880, validation passenger delay 45.91 s
- ippo_coop selected step 26880 of 26880, validation passenger delay 48.04 s
- mappo selected step 21888 of 26880, validation passenger delay 48.67 s

Intervals in paired.csv are 95% bootstrap percentiles for Phase 2 minus Phase 1, resampling matched seeds within each scenario 10,000 times. They omit training variation. The five peak seeds were already used in Phase 1. Standard and peak trips are censored at 1800 s. Multi-ambulance runs allow 300 s clearance after 300 s demand.

## multi_amb · 30 cases

| Policy | Priority | Passenger wait (s) | Passenger delay (s) | Ambulance delay (s) | Amb arrivals | Timeouts |
|---|---|---:|---:|---:|---:|---:|
| ippo | off | 23.64 → 22.24 | 55.01 → 54.12 | 16.81 → 17.27 | 235 → 235 of 235 | 0 → 0 |
| ippo | on | 24.65 → 23.18 | 56.12 → 54.85 | 7.73 → 8.18 | 235 → 235 of 235 | 0 → 0 |
| ippo_coop | off | 22.56 → 24.46 | 53.48 → 56.00 | 16.05 → 18.97 | 235 → 235 of 235 | 0 → 0 |
| ippo_coop | on | 23.93 → 26.48 | 55.11 → 58.44 | 7.50 → 8.22 | 235 → 235 of 235 | 0 → 0 |
| mappo | off | 26.21 → 25.84 | 57.82 → 57.66 | 14.17 → 19.70 | 235 → 235 of 235 | 0 → 0 |
| mappo | on | 27.51 → 27.91 | 59.34 → 59.77 | 7.48 → 8.03 | 235 → 235 of 235 | 0 → 0 |

## test · 25 cases

| Policy | Priority | Passenger wait (s) | Passenger delay (s) | Ambulance delay (s) | Amb arrivals | Timeouts |
|---|---|---:|---:|---:|---:|---:|
| ippo | off | 26.05 → 22.01 | 55.47 → 49.94 | 23.49 → 20.50 | 824 → 824 of 866 | 0 → 0 |
| ippo | on | 26.30 → 22.97 | 55.59 → 50.88 | 8.41 → 8.25 | 832 → 832 of 866 | 0 → 2 |
| ippo_coop | off | 26.30 → 24.57 | 55.21 → 53.17 | 24.02 → 21.33 | 822 → 823 of 866 | 0 → 0 |
| ippo_coop | on | 26.34 → 25.97 | 55.28 → 54.62 | 8.49 → 8.40 | 830 → 830 of 866 | 8 → 3 |
| mappo | off | 31.87 → 26.65 | 61.43 → 55.85 | 24.01 → 23.50 | 822 → 825 of 866 | 0 → 0 |
| mappo | on | 30.72 → 27.32 | 60.35 → 56.73 | 8.20 → 8.81 | 833 → 832 of 866 | 3 → 1 |

## peak_test · 5 cases

| Policy | Priority | Passenger wait (s) | Passenger delay (s) | Ambulance delay (s) | Amb arrivals | Timeouts |
|---|---|---:|---:|---:|---:|---:|
| ippo | off | 36.91 → 34.13 | 71.14 → 68.16 | 35.61 → 30.02 | 204 → 204 of 225 | 0 → 0 |
| ippo | on | 38.27 → 37.59 | 72.51 → 71.81 | 11.65 → 11.60 | 206 → 206 of 225 | 1 → 1 |
| ippo_coop | off | 37.12 → 34.42 | 70.55 → 68.57 | 34.81 → 31.66 | 205 → 202 of 225 | 0 → 0 |
| ippo_coop | on | 36.73 → 37.11 | 70.27 → 71.23 | 9.40 → 10.64 | 208 → 207 of 225 | 2 → 2 |
| mappo | off | 49.30 → 44.53 | 83.69 → 80.12 | 32.77 → 37.56 | 204 → 202 of 225 | 0 → 0 |
| mappo | on | 42.02 → 44.72 | 76.10 → 79.97 | 11.25 → 12.18 | 207 → 208 of 225 | 0 → 1 |

## Events across matched policies

- conflict_green_events 0 → 0
- teleports 0 → 0
- deadlock_events 0 → 0
- invalid_route_events 0 → 0
- invalid_phase_requests 0 → 0
- preemption_timeout_events 14 → 10

## SHA-256 at report generation

- checkpoints/phase2/ippo_best.pt 70752c54103f2a7bc50670560ae0d38372aa24a86d4cd04aae087560295d255a
- checkpoints/phase2/ippo_coop_best.pt 871e2b29cf23e2e98f8ae6d7b84b840f5efeb8fe1fad7ad8c4fe87f1a4ee61fc
- checkpoints/phase2/mappo_best.pt fe80c207432199cd9169abedd824cd26ddc77c34b331efe78217962e7097d8ec
- checkpoints/phase2/clearance.json 93ccba1ffba158b8a74d11015b61d9f43472bbef3f78b9313bad05a1718b0d13
- results/phase1/runs.csv 7b287213b74a08f62dbce8787af7eccaf9115e363fa3ed5210d3c62be25120c6
- results/phase2/runs.csv 8407235fdf989cb56b31d054723500f5d2c52c5a06acaa249b7e64b4da276204
- sumo_net/grid_2x3.net.xml 6326f7da795b8cc624bcd996d8cebc3c5f1d7ed0c348edb3d6d0a23f113ff39b
