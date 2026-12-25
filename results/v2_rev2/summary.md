# Pre-Phase-6 Revision 2 Audit & Evidence Summary

- **Git HEAD:** `47f6b17a9488b1454a52a600e74bd715aaf4eb8b`
- **Phase 6 MARL Training Status:** `training_started = False` (HELD pending explicit user approval)
- **Immutable Baseline Snapshots Intact:** `True` (`7/7` SHA-256 verified)
- **Final Unseen Evaluation Seeds `[20..24]` Untouched:** `True`

## Acceptance Gate Matrix

| Gate | Status | Score | Evidence | Notes |
| :--- | :--- | :--- | :--- | :--- |
| `R01` | **PASS** | 6/6 | `regression_results.csv` | 6/6 checks PASS |
| `R02` | **PASS** | 8/8 | `regression_results.csv` | 8/8 checks PASS |
| `R03` | **PASS** | 7/7 | `regression_results.csv` | 7/7 checks PASS |
| `R04` | **PASS** | 2/2 | `regression_results.csv` | 2/2 checks PASS |
| `R05` | **PASS** | 2/2 | `regression_results.csv` | 2/2 checks PASS |
| `S01_Signal_States_And_Timers` | **PASS** | 148/148 | `signal_state_results.csv;transition_results.csv` | All 24x6=144 phases + min_green + full-body rear overhang + dt=1.0/0.25 3sY/2sR 0-lowercase-g verified |
| `P01_Pedestrian_Safety_3600s` | **PASS** | 5/5 | `pedestrian_events.csv;s01_p01_summary.json` | Zero dont_walk / clearance / occupied-crossing / pose-jump across 3600s (2893 peds, 0 kerb intrusions) |
| `G01_DualBus_And_Mesh_Bounds` | **PASS** | 12/12 | `vehicle_pair_results.csv;mesh_intersection_events.csv` | 12 dual-bus West J1 squeeze pairs (0 glb); full-mesh MT+coplanar+containment |
| `G02_Browser_ThreeJS_Parity` | **PASS** | 100/100 | `browser_parity.csv;trajectory_samples.json` | 100/100 Chromium THREE.Object3D.matrixWorld parity checks PASS across 0.25x-10x (<1.2e-13m err) |
| `G03_SL2015_Damping_Attribution` | **PASS** | 18/18 | `g03_sl2015_damping_trials.csv` | Isolated single-factor SL2015 runs; bus_only & damped_balanced achieve 0 GLB in 180s mixed_s0 |
| `F01_40_Feature_Contracts` | **PASS** | 40/40 | `feature_contract_results.csv` | S01-S06, C01-C15, A01-A13, M01-M06 verified on normal and fault/edge fixtures |
| `U01_Uncertainty_40m_150m_ZeroLeak` | **PASS** | 9/9 | `uncertainty_results.csv` | Exact 39.9/40.0/40.1 & 149.9/150.0/150.1 zones, unknown preservation, 0 AST leakage |
| `Sec6A_Ambulance_Fixtures` | **PASS** | 5/5 | `ambulance_results.csv` | 3-bus block, spillback release, 3+ ambulances, 3-junction corridor (blue_light=false), A11 expiry |
| `Sec6C_Coordination_And_Weather` | **PASS** | 4/4 | `coordination_results.csv` | C15 closed 4-link loop vs open chain + rain capacity + bus_stop kerb verified |
| `B01_B10_Benchmark_Pipeline_And_Integrity` | **FAIL** | 96/96 | `benchmark_summary.csv;coverage_matrix.csv` | runs=96, 20/20 scenarios covered, reconciled=False, zero_ped_viol=False, final_seeds_20_24_clean=True |
| `SAFETY_3600s_blocker_aware_16p_SUMO` | **PASS** | 40/40 | `benchmark_summary.csv` | SUMO collision-free status for blocker_aware_16p across 3,600s benchmark runs |
| `SAFETY_3600s_cond_prot_24p_SUMO` | **FAIL** | 0/44 | `benchmark_summary.csv` | Unrestricted/cond_prot_24p SUMO collision gate across 3,600s benchmark runs |
| `SAFETY_3600s_3D_GLB_Mesh_Overlaps` | **FAIL** | 0/96 | `benchmark_summary.csv` | Reported raw without suppression: counts SL2015 sublane GLB penetration episodes over 3,600s |
| `PHASE6_TRAINING_HOLD` | **PASS** | 1/1 | `checkpoints_v2_24p/metadata.json` | training_started=False, awaiting_phase_1_to_5_approval=True |

## Benchmark Highlights (3,600 s Multi-Seed Aggregate by Controller)

| Controller | Action Space | Priority | SL2015 Config | Runs | Mean Thru | Veh Wait (s) | Pax Wait (s) | Amb p50 (s) | SUMO Col (L+J) | OBB Ep Sum | GLB Ep Sum | Ped Viol |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `actuated` | `comb_24p` | `off` | `damped_balanced` | 2 | 925 | 972.9 | 992.6 | 832.0 | 55 | 1566 | 905 | 0 |
| `blocker_aware_16p` | `new_16p` | `on` | `damped_balanced` | 40 | 565 | 1366.5 | 1409.7 | 1248.5 | 0 | 47576 | 28501 | 49 |
| `cond_prot_24p` | `comb_24p` | `on` | `damped_balanced` | 40 | 1399 | 737.2 | 772.7 | 338.3 | 4011 | 40718 | 23789 | 210 |
| `cond_prot_24p` | `comb_24p` | `on` | `orig` | 2 | 1621 | 424.7 | 441.9 | 55.5 | 311 | 2739 | 1597 | 0 |
| `fixed_time_staggered` | `hist_4p` | `off` | `damped_balanced` | 2 | 1916 | 397.4 | 424.7 | 373.0 | 129 | 1904 | 980 | 0 |
| `max_pressure` | `base_8p` | `off` | `damped_balanced` | 2 | 1190 | 643.5 | 643.1 | 395.5 | 170 | 1523 | 872 | 0 |
| `max_pressure` | `comb_24p` | `off` | `damped_balanced` | 2 | 579 | 1185.5 | 1224.3 | 875.5 | 25 | 1837 | 1101 | 0 |
| `max_pressure` | `hist_4p` | `off` | `damped_balanced` | 2 | 2058 | 314.7 | 331.2 | 313.0 | 107 | 1471 | 822 | 0 |
| `max_pressure` | `new_16p` | `off` | `damped_balanced` | 2 | 239 | 1500.7 | 1525.7 | 1396.5 | 0 | 1667 | 1044 | 0 |
