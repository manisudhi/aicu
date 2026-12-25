# PRE-TRAINING READINESS & QUALIFICATION AUDIT (`v2_rev3`)

**Release Verdict:** **HOLD PENDING OWNER PHASE-6 APPROVAL (`training_started = false`)** — Proposed 24-action (`F03`-protected) environment, 40-feature non-leaking observer, CUDA geometry/MARL verification, zero-tolerance accounting, and 20-scenario `3,600 s` multi-seed baseline benchmarks are verified and complete in `results/v2_rev3/` (`0` optimizer steps taken; all legacy artifacts preserved).

---

## 1. Per-Gate Readiness Status

| Gate | Description | Result | Measured Evidence | Artifact |
|---|---|---|---|---|
| **F01** | Mode / Mask Transition Sync | **PASS** | `set_action_mode()` updates `allowed_phases` & triggers `YELLOW -> ALL_RED` if current/target becomes invalid | [v2_traffic_env.py](file:///E:/Smart_Traffic_india/env/v2_traffic_env.py) |
| **F02** | Shared Preemption Authorization | **PASS** | Unified `compute_authorized_emergency_requests()` shared by `blocker_16p` & `cond_24p`; false stall bug fixed (`speed > 2.2 m/s`) | [v2_baselines.py](file:///E:/Smart_Traffic_india/env/v2_baselines.py) |
| **F03** | Safe Legacy Quarantine & Recheck | **PASS** | `P00/P01/P02/P03 = 0` exposures (`555,684` denials each); `P04..P07` gated (`437..620` safe exposures vs `500k–527k` denials); `P08..P23` active (`2,811..36,706`); `forced_all_red_holds = 0` | [action_exposure_denial.csv](file:///E:/Smart_Traffic_india/results/v2_rev3/action_exposure_denial.csv) |
| **F04** | World State & 40-Feature Audit | **PASS** | 6/6 unit fixtures PASS (`A05` 3-bus contiguous refuge `1.05 m`, `C09` `10->9 dep=3 => inflow=2`, `C12` `6.5 s`, `A12` red=`0.0 s`, `M06` `4` unusual classes / `0` ped, `40/40` feature contracts & `9/9` uncertainty bounds) | [f04_world_state_audit.json](file:///E:/Smart_Traffic_india/results/v2_rev3/f04_world_state_audit.json), [feature_traceability_40.csv](file:///E:/Smart_Traffic_india/results/v2_rev3/feature_traceability_40.csv) |
| **F05** | Pedestrian Protection | **CONDITIONAL PASS** | Standalone `10/10` full `3,600 s` `F05` runs + `5/5` `P01` runs (`ped_market_3600s` `2,893` peds) = **`0/0/0/0/0`**. In `98`-run benchmark, `96/98` = `0/0/0/0/0`; **`ped_school s0` (2/98 runs)** logged `blocker_16p=(0,5,0)` and `cond_24p=(1,6,0)` (`0` vehicle-in-crossing, `0` pose jumps) | [f05_fixed5_traces.json](file:///E:/Smart_Traffic_india/results/v2_rev3/f05_fixed5_traces.json), [s01_p01_summary.json](file:///E:/Smart_Traffic_india/results/v2_rev3/s01_p01_summary.json) |
| **F06** | SL2015 Physics Profile Audit | **PASS** | `orig`, `bus_only`, and `damped_balanced` compared across 15 identical `300 s`/`3,600 s` runs; **`damped_balanced`** frozen (`sumo=(0,0)` on 15/15, `-47%` `mixed` GLB duration vs `orig`) | [f06_physics_profile_comparison.csv](file:///E:/Smart_Traffic_india/results/v2_rev3/f06_physics_profile_comparison.csv) |
| **F07** | Zero-Tolerance Reconciliation | **PASS** | **`98/98`** `3,600 s` runs exact `0`-delta (`reconciliation_delta_veh == 0`, `reconciliation_delta_amb == 0`); raw collision, episode, exposure CSVs + `git_head` (`21f230c...`) recorded | [phase4_benchmark_rev3.json](file:///E:/Smart_Traffic_india/results/v2_rev3/phase4_benchmark_rev3.json) |
| **R01–R05 & S01** | Regressions, Signal & Timer Parity | **PASS** | `R01–R05`: `25/25 PASS`; 3-bus live SUMO fixture PASS (`margin=-0.549 m, blk=3`); `S01`: `146/146` + `dt=1.0/0.25 s` timer parity PASS (`3.0 s` yellow, `2.0 s` all-red, `0` lowercase `'g'`) | [regression_results.csv](file:///E:/Smart_Traffic_india/results/v2_rev3/regression_results.csv), [signal_state_results.csv](file:///E:/Smart_Traffic_india/results/v2_rev3/signal_state_results.csv) |
| **GPU Geo & MARL** | CUDA Geometry Parity & Dry Verify | **PASS** | Geometry `parity_exact=true` across 8 synthetic tests, `180` `dt=1.0 s` & `240` `dt=0.25 s` frames + `0.25x..10x` playback; MARL net `1,629,849` params, `40/40` alive features, `0` optimizer steps | [gpu_geometry_parity.json](file:///E:/Smart_Traffic_india/results/v2_rev3/gpu_geometry_parity.json), [v2_marl_dry_verify.json](file:///E:/Smart_Traffic_india/results/v2_rev3/v2_marl_dry_verify.json) |

---

## 2. Hardware, GPU/CPU Parity & Zero-Learning Dry-Verification

- **GPU Device:** `NVIDIA GeForce RTX 4070 Laptop GPU` (`8,187.5 MiB` total VRAM), PyTorch `2.14.1+cu126`, CUDA `12.6`.
- **CUDA Geometry Verifier (`scripts/gpu_geometry_v2.py`):**
  - Peak VRAM: `104.15 MiB`. Throughput (`amb_bus_blocked s15`, 180 frames with both CPU float64 parity check & GPU MT narrow-phase): `1.5383 s` (`117.01 FPS`) GPU vs `1.2154 s` (`148.10 FPS`) CPU; per-frame launch + dual parity check accounts for overhead on single frames.
  - Exact parity (`cpu == gpu`): `8/8` synthetic edge cases (`1.05/0.20/0.05/0.01/-0.02/-0.25 m`, nested containment, ped-veh boundary), `180` live `dt=1.0 s` frames (`OBB=120, GLB=46, ped_veh=6`), `240` `dt=0.25 s` frames (`OBB=0, GLB=0`), and `0.25x/1.0x/2.0x/5.0x/10.0x` Three.js interpolation (`parity=true`, `0` OBB/GLB on tested windows).
- **V2 Cooperative MARL Model (`marl/v2_obs_pack.py`, `marl/v2_network_model.py`, `marl/v2_trainer.py`, `scripts/verify_v2_marl_gpu.py`):**
  - Architecture: Structured per-movement (`12×66`) + crossing (`4×15`) + junction/network (`14`) + multi-ambulance slots (`4×56`) encoder -> `obs_dim = 1,090` / junction (`global_state_dim = 6,540`) -> 4-head `GAT` over `2×3` adjacency -> `GRU(256)` actor & centralized `GRU(256)` + `PopArt` critic -> `24` masked actions (`1,629,849` parameters).
  - **CPU vs `cuda:0` parity:** `max_logit_diff = 3e-8`, `max_val_diff = 7e-8`, `serialization_roundtrip_diff = 0.0` (in-memory `BytesIO`, no weights written).
  - **Batch inference on `cuda:0` (`18.66 MiB` peak VRAM):** `B=1: 3.657 ms (273.5 dec/s)`, `B=8: 2.560 ms (3,124.7 dec/s)`, `B=32: 3.046 ms (10,505.6 dec/s)`.
  - **Invariants verified (`0` optimizer steps):** `gru_state_delta = 0.027628`, `gat_neighbor_j1_delta = 0.00283`, `masked_action_max_prob = 0.0`, **`alive_features_count = 40/40`**, bounded rewards (`clean = 0.0 > collision = -2.6667 > ped_violation = -3.3333`).

---

## 3. Action Exposure & Denial Matrix (`cond_prot_24p`, `action_exposure_denial.csv`)

| Phase Group | Total Exposures | Dominant Mask / Denial Mechanism |
|---|---|---|
| `P00–P01` (`EW/NS_through_left`) | `0` | `ineligible_opposing_mixed_weave = 555,684` each (+ `241,259` ped lock) |
| `P02–P03` (`EW/NS_protected_right`) | `0` | `quarantined_internal_foes_minor_g = 555,684` each (+ `241,259` ped lock) |
| `P04–P07` (`N/E/S/W_all`) | `437 – 620` each | Gated only to pure single-direction near approaches; `quarantined_mixed_arm_cross_sweep = 500,124 – 527,154` |
| `P08–P11` (Excl. Right) | `6,619 – 12,714` each | Actively exposed across all junctions & scenarios |
| `P12–P15` (Excl. Straight) | `2,811 – 6,993` each | Actively exposed across all junctions & scenarios |
| `P16–P19` (Excl. Left) | `4,713 – 12,908` each | Actively exposed across all junctions & scenarios |
| `P20–P23` (Paired S / L) | `10,188 – 36,706` each | Primary high-efficiency safe pairs (`P20=36,706`, `P21=30,128`) |

---

## 4. Controlled `3,600 s` Benchmark Results (`damped_balanced`, `results/v2_rev3/`)

### 4a. Action-Space & Controller Comparison (`mixed` `s0` & `s1`, `dt = 1.0 s`)

| Controller | Action Mode | Priority | Seed | Thru / Admit | Pax Wait (s) | Amb Med (s) | Amb P95 (s) | Amb Unfin | GLB Ep (Dur s) | SUMO `(L,J)` |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `fixed_time_staggered` | `hist_4p` | `off` | 0 / 1 | `3/2170` / `2/2161` | `1909.9` / `1920.7` | `2069.0` / `1704.0` | `3492.0` / `3446.0` | `41` / `48` | `750(263058s)` / `400(241593s)` | `(0,0)` / `(0,0)` |
| `actuated` | `comb_24p` | `off` | 0 / 1 | `178/2372` / `143/2335` | `1592.2` / `1576.7` | `1765.0` / `1222.0` | `3299.0` / `3303.0` | `42` / `49` | `441(188859s)` / `456(155717s)` | `(0,0)` / `(0,0)` |
| `max_pressure` | `hist_4p` / `base_8p` | `off` | 0 / 1 | `3/2170` / `2/2161` | `1909.9` / `1920.7` | `2069.0` / `1704.0` | `3492.0` / `3446.0` | `41` / `48` | `750(263058s)` / `400(241593s)` | `(0,0)` / `(0,0)` |
| `max_pressure` | `new_16p` | `off` | 0 / 1 | `127/2356` / `121/2329` | `1638.1` / `1658.3` | `1758.0` / `1228.0` | `3294.0` / `3248.0` | `42` / `48` | `502(207650s)` / `705(207721s)` | `(0,0)` / `(0,0)` |
| `max_pressure` | `comb_24p` | `off` | 0 / 1 | `102/2351` / `133/2286` | `1688.5` / `1656.7` | `1765.0` / `1536.0` | `3298.0` / `3445.0` | `42` / `50` | `421(136294s)` / `474(152263s)` | `(0,0)` / `(0,0)` |
| `blocker_aware_16p` | `new_16p` | `off` | 0 / 1 | `1052/2395` / `968/2336` | `822.6` / `859.1` | `594.0` / `538.0` | `2426.0` / `1690.0` | `27` / `29` | `547(76903s)` / `565(54412s)` | `(0,0)` / `(0,0)` |
| `blocker_aware_16p` | `new_16p` | `on` | 0 / 1 | `1148/2395` / `1246/2336` | `835.1` / `628.5` | `639.0` / `258.0` | `1762.0` / `1478.0` | `24` / `25` | `582(51686s)` / `583(44674s)` | `(0,0)` / `(0,0)` |
| `cond_prot_24p` | `comb_24p` | `off` | 0 / 1 | `918/2395` / `986/2336` | `924.9` / `888.8` | `705.0` / `529.0` | `2505.0` / `1688.0` | `29` / `30` | `497(108991s)` / `684(76352s)` | `(0,0)` / `(0,0)` |
| `cond_prot_24p` | `comb_24p` | `on` | 0 / 1 | `1209/2395` / `1035/2336` | `748.1` / `760.2` | `294.0` / `203.0` | `2118.0` / `1531.0` | `25` / `27` | `466(29140s)` / `524(61143s)` | `(0,0)` / `(0,0)` |

*Note on `hist_4p` / `base_8p`:* Under `F03 protect_unsafe_legacy=True`, all 4–8 legacy phases (`P00–P07`) are quarantined when mixed multi-direction traffic occupies the 10.5 m approach strip, explaining their `thru = 2–3` stagnation vs `blocker_aware_16p` (`968–1,246`) and `cond_prot_24p` (`918–1,209`).

### 4b. Timestep Sensitivity (`dt = 0.25 s`, `cond_prot_24p`) & Cross-Scenario Aggregates (`98` runs, `20/20` scenarios covered)

- `mixed s0 (dt=0.25 s)`: `thru=1,276/2,395`, `paxW=729.7 s`, `amb50=273.8 s`, `sumo=(0,0)`, `glb=605(53,275.25 s)`, `ped=(0,0,0)`.
- `amb_bus_blocked s15 (dt=0.25 s)`: `thru=818/2,848`, `paxW=1,258.8 s`, `amb50=1,136.0 s`, `sumo=(0,0)`, `glb=991(117,549.25 s)`, `ped=(0,0,0)`.
- **Global benchmark totals (`98` × `3,600 s` = `352,800` sim-seconds):** `reconciled = 98/98 (0-tolerance)`, `teleports = 0`, `veh_pose_jumps = 0`, `yellow_or_allred_g_violations = 0`, `sumo_lane_gap_collisions = 0`, `sumo_junction_collisions = 2` (`1` episode in `ambulance_frequent s0`), `ped_safety_nonzero = 2/98` (`ped_school s0` only). Unseen held-out seeds `[20..24]` remain strictly absent from disk (`0` files).

---

## 5. Frozen Physics & Eligibility Mask Selection (`F06` & `F03`)

- **Frozen SL2015 Physics Profile:** **`damped_balanced`** (`sumo_net/v2/vtypes_v2_damped.add.xml`, SHA-256 `6064052C7B146C0E72A8800AF387528AA130BBD4ED5F68A13853C872B8037A57`), chosen over `orig` (`3347D4CE...`) and `bus_only` (`7606FE60...`) because it cut 3D GLB mesh intersection duration `-47%` on `mixed 3600s` (`29,140 s` vs `55,123 s`) and eliminated OBB/GLB overlaps on `mixed_blocker_acceptance` (`0/0` vs `orig` `2/2`), while preserving mixed lateral spread (`2W lat std = 3.00–3.10 m`). Tradeoff documented honestly: `bus_only` achieved higher raw congested throughput (`1,477` vs `1,209` on `mixed s0`) at higher GLB overlap (`53,238 s` / `759` eps).
- **Frozen `F03` Mask Policy (`protect_unsafe_legacy=True`):** Hard-mask `P00–P03`; gate `P04–P07` strictly to single compatible approach direction; pre-release `ALL_RED -> GREEN` re-checks `feasible_phases(..., ignore_min_green=True)` AND active pedestrian locks.

---

## 6. Residual Risks & Mitigations Before / During Phase 6

1. **SL2015 Rotated-Corner 3D Mesh Overlaps (Channels 3 & 4):** Even with `sumo=(0,0)`, sublane lane-change yaw angles (`11°–25°`) on dense queued vehicles cause rotated 3D mesh intersections (`466–1,089` eps across 3,600 s). *Mitigation:* V2 training reward explicitly penalizes every 3D/SUMO collision event (`-8.0`), reducing unnecessary switching turbulence; keep GLB OBB/MT monitoring enabled during validation.
2. **`ambulance_frequent s0` 2W Junction Touch (`2` ticks):** `1` two-wheeler pair touched at `:J4_7_0` across `352,800` sim-seconds. *Mitigation:* Track and reject checkpoints with worsening SUMO junction collision rates during validation gates.
3. **`ped_school s0` Minor Curb Entries (`2/98` runs):** `blocker_16p` (`0/5/0`) and `cond_24p` (`1/6/0`) had slow (`~0.3 m/s`) boundary-step curb spillover late in dense runs, with `0` vehicle encroachments (`veh_occ=0`) and `0` pose jumps. *Mitigation:* Include `ped_school s0` in validation safety gates (requiring zero `veh_occ`, zero `pose_jumps`, and monotonic reduction toward `0/0/0`).

---

## 7. Phase 6 Hold Proof & Approved Post-Release Budget

- **Hold Proof (`checkpoints_v2_24p/metadata.json`):** `training_started = false`, `awaiting_phase_1_to_5_approval = true`, `pretrained_weights_loaded = null`, `legacy_8p_weights_blocked = true`, `optimizer_steps = 0`, `norm_updates = 0`. Zero trial weights saved.
- **Post-Approval Training Resource Plan:** `10–12` parallel CPU `libsumo` env workers (`OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`) feeding batched rollouts (`3,600 s` episodes + curriculum across train scenarios `s0–s9`) to `V2MAPPOTrainer` on `cuda:0` (`RTX 4070`, `~19–150 MiB` VRAM, `lr=3e-4`, PopArt value normalization, frozen `F03` mask), stopping only once held-out validation (`s10–s14`) safety + delay/throughput + recovery acceptance gates converge or operational wall-clock/step ceiling (`<= 1.5M` env decisions / 12h cap) is hit. Final unseen seeds `[20..24]` run ONCE post-convergence.
