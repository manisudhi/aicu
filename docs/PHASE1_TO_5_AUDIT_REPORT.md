# Audit Report — Phases 1 to 5 (Smart Traffic India v2)

**Workspace:** `E:\Smart_Traffic_india`  
**Audit Date:** 2026-12-25  
**Scope:** Phases 1–5 verification completed prior to Phase 6 MARL scratch training (plus parallel audit of the live `Spillback Stress` UI/backend bug).  
**Preservation Status:** Legacy `sumo_net/grid_2x3.net.xml`, `sumo_net/tls_phases.json`, `baselines/fixed_time_plan.json`, and `checkpoints/` were not overwritten by v2; `checkpoints_v2_24p/metadata.json` confirms `training_started = false` and `legacy_8p_weights_blocked = true`.

---

## Executive Verdict

| Phase | Gate / Component | Status | Key Verified Evidence / Remaining Open Issue |
| :--- | :--- | :---: | :--- |
| **Phase 1** | Network Geometry, Timers, & Pedestrians | **PARTIAL PASS** | Geometry parity exact (`0.0 m` vehicle lane shrinkage); `dt=1.0 s` vs `dt=0.25 s` timer invariance exact (`3.0 s` yellow, `>=2.0 s` dynamic all-red, `0` lowercase `'g'`); 160 s pedestrian gate passed with `0` violations, **but 3,600 s stress benchmarks still show `ped_entered_dont_walk` (`2–47`) and `ped_entered_clearance` (`28–125` in `ped_market`)** under SUMO `striping`. |
| **Phase 2** | 20-Scenario Manifest & Zero Route Leakage | **PASS** | `20` scenarios (`11` train, `4` val, `5` held-out) verified non-dry through `3,600 s` (`min_last_departure_s = 3596.2 s`); `ast_violations = []` across all `env/v2_*.py`; runtime future-route permutation invariance passed (`A == B`). |
| **Phase 3** | Three.js Parity & 5-Channel Collision Suite | **FAIL (Physics)** | Browser GLB normalization matches `trimesh`/`MODEL_SPECS` exactly; `0` SUMO lane-gap, `0` SUMO junction, `0` ped-veh mesh hits across 4 acceptance tests — **yet `3D OBB` (`63–1946`) and `3D GLB mesh intersections` (`6–1046`) fail** due to SUMO `SL2015` unrotated collision checks missing rotated rear-tail swing (`bus` & `auto_rickshaw`). |
| **Phase 4** | Action-Space & 3,600 s Baselines Benchmark | **PASS (Diagnostic)** | All `16` full `3,600 s` runs completed across `hist_4p (4–7)`, `base_8p (0–7)`, `new_16p (8–23)`, `comb_24p (0–23)` (`Fixed-Time`, `Actuated`, `Max-Pressure`). Exposed fundamental trade-off: `new_16p` achieves `(0, 0)` SUMO collisions but gridlocks under naive greedy controllers (`thru = 115–116` vs `2223` on `hist_4p Max-Pressure`). |
| **Phase 5** | 40-Feature World State, Docs, & Live 3D | **PASS** | All `40` registered features (`6 S, 15 C, 13 A, 6 M`) verified at runtime with `observed`/`estimated`/`unknown` tags; separated specs (`requirements_and_state_register_v2.md` vs `model_architecture_v2.md`); live Chromium at `62 FPS` with `0` console errors; **`Spillback Stress` UI/backend bug root-caused**. |

---

## Detailed Phase-by-Phase Findings

### Phase 1: Network Geometry, Signal States (0–23), Timers, & Pedestrian FSM

- **Files:** `scripts/build_network_v2.py`, `sumo_net/v2/grid_2x3_v2.net.xml`, `sumo_net/v2/tls_phases_v2.json`, `sumo_net/v2/geometry_audit_v2.json`, `env/v2_network.py`, `env/v2_pedestrians.py`, `env/v2_traffic_env.py`, `scripts/verify_phase1.py`, `frontend/src/scene/pedestrians.ts`
- **Geometry & Sidewalk Audit (`34` directed links across `J1–J6`):**
  - Every `10.50 m` vehicle lane (`index=1`) kept exact parity with `sumo_net/grid_2x3.net.xml`: `max_vehicle_width_shrink_m = 0.0`, `max_vehicle_length_delta_m = 0.0`, `max_vehicle_endpoint_delta_m = 0.0`.
  - Sidewalk band (`index=0`, `width=2.00 m`, `[10.50, 12.50] m` from centerline) stays within Three.js footpath/kerb layout (`[10.76, 12.86] m` footpath, `17.85+ m` building setbacks).
  - Crossings at all 24 arms (`J1–J6 x N,E,S,W`): `sidewalk_width_m = 2.00`, `crossing_width_m = 2.10`, `crossing_span_m = 21.00`, `stripe_width_m = 0.45`, `refuge_width_m = 0.00`.
- **Compiled TLS Discovery & 24-State Conflict Audit:**
  - Crossing TLS link indices discovered dynamically from compiled `.net.xml` `<connection>` elements + `libsumo.trafficlight.getControlledLinks` (`S:12, E:13, N:14, W:15` on `:J*_c0..c3`).
  - All `24` vehicle phases (`0–7` baseline preserved; `8–11` excl. right; `12–15` excl. straight; `16–19` excl. left; `20–21` EW/NS straight pairs; `22–23` EW/NS left pairs; no `34/35`) tested in `libsumo`; all `8–23` have `0` mutual `<request foes>` conflicts and `0` permissive `'g'` links.
  - Pedestrian crossing lock (`WALK`, `CLEARANCE`, `DONT_WALK` tracked independently from `occupied`/`empty`) intersects `1.28 m` swept bus corridors + `0.25 m`-buffered crosswalks + SUMO `foes` and masks conflicting vehicle phases *before* action selection.
- **Timer Invariance & Dynamic All-Red (`verify_phase1.py`):**
  - `dt = 1.0 s` and `dt = 0.25 s` both gave `yellow_s = 3.0`, `all_red_s = 2.0`, `yellow_or_allred_g_violations = 0`.
  - Dynamic all-red extended to `10.0 s` at `J1` under occupied conflict box; `no_feasible_safe_movement` fired `2` times safely at `J2` when all crossings were locked.
  - 160 s `ped_school` gate (`seed=11`): `111` spawned, `70` crossings completed, `2` preempt-protected crossing completions (`ped_entered_dont_walk = 0`, `ped_entered_clearance = 0`, `veh_entered_occupied_crossing = 0`, `ped_marked_clear_while_occupied = 0`, `ped_pose_jumps = 0`, `min_ped_veh_dist_m = 1.691 m`, `min_ped_veh_ttc_s = 0.619 s`).
- **Open Phase 1 Failure Found at `3,600 s` Scale:**
  - Across `3,600 s` runs (`benchmark_v2.py`), `veh_entered_occupied_crossing` dropped from `1,480` to `0` across all `Base-8p`, `New-16p`, and `Comb-24p` Max-Pressure & Actuated runs (`36–233` only under `hist_4p` `Fixed/Actuated`).
  - However, `ped_entered_dont_walk` (`2–47`) and `ped_entered_clearance` (`28–125` in `ped_market`) still occurred over `3,600 s` when SUMO's `striping` pedestrians already in the curb/walkingarea transition stepped onto `:J*_c*` on the exact second TLS flipped from `'G'` to `'r'`.

---

### Phase 2: 20-Scenario Manifest & Zero Route Leakage

- **Files:** `scripts/make_demand_v2.py`, `sumo_net/v2/demand_v2/manifest_v2.json`, `env/v2_sensors.py`, `scripts/verify_phase2.py`
- **20 Scenarios Verified (`3,600 s` each, `min_last_departure_s = 3596.2 s`):**
  - **Train (`11`):** `cars_light`, `mixed`, `rush_asymmetric`, `spillback_stress`, `ambulance_frequent`, `peak`, `bus_stop`, `motorcycles`, `amb_compatible`, `ped_school`, `ped_random`.
  - **Validation (`4`):** `surge`, `rain`, `amb_multi_junction`, `ped_station`.
  - **Held-Out Test (`5`):** `amb_conflicting`, `amb_three_plus`, `amb_spillback`, `amb_bus_blocked`, `ped_market`.
- **Zero-Leakage Enforcement (`40 m` vs `150 m`):**
  - Static AST audit across `v2_network.py`, `v2_pedestrians.py`, `v2_sensors.py`, `v2_traffic_env.py`, `v2_baselines.py`, `v2_world_state.py`: `0` calls to `getRoute` or `getRouteIndex`.
  - Runtime route-permutation invariance test (`A` vs `B` differing at downstream `J2`): `ZeroLeakageSensorEngine` outputs (`<= 40 m` blinker counts + `unknown` tag, `40–150 m` causal estimated splits) were **100% identical**.

---

### Phase 3: Three.js Parity & 5-Channel Collision Suite

- **Files:** `scripts/collision_harness_v2.py`, `sumo_net/v2/phase3_collision_report.json`
- **Browser Parity (`http://127.0.0.1:5173/`):**
  - Chromium `extractNormalizedParts` verified exact GLB bounding sizes matching `MODEL_SPECS` (`two_wheeler: [0.75, 1.32, 2.0]`, `auto_rickshaw: [1.35, 1.72, 2.7]`, `car_hatchback/sedan/suv: [1.75, 1.46..1.66, 4.1..4.45]`, `bus: [2.45, 3.25, 10.5]`, `ambulance: [1.95, 2.6, 5.0]`), matching `trimesh 5.2.6` and `vtypes.add.xml` widths (`0.0 m` width delta; `car` length delta `±0.10..0.25 m` across 3 car body styles).
- **5-Channel Acceptance Results:**

| Scenario | Mode / `dt` / Speed | Ch1 Lane-Gap | Ch2 Junction | Ch3 3D OBB | Ch4 3D GLB Mesh | Ch5 Ped-Veh | Rot Err / Min Gaps `(Long, Lat)` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `mixed_blocker_acceptance` | `comb_24p` / `0.25` / `1x` | `0` | `0` | **`69`** | **`58`** | `0` | `0` / `(0.0281, 0.0098)` |
| `mixed_blocker_speed10x` | `base_8p` / `1.0` / `10x` | `0` | `0` | `0` | `0` | `0` | **`1`** / `(0.1089, 0.0300)` |
| `bus_stop` | `new_16p` / `0.25` / `5x` | `0` | `0` | **`1946`** | **`1046`** | `0` | `0` / `(-0.0184, -0.0002)` |
| `ped_market` | `comb_24p` / `1.0` / `0.25x` | `0` | `0` | **`63`** | **`6`** | `0` | **`1`** / `(-0.0465, 0.0099)` |

- **Root Cause & Measured Mitigation:**
  - SUMO `SL2015` checks sublane clearance using unrotated `(lane_pos, lateral_pos)` intervals. While stopped or creeping (`speed ~ 0–0.014 m/s`), lateral shifts tilt long vehicles (`bus_16`: `171.5°`, swinging its `10.5 m` tail `~1.5 m` into `auto_rickshaw_19`; `auto_rickshaw_28`: `106.3°–162.2°` alongside `two_wheeler_29`), causing real 3D mesh intersections while SUMO reports `0` collisions.
  - **Mitigation Experiment (`bus_stop`, `0.25 s`, `90 s`):** Locking bus `lcSublane="0.0"`, `latAlignment="center"`, `maxSpeedLat="0.2"`, `minGapLat="1.45"` + higher small-vehicle `minGapLat` cut GLB mesh hits by **80%** (`1046 -> 211`, OBB `1946 -> 1022`), leaving `211` smaller auto/two-wheeler sublane rotations unresolved under `SL2015`.

---

### Phase 4 & 5: `3,600 s` Action-Space Benchmark & 40-Feature World State

- **Files:** `env/v2_baselines.py`, `scripts/benchmark_v2.py`, `sumo_net/v2/phase4_benchmark_3600s.json`, `env/v2_world_state.py`, `scripts/verify_phase5.py`, `docs/requirements_and_state_register_v2.md`, `docs/model_architecture_v2.md`, `checkpoints_v2_24p/metadata.json`
- **40-Feature Audit (`verify_phase5.py`):** Verified `feature_count = 40` (`S01..S06`, `C01..C15`, `A01..A13`, `M01..M06`), explicit `observed`/`estimated`/`unknown` tags, continuous `0.5 m`-sampled lateral margins (`A03`), `ast_violations = []`, and `checkpoints_v2_24p` isolation.
- **`3,600 s` Key Empirical Conclusions (`phase4_benchmark_3600s.json`):**
  1. **Safety vs. Throughput under `new_16p` (`8–23`) vs `hist_4p` (`4–7`) / `base_8p` (`0–7`):**
     - `hist_4p` (`Max-Pressure`) moved the highest mixed throughput (`2,223`, `pax_wait = 170.2 s`, `amb_p50 = 139.0 s`), **at the cost of `103` SUMO junction collisions** caused by non-lane L/S/R weaving on `*_all` phases (`car_166` straight vs `car_169` right on the same approach).
     - `new_16p` (`8–23`) achieved **`(0, 0)` SUMO collisions** across Fixed-Time, Actuated, and Max-Pressure — proving movement separation eliminates within-approach weaving collisions.
     - However, greedy `new_16p`/`comb_24p` `Max-Pressure` suffered severe `green_without_flow` behind front-row mixed-turn blockers (`thru = 115–283`, `resQ = 2,106–2,260`), whereas `comb_24p` `Fixed-Time` cleared `1,485` vehicles (still `180` collisions from `*_all`/`*_protected_right`).
     - This confirms why Phase 6 MARL requires `comb_24p` (plus blocker-aware observation channels `A04/M01/C06`) rather than hardcoded `Max-Pressure`.

---

## Parallel Audit: Live `Spillback Stress` UI / Backend Bug

- **Why clicking `Spillback Stress` directly fails when already selected or after `Reset` / `Restart` / Horizon Reset:**
  - `backend/sim_process.py:524` (`_reset_simulation`) and `backend/compare.py:634,642` reset `ScenarioDirector` with **`dynamic_mode=False`**.
  - Whenever `dynamic_mode=False`, `ScenarioDirector.plan_step()` (`backend/scenario_director.py:576`) forces `allow_spawn = False`, preventing `10 vehicles / 5 s up to 1000` burst spawns.
  - Because `<select id="scenario-select">` (`frontend/src/main.ts:1478`) only emits `switch_scenario` on DOM `change`, re-selecting `Spillback Stress` does nothing; only switching to **`Peak`** first (`change -> director.switch(..., dynamic_mode=True)`) and switching back to **`Spillback Stress`** activates `spillback_stage = "accumulate"` (and also carries `Peak`'s pre-warmed vehicles forward).
  - Additionally, `frontend/src/main.ts:999-1001` hides `#scenario-director-banner` without clearing `#scenario-banner-title`, leaving `"Spillback Stress"` stale in DOM text after resetting to `Light Traffic` (reproduced in Chromium Playwright).

---

## Pre-Phase 6 Sign-Off Gates

1. Apply the 3-line `Spillback Stress` fix (`dynamic_mode=(scenario == "spillback_stress")` on reset + clear stale banner text)?
2. Accept/apply tighter `vtypes_v2.add.xml` lateral damping (`80%` GLB reduction shown) or tighten further (`maxSpeedLat` / `minGapLat` on autos/2W) before Phase 6 data generation?
3. Approve training scratch model in `checkpoints_v2_24p/` over `comb_24p (0–23)` + `obs_schema_v2`?
