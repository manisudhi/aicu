# Smart Traffic India v2 — Requirements & State Register Specification

*Note: This document specifies system requirements, signal-state definitions, physics/collision invariants, observation channels, pedestrian safety rules, and evaluation benchmarks only. Neural network and RL training architecture decisions are maintained separately in `docs/model_architecture_v2.md`.*

## 1. Signal States (v2 24-State System)

- **Baseline Set (`0–7`):** Preserved untouched for apples-to-apples comparison:
  - `0`: `EW_through_left`, `1`: `NS_through_left`, `2`: `EW_protected_right`, `3`: `NS_protected_right`
  - `4`: `N_all`, `5`: `E_all`, `6`: `S_all`, `7`: `W_all`
- **Historical Benchmark Set (`4–7`):** Preserved separately because original fixed-time/actuated/max-pressure baselines activated `4–7`.
- **New-Only Set (`8–23`, 16 states — zero ambiguous `34/35` IDs):**
  - `8–11`: Exclusive Right Turns (`8: N_excl_right`, `9: E_excl_right`, `10: S_excl_right`, `11: W_excl_right`)
  - `12–15`: Exclusive Straight (`12: N_excl_straight`, `13: E_excl_straight`, `14: S_excl_straight`, `15: W_excl_straight`)
  - `16–19`: Exclusive Left Turns (`16: N_excl_left`, `17: E_excl_left`, `18: S_excl_left`, `19: W_excl_left`)
  - `20–21`: Straight Pairs (`20: EW_straight_only`, `21: NS_straight_only`)
  - `22–23`: Left Pairs (`22: EW_left_only`, `23: NS_left_only`)
- **Combined Set (`0–23`):** All 24 signal states.
- **Common 12 Turning Movements (Diagnostic Only):** `(N, E, S, W) x (l, s, r)` used strictly for per-movement comparative evaluation.
- **Signal Transition & Dynamic Clearance Requirements:**
  - `YELLOW = 3.0 s` (zero lowercase `'g'` permitted during transition or all-red).
  - `ALL_RED >= 2.0 s` initially, dynamically extending beyond `2.0 s` whenever conflicting vehicles remain in the junction box or conflicting pedestrians occupy a crosswalk.
  - All timers execute in **simulation seconds** (invariant across `dt = 1.0 s` and `dt = 0.25 s`).
  - Explicit operational **`no_feasible_safe_movement`** condition holds safe all-red (or serves unrelated conflict-free movements) whenever candidate movements fail exit/crossing clearance; unsafe phases are never forced due to empty action masks.
  - Note: Even signal-compatible vehicle states (`0–23`) are not automatically physically collision-free when long buses, auto-rickshaws, or two-wheelers share a 10.5 m strip.

## 2. SUMO Physics, Sidewalk Geometry & 5-Channel Collision Reporting

- **Network (`sumo_net/v2/grid_2x3_v2.net.xml`):**
  - Every directed edge preserves the `10.50 m` vehicle carriageway (`lane 1`) with `0.0 m` shrinkage and adds a separate `2.00 m` pedestrian sidewalk (`lane 0`, `allow="pedestrian"`).
  - Each signalized junction (`J1–J6`) has 4 compiled `2.10 m` crosswalks (`crossing_span_m = 21.0 m`, `stripe_width_m = 0.45 m`, `refuge_width_m = 0.0 m`) whose TLS link indices are discovered directly from compiled `.net.xml` `<connection>` entries and `getControlledLinks`.
- **Mandatory 5 Separate Safety & Collision Channels:**
  1. SUMO lane-gap collisions (`sumo_lane_gap_collisions`)
  2. SUMO junction collisions (`sumo_junction_collisions`)
  3. Three.js 3D oriented bounding box overlaps (`threejs_obb_overlaps`)
  4. Three.js actual GLB triangle-triangle mesh intersections (`threejs_glb_mesh_intersections`)
  5. Pedestrian-vehicle mesh intersections (`ped_veh_mesh_intersections`)
- `time-to-teleport = -1`; vehicle length/width synchronized between `vtypes.add.xml` and Three.js `MODEL_SPECS`; no mesh shrinking to hide penetration; interpolation parity tested at `0.25x, 1.0x, 5.0x, 10.0x`.

## 3. Pedestrian Control & Ambulance Priority Separation

- Pedestrian signal states (`WALK`, `CLEARANCE`, `DONT_WALK`) are tracked and controlled **independently** of physical occupancy (`occupied` / `empty`).
- Geometric crossing conflict matrices combine SUMO `<request foes>` with `1.28 m` swept bus envelopes intersecting `0.25 m`-buffered crosswalk polygons.
- Hard crossing locks invalidate conflicting vehicle actions before action selection.
- An already-entered pedestrian inside a crosswalk is NEVER overridden by ambulance preemption; conflicting vehicle movements stay held until physical clearance is confirmed.

## 4. Zero Route Leakage & 40-Feature Observation Register

- **40 m vs 150 m Causal Boundary:**
  - `<= 40 m`: Observe individual vehicle blinkers with realistic missing/stale flags (reported explicitly as `observed_with_unknown`; never converted to `"0 traffic"`).
  - `40–150 m`: Strictly estimated aggregate turn proportions from causal discharge & near-zone observations. Zero access to `getRoute` or `getRouteIndex`.
- **Registered Features (`40` total in `env/v2_world_state.py`, `obs_schema_v2`):**
  - **Signal (`6`):** `S01..S06` (lamp state/stage/timers, conflict-box rear-clear, pedestrian demand/occupancy/wait, unserved demand, authority/faults, late entrants)
  - **Coordination (`15`):** `C01..C15` (exit receiving space, tail spillback forecast, upstream released waves, usable green window, competing feeders, green without flow, freshness/age/seq, far-outlet status, side inflows, causal turn splits, service lost during priority, wave prediction error, startup/sustained discharge, boundary held demand, circular blockage)
  - **Ambulance (`13`):** `A01..A13` (status/age, continuous lateral pose & intended exit, 0.5 m-sampled continuous connected gap, blocker count/class/ind, yielding refuge, turning/rear clearance, arrival bounds vs prep margin, monotonic progress stages, multi-ambulance conflict tracking, delay cause, confirmed blocker handoff, remaining green vs rear clear, roadway match)
  - **Mixed Indian Traffic (`6`):** `M01..M06` (front-row uncertain turn intent, kerb width loss, local movement rules, capacity loss/rain, passenger load uncertainty interval, slow/unusual road users)

## 5. 20-Scenario Manifest & Evaluation Criteria

- Machine-readable 3,600 s continuous-inflow manifest (`sumo_net/v2/demand_v2/manifest_v2.json`) across `11` train, `4` validation, and `5` held-out scenarios (`900, 1800, 2700, 3600 s` horizons).
- Metrics reported without collapsing into average reward: median / p95 / worst ambulance delay, unfinished ambulance trips, mean pax wait, worst movement wait (12 common movements), residual queue, blocked-box time, boundary backlog, throughput, p90 recovery time, pedestrian safety counts, and all 5 collision channels (explained + unexplained reported separately).
