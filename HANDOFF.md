# HANDOFF — AICUXORA (PS-03)

## Latest Completed Turn
- **Turn**: Comprehensive Engineering Upgrade (Multi-Ambulance Registry, Compatibility Matrix, Priority Scheduler, Blockage Recovery, Safety FSM, LiveEngine Fix, v2 Observation & Synchronized Evaluation)
- **Previous Archived Evaluation**: Preserved intact under `results/archive_pre_upgrade/`.
- **Latest Verified v2 Evaluation**: `results/v2/peak_v2_report.md` (`40` runs, `1800 s`, all `8` controllers) and `results/v2/multi_amb_v2_report.md` (`180` runs, `6` multi-ambulance scenarios × `6` controllers × `5` seeds).

---

## What Changed in the Multi-Ambulance & Safety Upgrade
1. **Centralized Multi-Ambulance Engine (`baselines/emergency.py`, `env/config.py`)**:
   - `EmergencyConfig`: centralized configurable weights, timeouts, blockage thresholds, cooldowns, and reroute flag (all in `env/config.py` under `EMERGENCY_CONFIG`).
   - `MovementCompatibilityMatrix`: built directly from SUMO `grid_2x3.net.xml` `<request foes="...">` and `tls_phases.json`. Verifies exact pairwise movement compatibility AND live signal state safety (`state_has_conflicts`).
   - `EmergencyRegistry`: deterministic tracking of every active ambulance (`current_edge`, `position`, `speed`, `current_junction`, `next_junction`, `approach`, `movement`, `in_edge`, `out_edge`, `link_indices`, `required_phase`, `eta`, `dist_to_stop`, `route`, `waiting_time`, `last_position`, `last_progress_timestamp`, `emergency_status`, `received_priority`, `crossed_junction`, `blocked`, `blockage_reason`, `blocking_vehicle_id`, `blocking_vehicle_type`). Supports 3+ simultaneous ambulances, route changes, invalid routes, deduplication, and disappearance cleanup.
   - **7-Category Blockage Detection & Recovery**: classifies `normal_waiting`, `signal_waiting`, `queue_obstruction`, `bus_obstruction` (via TraCI `getLeader()`), `downstream_spillback`, `invalid_route`, and `state_error`, with safe opt-in SUMO `rerouteTraveltime` (never teleporting/moving vehicles).
   - **Explicit Per-Junction Preemption Safety FSM**: `IDLE → REQUESTED → CLEARANCE → EMERGENCY_GREEN → AMBULANCE_PASSING → RELEASE → NORMAL_CONTROL`, preserving `min_green=10 s`, `yellow=3 s`, `all_red=2 s`, and `max_hold`.
   - **`EmergencyScheduler`**: groups compatible unblocked ambulance movements sharing a safe SUMO phase, sequences conflicting movements, prevents starvation, and eliminates indefinite holds.
2. **Root-Cause Fixes for LiveEngine Gap & `.240` Split-Edge Bug (`backend/preemption.py`, `baselines/emergency.py`, `env/traffic_env.py`)**:
   - Fixed the `.240` pocket continuation bug in both `baselines/emergency.py` and `env/traffic_env.py`: when an ambulance or right-turning vehicle was on `<from>_to_<J>`, `route[route_index + 1]` was `<from>_to_<J>.240` (same base edge), previously causing false `invalid_route` blockage until the last `41 m` and defaulting right-turn lookahead to `"through"`.
   - Replaced `LivePreemptionWrapper`'s global 12 s post-clear junction cooldown with: (a) `0 s` cooldown on normal `cleared` release (immediate handoff to waiting ambulances), (b) per-`(amb, junction)` cooldown for blocked/spillback vehicles, and (c) cross-street fairness cooldown ONLY after `max_hold_sec`.
   - Kept legacy single-ETA mode available via `PreemptionWrapper(..., use_scheduler=False)` (default) alongside `use_scheduler=True` and `LivePreemptionWrapper` for honest A/B comparison.
3. **MARL Observation v2 & Checkpoint Compatibility (`env/observation_v2.py`)**:
   - Preserved `OBS_DIM=107`, `STATE_DIM=656`, and all 3 trained checkpoints (`checkpoints/*_best.pt`) 100% intact.
   - Added opt-in `OBS_DIM_V2=131`, `STATE_DIM_V2=800` (`+6` emergency features per approach: count, 2nd-nearest ETA + explicit mask, max wait, blocked flag, priority active flag).
4. **Multi-Ambulance Scenarios, Automated Regression & Synchronized v2 Evaluation**:
   - `scripts/make_multi_amb_demand.py`: generated 30 deterministic `.rou.xml` files under `sumo_net/demand/multi_amb/` (`amb_compatible`, `amb_conflicting`, `amb_three_plus`, `amb_spillback`, `amb_bus_blocked`, `amb_multi_junction` × seeds `0..4`).
   - `scripts/test_regression_suite.py`: **17/17 PASS**, 0 signal conflicts, 0 teleports (`results/regression_report.json`).
   - `scripts/evaluate_v2.py`: single-source-of-truth JSONL (`*_raw.jsonl`) → CSV, JSON summary (mean ± std + 95% CI), and Markdown report with `eval_id`, `git_commit`, `sumo_version`, `demand_sha256`, and `audit_verified = true`.
5. **Frontend / Backend Live Telemetry (`backend/sim_process.py`, `frontend/src/types.ts`, `frontend/src/main.ts`)**:
   - Preserved all 5 controller options and WebSocket contracts; `preempted_junctions` now includes `fsm_state`, `compatible_amb_ids`, `waiting_amb_ids`, and `ambulances` includes `blockage_reason` and `waiting_for_priority`.
   - `backend/sim_process.py` now marks all grouped `compatible_amb_ids` as preempted; `tsc && vite build` passed cleanly.

### Verified v2 Comparison (`peak_v2`, `4100 veh/hr`, `1800 s`, `5` seeds `0..4`)
| Controller | PaxWait (s) | AmbDelay (s) | MaxAmbDelay (s) | Corridor (s) | AvgQ | Thru | AmbComp% | Det→Prio (s) | BlkSec | Conflicts | Tele |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Fixed-Time | 106.94 ± 3.08 | 89.95 ± 12.33 | 283.10 | 166.66 | 78.3 | 1805 | 92.1% | 0.00 | 0.0 | 0 | 0.00 |
| Actuated | 84.23 ± 1.37 | 67.23 ± 4.31 | 165.30 | 144.78 | 55.5 | 1844 | 94.1% | 0.00 | 0.0 | 0 | 0.00 |
| Max-Pressure | 105.03 ± 33.80 | 70.78 ± 18.12 | 283.21 | 147.81 | 84.4 | 1784 | 92.7% | 0.00 | 0.0 | 0 | 0.00 |
| IPPO | 67.87 ± 2.25 | 39.85 ± 4.33 | 127.09 | 117.83 | 51.4 | 1849 | 95.2% | 0.00 | 0.0 | 0 | 0.00 |
| IPPO-coop | 68.66 ± 2.53 | 34.36 ± 4.27 | 144.30 | 112.51 | 52.5 | 1852 | 94.7% | 0.00 | 0.0 | 0 | 0.00 |
| MAPPO | 77.31 ± 2.74 | 38.94 ± 8.34 | 176.81 | 117.00 | 62.0 | 1825 | 95.7% | 0.00 | 0.0 | 0 | 0.00 |
| MAPPO+Preempt (legacy) | 75.67 ± 2.65 | 14.23 ± 1.79 | 74.15 | 92.53 | 58.3 | 1847 | 95.7% | 0.00 | 0.0 | 0 | 0.00 |
| **MAPPO+Preempt (LiveEngine)** | 75.79 ± 3.12 | **14.35 ± 1.99** | **63.72** | **92.69** | 57.9 | 1844 | **96.2%** | 0.77 | 38.0 | **0** | **0.00** |

### Verified `multi_amb_v2` Summary (`180` runs, `6` scenarios × `6` controllers × `5` seeds, `300 s`)
- `mappo_preempt_live`: `AmbDelay = 7.48 ± 3.52 s`, `MaxAmbDelay = 18.51 s`, `AmbComp% = 98.7%`, `Det→Prio = 1.07 s`, `0` conflicts, `0` timeouts, `0` teleports (vs `fixed` `80.04 s`, `actuated` `71.28 s`, `maxpressure` `40.83 s`, `mappo` `14.00 s`).

### Verification Commands & Status
- `python scripts/test_regression_suite.py` → **17/17 PASS**
- `python scripts/evaluate_v2.py --suite all --workers 6` → **220/220 runs audit-verified**
- `python scripts/smoke_phase1.py`, `smoke_phase2.py`, `smoke_phase3.py`, `smoke_phase5.py`, `smoke_phase6.py` → **ALL PASS**
- `python run_demo.py --check` → **[CHECK OK]**
- `cd frontend && npm run build` → **PASS**

### Remaining Honest Limitations
- Full 175-run v2 re-evaluation on the 5 standard unseen test scenarios (`split="test"`, seeds `100..104`) and retraining a fresh `OBS_DIM_V2=131` checkpoint (to compare against `v1` `107`-dim checkpoint) were not executed in this turn to preserve compute budget and leave `checkpoints/*_best.pt` untouched.
- `results/archive_pre_upgrade/` retains the exact prior evaluation artifacts for side-by-side comparison.
- `maxpressure` improved dramatically on `peak` (`248.38 s → 105.03 s`) after fixing the `.240` right-turn lookahead bug in `env/traffic_env.py`; standard `results/report.md` should be regenerated in a future full 175-run v2 sweep for exact cross-table consistency.

---

## Previous Turn: City & 3D Upgrade (Stages 1–7, Asset Protocol)
- **Turn**: City & 3D Upgrade (Stages 1–7, Asset Protocol)
- **Commit Message**: `[Upgrade] Curved Indian city, GLB assets and peak traffic`
- **Next Turn**: **Project Complete (Curved Indian City + GLB Assets + Peak Traffic Verified)**

---

## What Changed in the City & 3D Upgrade
1. **Curved Indian SUMO Network (`scripts/build_network.py`, `sumo_net/grid_2x3.net.xml`)**:
   - Staggered `J1..J6` positions (max `<= 22 m`, preserving `J4.x < J1.x` and all junction/phase/TLS contracts) and added organic S-curve & sweeping boundary road shapes with `78 m` cardinal straight leads before every stop line.
   - Verified all edge lengths stay within `4.51% <= 5%` of original straight lengths (`results/stage1_upgrade_ref.json` vs `results/baseline_upgrade_ref.json`: `+0.00%` baseline pax wait & throughput delta).
2. **Downloaded & Optimized CC0 Asset Library (`frontend/public/`, `docs/ASSETS.md`)**:
   - `24.33 MB / 80 MB` budget total: `22` CC0 GLBs (`7` vehicle GLBs in `frontend/public/models/vehicles/`, `9` street prop/tree GLBs in `frontend/public/models/props/`, `6` Indian building/landmark GLBs in `frontend/public/models/buildings/`), `5` Poly Haven 1K PBR texture sets (`15` `.jpg` maps in `frontend/public/textures/`), and `1` 1K sky HDRI (`frontend/public/hdri/belfast_sunset_puresky_1k.hdr`).
3. **Curved PBR Roads, Streetscape & Buildings (`frontend/src/scene/roadGeometry.ts`, `glbUtils.ts`, `cityProps.ts`, `city.ts`)**:
   - Built mitred PBR asphalt ribbons following `.net.xml` polylines, brick footpaths, black/yellow kerbs, black/white medians with planters, plazas, compounds, and parks.
   - Built curve-following modular Indian facades with shop shutters/awnings, canvas English + regional-script signboards, Sintex rooftop tanks, `J1..J6` landmarks, banyan/neem/palm trees, streetlamps, utility poles + sagging wires, parked two-wheelers, and pedestrians.
4. **GLB Vehicles & Riders (`frontend/src/scene/vehicles.ts`)**:
   - Instanced normalized GLB meshes for `two_wheeler` (with attached jacket-tinted rider), `auto_rickshaw`, 3 persistent `car` styles (`car_hatchback`, `car_sedan`, `car_suv`), `bus`, and `ambulance` with soft contact shadows, brake lights, and flashing red/blue ambulance lightbar pods + corridor halo.
5. **Lighting, Peak Rush-Hour Default & Viewer Polish (`frontend/src/main.ts`, `ui/replayView.ts`, `backend/`, `env/`, `scripts/make_demand.py`)**:
   - Added CC0 HDRI PMREM ambient reflections, warm late-afternoon `DirectionalLight` camera-following soft shadows, exponential atmospheric haze, `THREE.DefaultLoadingManager` loading progress bar, and improved `Follow Amb` close-up tracking.
   - Added heavy Indian rush-hour `peak` scenario (`4100 veh/hr`, `48% two_wheeler`, `27% auto_rickshaw`, `17% car`, `6% bus`, `2% ambulance`) as the live demo default with a `120 s` fast warm-up on start/reset (`sumo_net/demand/peak/peak_seed0..4.rou.xml`).
   - Re-recorded curved-network Judge Replay (`results/replay/comparison.json.gz`, `225,010` bytes, `301` frames: Fixed PaxWait `55.01 s` vs MAPPO `41.99 s`, Fixed AmbDelay `39.25 s` vs MAPPO `14.45 s`) and re-ran all 175 unseen test episodes (`results/eval.csv`, `results/report.md`).
   - Saved before/after visual verification screenshots under `docs/screenshots/baseline/` and `docs/screenshots/stage1/` .. `docs/screenshots/stage7/` (`Low` `93 FPS`, `Med` `82–105 FPS`, `High` `87–110 FPS`, `< 260` draw calls, `0` console errors in Playwright).

---

## Heavy Indian Rush-Hour (`peak`) Results (`results/eval_peak.csv`, `35` Runs, `1800 s`)

| Controller | PaxWait (s/pax) | AmbDelay (s/amb) | CorridorTime (s) | AvgQueue (veh) | MaxQueue (veh) | Throughput (veh) | Backlog | Teleports |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Fixed-Time** | 112.81 ± 4.80 | 95.19 ± 12.97 | 171.65 ± 15.16 | 82.57 ± 5.52 | 148.4 ± 14.4 | 1793.6 ± 6.7 | 0.20 ± 0.40 | 0.20 ± 0.40 |
| **Actuated** | 84.28 ± 1.65 | 70.77 ± 6.59 | 147.95 ± 8.28 | 55.20 ± 1.82 | 109.8 ± 7.7 | 1843.0 ± 16.7 | 0.20 ± 0.40 | 0.20 ± 0.40 |
| **Max-Pressure** | 278.18 ± 38.65 | 179.74 ± 50.28 | 245.04 ± 52.13 | 266.61 ± 41.69 | 695.2 ± 106.5 | 1230.4 ± 98.5 | 34.80 ± 6.18 | 0.00 ± 0.00 |
| **IPPO** | 70.69 ± 1.19 | 39.76 ± 3.07 | 117.66 ± 5.16 | 53.88 ± 1.66 | 100.8 ± 5.7 | 1848.4 ± 12.8 | 0.20 ± 0.40 | 0.00 ± 0.00 |
| **IPPO-coop** | **68.32 ± 1.92** | 40.74 ± 5.73 | 118.90 ± 8.02 | **53.27 ± 3.33** | **94.0 ± 10.4** | **1849.2 ± 13.7** | 0.20 ± 0.40 | 0.00 ± 0.00 |
| **MAPPO** | 100.31 ± 41.03 | 56.93 ± 31.81 | 133.25 ± 30.29 | 83.99 ± 41.10 | 194.0 ± 142.0 | 1747.0 ± 135.5 | 9.80 ± 19.10 | 0.00 ± 0.00 |
| **MAPPO+Preempt** | 79.85 ± 9.41 | **20.17 ± 5.15** | **97.78 ± 5.17** | 61.69 ± 5.95 | 132.8 ± 47.8 | 1811.8 ± 46.0 | 0.20 ± 0.40 | 0.00 ± 0.00 |

---

## What Changed in Earlier Turn T6 (Baseline Complete)
1. Implemented full unseen test evaluation suite (`scripts/evaluate_all.py`):
   - Evaluates all **7** controllers (`fixed`, `actuated`, `maxpressure`, `ippo`, `ippo_coop`, `mappo`, `mappo_preempt`) across all **5** unseen test scenarios (`cars_light`, `mixed`, `rush_asymmetric`, `spillback_stress`, `ambulance_frequent`) and **5** unseen test seeds (`100..104`) at `1800 s` horizon (**175 runs total**).
   - Enforces `--time-to-teleport -1`, `bluelight=OFF`, zero retraining/tuning on test demand, identical `.rou.xml` demand verified by SHA-256 across every controller, zero dropped seeds, and explicit deadlocked/teleport run flagging.
   - Outputs `results/eval.csv` matching Fixed Contract #7 (`controller,scenario,seed,avg_passenger_wait,ambulance_delay,corridor_time,avg_queue,max_queue,throughput,backlog,teleports`) and `results/eval_summary.json`.
2. Implemented report & chart generator (`scripts/make_report.py`):
   - Generates `results/report.md` (overall and per-scenario mean ± std tables, honest limits, and explicit statement that PCU values and passenger weights in `env/config.py` are modeling assumptions) plus `results/eval_passenger_wait.png`, `results/eval_ambulance_metrics.png`, and `results/eval_queue_throughput.png`, alongside Turn T4's `results/learning_curves.png`.
3. Implemented one-command demo launcher (`run_demo.py`) & configurable proxy (`frontend/vite.config.ts`):
   - Checks Python 3.10–3.12, `sumo`/`libsumo`, required packages, Node 20+, network/checkpoint/replay artifacts, and `frontend/node_modules` (`--check` flag supported).
   - Starts `uvicorn backend.server:app` and Vite frontend (`npm run dev` with `VITE_BACKEND_URL`), waits for `/health` and `/` HTTP 200, opens browser, and cleanly shuts down process trees on `Ctrl+C` / `SIGINT` / `SIGTERM` / `SIGBREAK`.
4. Added Phase 6 verification (`scripts/smoke_phase6.py`) and updated `README.md` + `HANDOFF.md`:
   - Runs a short multi-controller evaluation into a temporary directory, verifies `make_report.py` outputs and schema, verifies `run_demo.py --check`, and cleans temporary files.

---

## Final Unseen Test Results (`results/eval.csv`, `175` Runs, `1800 s`, `--time-to-teleport -1`)

| Controller | PaxWait (s/pax) | AmbDelay (s/amb) | CorridorTime (s) | AvgQueue (veh) | MaxQueue (veh) | Throughput (veh) | Backlog (veh) | Teleports |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Fixed-Time** | 94.20 ± 10.74 | 76.30 ± 12.11 | 153.24 ± 14.09 | 34.51 ± 14.19 | 66.1 ± 23.8 | 907.9 ± 306.2 | 0.04 ± 0.20 | 0.00 ± 0.00 |
| **Actuated** | 77.93 ± 4.94 | 65.20 ± 6.66 | 142.72 ± 8.46 | 25.54 ± 9.24 | 55.7 ± 15.8 | 918.8 ± 313.5 | 0.04 ± 0.20 | 0.00 ± 0.00 |
| **Max-Pressure** | 91.77 ± 56.24 | 59.94 ± 33.87 | 136.69 ± 31.82 | 46.33 ± 46.27 | 109.0 ± 125.5 | 860.0 ± 248.0 | 1.16 ± 3.86 | 0.04 ± 0.20 |
| **IPPO** | **55.35 ± 5.46** | 22.57 ± 6.16 | 100.74 ± 6.65 | **22.40 ± 8.80** | 45.6 ± 16.1 | **922.5 ± 315.8** | 0.04 ± 0.20 | 0.04 ± 0.20 |
| **IPPO-coop** | 56.28 ± 4.60 | 25.27 ± 5.38 | 103.43 ± 7.02 | 23.48 ± 9.05 | **45.2 ± 14.0** | 921.5 ± 315.9 | 0.04 ± 0.20 | 0.00 ± 0.00 |
| **MAPPO** | 62.04 ± 5.19 | 23.24 ± 5.98 | 101.49 ± 7.09 | 26.28 ± 9.45 | 51.6 ± 18.1 | 918.8 ± 315.7 | 0.04 ± 0.20 | 0.04 ± 0.20 |
| **MAPPO+Preempt** | 61.88 ± 6.28 | **11.19 ± 3.00** | **89.65 ± 4.74** | 26.26 ± 10.29 | 51.8 ± 19.2 | 917.4 ± 313.4 | 0.04 ± 0.20 | 0.00 ± 0.00 |

- **Exact Commands**:
  ```bash
  python scripts/evaluate_all.py --workers 12
  python scripts/make_report.py
  python scripts/smoke_phase6.py
  python run_demo.py --check
  python run_demo.py
  ```

---

## Honest Limits & Flagged Runs
- **Best overall passenger wait**: `IPPO` (`55.35 ± 5.46 s/pax`) beats `MAPPO` (`62.04 ± 5.19 s/pax`) at the 26,880-step training budget (`IPPO`'s compact local critic learns faster per sample and receives unmixed `-200` ambulance rewards).
- **Best emergency response**: `MAPPO+Preempt` (`11.19 ± 3.00 s` ambulance delay, `89.65 ± 4.74 s` corridor time) cuts ambulance delay roughly in half vs `MAPPO` (`23.24 s`), at a slight cross-street passenger wait cost under heavy stress (`spillback_stress`: `71.06 s` vs `MAPPO` `68.59 s`).
- **Where MARL loses to baselines**: On `cars_light` passenger wait, `ippo_coop` (`49.86 s`), `mappo` (`56.53 s`), and `mappo_preempt` (`54.45 s`) lose to `maxpressure` (`49.63 s`); only `ippo` (`47.38 s`) beats `maxpressure` there. Meanwhile `maxpressure` collapses on `spillback_stress` (`182.95 ± 48.22 s/pax`).
- **3 Deadlocked/Teleport Flagged Runs (retained, never dropped)**:
  - `maxpressure` / `spillback_stress` / seed `104`: `backlog=1`, `teleports=1`, `throughput=1039`
  - `ippo` / `spillback_stress` / seed `102`: `backlog=0`, `teleports=1`, `throughput=1386`
  - `mappo` / `spillback_stress` / seed `101`: `backlog=0`, `teleports=1`, `throughput=1291`
- **Scope & Assumptions**: Single RL training seed (`seed=0`), synthetic 2×3 left-hand grid without pedestrians, roadside parking, or sensor noise; PCU and passenger weights in `env/config.py` are modeling assumptions.

---

## Previous Turn: T5 (Person 3 — Backend and 3D)
1. Implemented CPU MARL inference controller (`marl/infer.py`, `MARLController`) with 100% parity vs `select_policy_actions`.
2. Implemented rule-based ambulance preemption (`baselines/preemption.py`, `PreemptionWrapper`) obeying yellow/all-red/`min_green` while overriding `max_green` via `env.set_preemption(jid, True/False)`.
3. Updated `backend/sim_process.py` and `backend/server.py` for live switching across all 5 modes (`fixed`, `actuated`, `maxpressure`, `mappo`, `mappo_preempt`), `/replay` endpoint, and ambulance corridor telemetry.
4. Recorded deterministic Fixed-Time vs MAPPO judge replay (`results/replay/comparison.json.gz`, `ambulance_frequent`, test `seed=100`, `300 s`).
5. Polished Three.js 3D viewer (`frontend/`): pulsing ambulance beacon/ring, cyan corridor route highlight, preemption HUD banner, rolling KPI History chart with switch markers, and synchronized Judge Replay view; verified via `scripts/smoke_phase5.py`.

---

## Previous Turns (Summary)
- **T4 (Person 2)**: Built `marl/` (PyTorch PPO/IPPO/IPPO-coop/MAPPO + `VecTrafficEnv`), `scripts/train.py`, `scripts/plot_curves.py`, `scripts/smoke_phase4.py`, checkpoints in `checkpoints/`, and `results/learning_curves.png`.
- **T3 (Person 3)**: Built FastAPI/WebSocket backend (`backend/`), Three.js 3D viewer (`frontend/`), `docs/ASSETS.md`, `docs/screenshots/`, and `scripts/smoke_phase3.py`.
- **T2 (Person 2)**: Built `env/` (`OBS_DIM=107`, `STATE_DIM=656`, timing/safety, unified `MetricsTracker`, reward terms/mixing, actuated TLS handoff), `baselines/` (tuned `fixed`, `actuated`, `maxpressure`), `scripts/run_baseline.py`, `scripts/tune_fixed_time.py`, `scripts/smoke_phase2.py`.
- **T1 (Person 1)**: Built repo scaffold, `docs/SPEC.md`, `scripts/sumo_setup.py`, `sumo_net/grid_2x3.net.xml`, `sumo_net/tls_phases.json`, 50 train/test demand files (`sumo_net/demand/`), and `scripts/smoke_phase1.py`.
