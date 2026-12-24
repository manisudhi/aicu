# Dynamic Live Scenarios, Duel Determinism, Stress Camera & Evaluation Overlay Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Deliver synchronized deterministic vehicle spawning + `J1–J6` switcher + zoom fix in Live 3D Duel, live non-resetting scenario switching across both Main 3D and Duel, congestion collision regulation, scenario/stress auto-focus & multi-junction Stress % overlay, and an `Eval Metrics` provenance overlay in Main 3D.

**Architecture:** Extract `backend/scenario_director.py` (deterministic spawn/rule planner + per-junction stress calculator) shared by `backend/sim_process.py` and `backend/compare.py`; add queued deterministic spawning + junction collision checks in `env/traffic_env.py`; add `GET /evaluation` in `backend/server.py`; fix `cityPane.ts` OrbitControls sync/zoom & `vehicles.ts` collision footprints; wire responsive scenarios, stress overlay, Duel `J1–J6` buttons, and Eval Metrics modal in `frontend/`.

**Tech Stack:** Python 3.12 (`FastAPI`, `libsumo`, `unittest`), TypeScript 5.7, Three.js `0.174`, Vite `6.2`.

**Spec:** [2026-12-24-dynamic-scenarios-stress-and-eval-design.md](file:///e:/New%20folder/AICUXORA/docs/superpowers/specs/2026-12-24-dynamic-scenarios-stress-and-eval-design.md)

---

### Task 1: TrafficEnv Deterministic Spawn Queue, Live VType Rain Toggle & Congestion Collision Regulation
**Files:**
- Modify: `env/traffic_env.py`
- Modify: `sumo_net/vtypes.add.xml`
- Modify: `scripts/make_demand.py`
- Test: `scripts/test_dynamic_scenarios.py` (create)
- **Step 1:** Add `apply_spawn_batch(spawns)` + per-edge retry queue (`_pending_dynamic_spawns`) + `set_weather_profile(rain: bool)` + `schedule_bus_stop(vid, edge, duration)` in `env/traffic_env.py`. Add `--collision.check-junctions true` and safe congestion `minGap` / `minGapLat` / `--lateral-resolution` tuning while preserving `TIME_TO_TELEPORT = -1` and `OBS_DIM=107`.
- **Step 2:** Verify `0` collisions on `spillback_stress` and deterministic identical spawns across two independent `TrafficEnv` instances in `scripts/test_dynamic_scenarios.py`.

### Task 2: Shared `ScenarioDirector`, Stress % Calculator & Evaluation Provenance Reader
**Files:**
- Create: `backend/scenario_director.py` (curated live scenario generator for all 16 scenarios including `spillback_stress` 10 veh / 5 s up to 1,000 cap, `compute_junction_stress(env)`)
- Create: `backend/eval_loader.py` (reads `results/report.md`, `results/eval_summary.json`, `results/final/report.md`, provenance hashes cleanly)
- Test: `scripts/test_dynamic_scenarios.py` (extend)

### Task 3: Backend Integration (`backend/protocol.py`, `backend/sim_process.py`, `backend/server.py`, `backend/compare.py`, `frontend/vite.config.ts`)
**Files:**
- Modify: `backend/protocol.py` (parse `switch_scenario` command across all live scenarios)
- Modify: `backend/sim_process.py` (apply `ScenarioDirector` seamlessly without resetting `t = 0`, emit `junction_stress`, `active_vehicles`, `scenario_director`)
- Modify: `backend/server.py` (forward `outgoing_occ`, `spillback_edges`, `junction_stress`, `scenario_director`, `active_vehicles` in `wire_tick` & `/status`; add `GET /evaluation`)
- Modify: `backend/compare.py` (centralize `ScenarioDirector` in coordinator so Left & Right receive identical spawn batches + live `switch_scenario:<name>` commands; stream `outgoing_occ`, `spillback_edges`, `junction_stress` in subframes)
- Modify: `frontend/vite.config.ts` (proxy `/evaluation`)
- Test: `scripts/test_server_corridor.py`, `scripts/test_final.py`

### Task 4: 3D Zoom Sync Fix & Vehicle Visual Collision Alignment (`frontend/src/ui/cityPane.ts`, `frontend/src/scene/vehicles.ts`, `frontend/src/types.ts`)
**Files:**
- Modify: `frontend/src/types.ts` (add `JunctionStressInfo`, `EvaluationPayload`, extend `TickMessage`/`DuelSubframe`)
- Modify: `frontend/src/ui/cityPane.ts` (raise `maxDistance = 850`, `minDistance = 10`, fix `syncPaneCameras` damping/owner lock so zooming/orbiting never fights between panes, add `focusJunctionPane(pane, center, mirror)` helper)
- Modify: `frontend/src/scene/vehicles.ts` (align visual GLB `MODEL_SPECS` width/length `<=` SUMO `vtypes.add.xml` footprints so vehicles never overlap in queues)

### Task 5: Live Non-Resetting Scenario UI, Stress % Overlay, Auto-Focus & Eval Metrics Modal (`frontend/index.html`, `frontend/src/style.css`, `frontend/src/main.ts`, `frontend/src/ui/duelView.ts`)
**Files:**
- Modify: `frontend/index.html`, `frontend/src/style.css`, `frontend/src/main.ts`, `frontend/src/ui/duelView.ts`
- Implement:
  - Scenario dropdown `change` sends live `switch_scenario` (no reset!) in both Single 3D and Live 3D Duel, while `Reset`/`Restart` keeps clean `t = 0` restarts.
  - Scenario Banner + Camera Director (single junction spillback auto-focus with manual drag cooldown; 2+ stressed junctions -> floating clickable **Junction Stress %** overlay showing `%` accumulation & queue count per junction; scenario-tailored vantage).
  - **`J1–J6` quick junction buttons** + vehicle/junction click switching inside Live 3D Duel + pauseable subframe interpolation (`animPaused` true while subframe queue empty).
  - **`Eval Metrics` button & Evaluation & Provenance overlay** in Main 3D matching the user's screenshot aesthetic cleanly.

### Task 6: Full Regression Suite, Vite Build & Live Browser Verification
- Run all unit tests, `scripts.test_dynamic_scenarios`, `scripts.test_final`, UTF-8 check, `tsc --noEmit`, `npm run build`, and live Playwright/browser verification on `http://127.0.0.1:5173/`.
