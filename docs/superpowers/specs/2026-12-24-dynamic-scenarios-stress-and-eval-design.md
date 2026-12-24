# Dynamic Live Scenarios, Identical Duel Spawning, Junction Stress Camera, Collision Regulation & Evaluation Overlay

**Date:** 2026-12-24  
**Status:** Approved to implement  
**Branch:** `live-3d-duel-and-fixes`  

---

## 1. Goals & Scope

1. **Identical Vehicle Stream & Smooth Motion in Live 3D Duel:**
   - Guarantee that both Left and Right cities in Live 3D Duel start from and receive **100% identical spawned vehicles** (`id`, `vtype`, `route`, `depart_lane`, `depart_pos`, insertion timing), both at startup (`dispatch`, `pair`) and during live scenario switches.
   - Maintain per-edge pending spawn queues in `TrafficEnv` so a temporarily saturated entry lane on a slower baseline (e.g., `Fixed-Time`) never skips or re-orders vehicle IDs relative to the faster controller—and serialize dynamic spawns from the parent Duel coordinator (`backend/compare.py`) to both workers simultaneously.
   - Fix `VehicleManager` frame-pause behavior in `frontend/src/ui/duelView.ts` so `animPaused` freezes smoothly if awaiting WS ticks and resumes cleanly in lockstep.

2. **Live Seamless Scenario Switching (No `t = 0` Reset):**
   - Selecting any scenario in **Single 3D Live** (`#scenario-select`) OR **Live 3D Duel** (`#duel-scenario-select`) seamlessly transitions the running traffic onto the new scenario without resetting `sim_time` or deleting existing vehicles (`cmd: "switch_scenario"`).
   - Keeping **Reset** / **Restart** for clean `t = 0` restarts.
   - Implement a shared deterministic **`ScenarioDirector`** (`backend/scenario_director.py`) supporting every scenario (`spillback_stress`, `peak`, `rush_asymmetric`, `ambulance_frequent`, `amb_multi_junction`, `amb_conflicting`, `amb_compatible`, `amb_three_plus`, `amb_spillback`, `amb_bus_blocked`, `bus_stop`, `surge`, `motorcycles`, `rain`, `mixed`, `cars_light`), including dynamic bursts (e.g., `spillback_stress`: 10 vehicles / 5 s across all entry edges up to 1,000 active-cap safety bound), ambulance dispatch waves, `bus_stop` halts, `rain` vType slowdown/recovery, and `cars_light` queue draining.

3. **Congestion Vehicle Collision Regulation:**
   - **SUMO Physics (`env/traffic_env.py`, `sumo_net/vtypes.add.xml`):** Add `--collision.check-junctions true`, refine sublane lateral gap / assertiveness clearances (`minGap` / `minGapLat`, `--lateral-resolution 0.6` or configurable live safe spacing, safe `departSpeed="desired"` instead of `"max"` on congested dynamic inserts, entry-lane headroom checks before inserting dynamic bursts so vehicles never drop into full throats).
   - **3D Rendering (`frontend/src/scene/vehicles.ts`):** Align Three.js `MODEL_SPECS` visual footprints (`width`, `length`) strictly `<=` SUMO's `vtypes.add.xml` footprints so rendered meshes respect SUMO gaps without bumper/side-mirror overlap in dense queues.

4. **Scenario-Aware Camera Focus, Multi-Junction Stress % Overlay & Live Duel Zoom/Junction Controls:**
   - **Per-Junction Stress Metrics (`backend/metrics_stress.py` / `sim_process.py` / `server.py` / `compare.py`):** Compute `junction_stress: Record<J1..J6, { stress_pct, incoming_occ_pct, outgoing_occ_pct, halted_count, spillback }>` and active vehicle count on every tick, and forward `outgoing_occ`, `spillback_edges`, and `junction_stress` cleanly inside `wire_tick`, `/status`, and Duel subframes.
   - **Single 3D Auto-Focus & Stress Overlay (`frontend/src/main.ts`, `index.html`, `style.css`):**
     - When **1** junction enters spillback/high stress (`stress_pct >= 65`), smoothly auto-focus camera to that junction (with temporary cooldown whenever user manually drags/clicks another target so camera never fights mouse control).
     - When **2+ junctions** enter high stress simultaneously, display a sleek floating **Junction Stress Overlay** showing each stressed junction's accumulation % (`stress_pct` bar + halted count) where clicking a row flies the camera straight to that junction.
     - Every live scenario transition activates a concise **Scenario Banner / Overlay card** describing active scenario conditions and focuses the matching vantage (`Overview`, arterial `J2`/`J5`, stressed junction, or incident ambulance).
   - **Live 3D Duel Zoom Fixes & Junction Controls (`frontend/src/ui/cityPane.ts`, `duelView.ts`, `index.html`):**
     - Raise Duel/Replay `controls.maxDistance` from `420` to `850` (`minDistance = 10`, matching Single 3D), fix `syncPaneCameras` + `OrbitControls` damping interference by tracking active drag/wheel owner (`activeOwner`) and copying camera pose cleanly without recursive `controls.update()` loops.
     - Add **`J1`–`J6`** junction quick-switch buttons right inside Live 3D Duel's controls (plus keyboard `1`–`6`, `0`/`O` for Overview, and clickable 3D vehicles/junctions in both Left and Right panes!) for seamless switching between junctions and moving vehicles.

5. **Evaluation & Provenance Overlay Button (`backend/server.py`, `frontend/`):**
   - Add `GET /evaluation` serving parsed held-out benchmark suites (`Baseline Held-Out · 175 runs` matching `results/report.md` / screenshot + `Corridor Benchmark` suites `test`, `peak_test`, `multi_amb`, `stress`, `unseen` from `results/final/report.md` with checkpoint provenance hashes).
   - Add an **`Eval Metrics`** top-bar button opening a clean floating dark glass overlay matching the uploaded **EVALUATION & PROVENANCE** card (`Controller | Pax wait | Amb delay | Queue` + `Hide` button + compact suite selector tabs).

---

## 2. Backward Compatibility & Guardrails
- Keep `OBS_DIM=107`, `STATE_DIM=656`, offline `scripts/evaluate_v2.py`, checkpoints (`checkpoints/`), and `.net.xml` topology untouched (unless `LATERAL_RESOLUTION` or collision flags stay within valid evaluation behavior; note `--collision.check-junctions true` tightens junction safety without masking deadlocks since `TIME_TO_TELEPORT = -1` remains enforced).
- All UI strings remain clean UTF-8 with zero `"Phase 2"`–`"Phase 5"` wording.
- Keep `origin` (`manisudhi/AICUXORA`) untouched; commit cleanly on `live-3d-duel-and-fixes`.
