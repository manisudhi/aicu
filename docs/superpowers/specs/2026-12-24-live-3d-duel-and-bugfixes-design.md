# Live 3D Duel, Backend Prediction Visualization & Bugfix Design

**Date:** 2026-12-24  
**Status:** Draft (pending builder review & user approval)  
**Scope:** Bug fixes across `backend/`, `env/`, `marl/`, `scripts/`, `frontend/`, `.gitignore`; retiring the 2D `/compare` page; building in-app **Live 3D Duel** with symmetric mutual-exclusion model selection; clean model naming (no `"Phase X"` labels); 3D + uncluttered responsive HUD integration for backend corridor & clearance predictions.

---

## 1. Intent & Goals

1. **Zero 2D comparison UI:** Replace the 2D HTML canvas duel (`backend/compare.html`) with an integrated **Live 3D Duel** view inside the main Three.js Indian city application (`frontend/`), reusing the synced dual-3D city architecture (`buildCityScene` + `VehicleManager` + synced `OrbitControls`).
2. **Symmetric, mutually exclusive Duel pickers:** Both Left and Right sides in Live 3D Duel expose the **exact same full catalog** of classical, priority, sublane, and corridor controllers. Selecting any controller on one side disables/excludes it on the other side.
3. **Human-readable model naming:** Remove all `"Phase 2 / Phase 3 / Phase 4 / Phase 5"` terminology from user-facing UI and API display metadata so every model is named by what it actually does (e.g., `Sublane IPPO + Priority`, `IPPO Corridor`, `Graph-MAPPO Corridor`, `Robust IPPO Corridor`).
4. **Connect every new backend prediction feature to 3D & an uncluttered responsive HUD:**
   - Render 3D ground rings/beacons at junctions (`WATCH`, `PRE-CLEAR`, `PRIORITY`), highlight active ambulance corridor edges, and surface stop-line clearance-time & ETA vs. queue clearance predictions cleanly without stacking raw debug walls over the viewport.
   - Make the frontend layout cleanly responsive across desktop, laptop, and narrow viewports via a tabbed compact sidebar (`Controls` | `Predictions` | `Junctions`) and collapsible drawer behavior.
5. **Fix all verified bugs** from the codebase review while keeping existing v1 (`obs_dim=107`) checkpoints, baselines, and CLI evaluation scripts backwards compatible.

### Non-Goals & Constraints
- Do NOT retrain RL policies or alter saved `.pt` / `clearance.json` weights.
- Keep all existing 13 Indian 3D building GLBs, vehicle scales, road geometry, and camera controls (`J1–J6` focus, clickable ambulance follow-cam, underground camera clamps) intact.
- Keep code clean, modular, and strictly free of unnecessary comments.
- Maintain interactive FPS across `Low`, `Med`, and `High` quality tiers (pause background single-city WebGL rendering whenever Live 3D Duel or Judge Replay overlay is open; use `medium` quality / capped pixel ratio `<= 1.5` in dual-viewport mode).

---

## 2. Clean Model Catalog (Single Source of Truth)

Replace ad-hoc controller lists with one shared registry in `backend/protocol.py` (exposed dynamically via `/status` and `/compare/options`), sorted cleanly by capability rather than internal dev phase numbers. Each entry checks its required local asset files independently:

| Internal ID | UI Display Label | Category | Required Assets | Preemption / Predictions |
|---|---|---|---|---|
| `fixed` | `Fixed-Time` | Baseline | — | None |
| `actuated` | `Actuated` | Baseline | — | None |
| `maxpressure` | `Max-Pressure` | Baseline | — | None |
| `ippo` | `IPPO` | RL Policy | `checkpoints/ippo_best.pt` | None |
| `ippo_coop` | `Coop IPPO` | RL Policy | `checkpoints/ippo_coop_best.pt` | None |
| `mappo` | `MAPPO` | RL Policy | `checkpoints/mappo_best.pt` | None |
| `ippo_live` | `IPPO + Priority` | RL + Priority | `checkpoints/ippo_best.pt` | Direct Emergency FSM |
| `ippo_coop_live` | `Coop IPPO + Priority` | RL + Priority | `checkpoints/ippo_coop_best.pt` | Direct Emergency FSM |
| `mappo_preempt` | `MAPPO + Priority` | RL + Priority | `checkpoints/mappo_best.pt` | Direct Emergency FSM |
| `p2_ippo_live` | `Sublane IPPO + Priority` | Sublane + Priority | `checkpoints/phase2/ippo_best.pt`, `checkpoints/phase2/clearance.json` | Sublane Footprint + Clearance + Priority |
| `p2_ippo_coop_live` | `Sublane Coop IPPO + Priority` | Sublane + Priority | `checkpoints/phase2/ippo_coop_best.pt`, `checkpoints/phase2/clearance.json` | Sublane Footprint + Clearance + Priority |
| `p2_mappo_live` | `Sublane MAPPO + Priority` | Sublane + Priority | `checkpoints/phase2/mappo_best.pt`, `checkpoints/phase2/clearance.json` | Sublane Footprint + Clearance + Priority |
| `corridor` | `IPPO Corridor` | Corridor AI | `checkpoints/phase3/ippo_best.pt`, `checkpoints/phase2/clearance.json` | 2-Hop Corridor + Clearance + Priority |
| `p3_ippo_coop` | `Coop IPPO Corridor` | Corridor AI | `checkpoints/phase3/ippo_coop_best.pt`, `checkpoints/phase2/clearance.json` | 2-Hop Corridor + Clearance + Priority |
| `p3_mappo` | `MAPPO Corridor` | Corridor AI | `checkpoints/phase3/mappo_best.pt`, `checkpoints/phase2/clearance.json` | 2-Hop Corridor + Clearance + Priority |
| `p4_mappo` | `Graph-MAPPO Corridor` | Graph Corridor AI | `checkpoints/phase4/mappo_best.pt`, `checkpoints/phase2/clearance.json` | Neighbor Graph Attention + 2-Hop Corridor |
| `p5_ippo` | `Robust IPPO Corridor` | Robust Corridor AI | `checkpoints/phase5/ippo_best.pt`, `checkpoints/phase2/clearance.json` | Randomized-Traffic 2-Hop Corridor |

- Both **Main 3D View** and **Live 3D Duel** read available controllers from `/status` so missing checkpoints disable cleanly without hardcoded stale lists.
- **No `"Phase X"` text** appears anywhere in UI labels, buttons, tooltips, dropdowns, or Duel headers.

---

## 3. Architecture & Approaches Considered

| Approach | Summary | Tradeoff | Decision |
|---|---|---|---|
| **Approach A (Chosen): Unified 3D App + Live 3D Duel Overlay** | Retire 2D `compare.html`; implement Live 3D Duel inside the main Vite/TypeScript Three.js app using dual synced city viewports over `/ws/compare`; `/compare` redirects to `/?duel=1`. | Slightly higher GPU load during duel (mitigated by pausing main canvas loop + `1.5` DPR cap). Zero duplicated 3D loaders/assets, instant switching. | **Selected** |
| **Approach B: Standalone `/compare` 3D Bundle** | Build a second 3D entrypoint served from `/compare`. | Duplicates Three.js city/vehicle/UI code and reloads 13 GLB buildings separately. | Rejected |

---

## 4. Component Design

### 4.1 Backend Fixes & Unified Live Telemetry (`backend/`)

1. **`backend/protocol.py`:**
   - Define `CONTROLLER_SPECS` (matching Section 2) with helper functions:
     - `available_controllers() -> list[str]` (checks each model's required checkpoint/JSON independently; never ties `corridor` to `mappo_best.pt`).
     - `controller_catalog() -> list[dict]` (id, label, group, available, supports_preemption, supports_corridor, supports_clearance).
     - `is_preemption_controller(name: str) -> bool` (returns `True` for `*_live`, `*_preempt`, `corridor`, `p3_*`, `p4_*`, `p5_*`).
   - Fix `parse_client_command()` to validate required assets for *any* selected controller before acknowledging.

2. **`backend/sim_process.py`:**
   - Generalize `_create_controller(name, env)` using the unified registry (supporting all baselines, v1 RL, Sublane+Priority `p2_*`, Corridor `corridor`/`p3_*`, Graph `p4_mappo`, Robust `p5_ippo`). Track `sublane_mode` on the controller/env cleanly so **live switching in Single 3D View works seamlessly across 107 / 195 / 211 / 319 observation dims** without recreating SUMO:
     - Keep base `TrafficEnv` at default 107-dim; wrap non-corridor sublane (`p2_*`) and graph/corridor (`corridor`, `p3_*`, `p4_*`, `p5_*`) live adapters (extending `LiveCorridor` / a clean `LiveExtendedController` wrapper) that compute sublane clearance estimates, corridor reservations, and 3-step graph neighbor history on the fly while preserving `env._last_state` hygiene and clearing `env._preemption` + `ctrl.tracker` on switch!
     - **Important check:** On `LiveExtendedController` / `LiveCorridor`, attach a per-controller `clearances` forecast dict (`{jid: {approach: {through_left_s, right_s}}}`) and `corridor` planner details dict to every tick payload (`_build_tick_payload`).
   - Catch `(ValueError, FileNotFoundError)` in `_apply_controller_switch()` so missing assets emit a clean toast error instead of killing the worker.
   - Update `_preemption_state()` and `_build_ambulance_telemetry()` using `is_preemption_controller()` so all priority/corridor controllers accurately populate `received_priority = True` and use the active wrapper's `AmbulanceTracker` (no duplicate registry desync).

3. **`backend/server.py`:**
   - Replace hardcoded `== "mappo_preempt"` at lines `108`, `147`, `310` with `is_preemption_controller()`.
   - Forward `"corridor": latest_tick.get("corridor", {})` and `"clearances": latest_tick.get("clearances", {})` inside `wire_tick` in `_pump_frames()` (and store latest in `_state.status` if needed).
   - Add `"controller_catalog": controller_catalog()` to `GET /status`.
   - Retire `backend/compare.html`: `run_demo.py` passes `AICUXORA_FRONTEND_URL` to Uvicorn; `GET /compare` returns `200 OK` HTML redirecting immediately to `${frontend_url}/?duel=1` (and optionally serves `frontend/dist` at `/` if built and `AICUXORA_FRONTEND_URL` is unset), and expose `/ws/compare` via Vite proxy too (`frontend/vite.config.ts`).

4. **`backend/compare.py` (3D Lockstep Live Duel Engine):**
   - Accept **any** two distinct valid controllers `left` and `right` from `CONTROLLER_SPECS` (validate `left != right`, both available on disk, valid scenario across all curated scenarios below). Also accept legacy `{"base", "case"}` input fields cleanly (`base -> left`, `right` defaults to `corridor`, `case -> scenario`).
   - **Scenario Resolution & Seed Rules (Engineering Call):**
     - Supported scenarios: Multi-Ambulance (`amb_multi_junction`, `amb_conflicting`, `amb_compatible`, `amb_three_plus`, `amb_spillback`, `amb_bus_blocked` → `split="multi_amb"`, default seed `0`, horizon `600 s`), Urban Traffic (`peak` → `split="peak"`, default seed `200`, horizon `1800 s`; `cars_light`, `mixed`, `rush_asymmetric`, `spillback_stress`, `ambulance_frequent` → `split="test"`, default seed `100`, horizon `1800 s`), and Stress (`bus_stop`, `surge`, `motorcycles`, `rain` → `split="stress"`, default seed `300`, horizon `900 s`). Optional `seed` field in WS init; starts cleanly from `t = 0` with no hidden warmup skip.
   - **1 s Subframe Streaming (Engineering Call):** Collect all 5 `1 s` `on_tick` snapshots inside each `5 s` `env.step()` as `subframes` while keeping the outer decision frame at `t = 5 * i` (and full `vehicles`, `signals`, `corridor`, `clearances`, `ambulances`, `ambulance_routes`). This preserves smooth `VehicleManager` 1 s cornering and visible yellow (`3 s`) + all-red (`2 s`) lights in Live 3D Duel, with `1.0x` playback = `1 sim-s / wall-s` (up to `5.0x`).
   - **Controller Wrapper Parity (Engineering Call):** Build controllers in `backend/compare.py` through a shared factory (`backend/controllers.py` or unified with `backend/sim_process.py`) so `MAPPO + Priority` and all `+ Priority` / Corridor controllers use `LivePreemptionWrapper` (+ `AntiStarvationGuard` on `mappo`/`mappo_preempt`), matching Single 3D City behavior rather than legacy `evaluate_v2.py` `PreemptionWrapper`. (`evaluate_v2.py` offline benchmark scripts remain untouched.)
   - Construct each worker's `TrafficEnv` with the exact `sublane` mode required by `name` (`False` for 107-dim, `True` for `p2_*`, `"p3"` for `corridor`/`p3_*`/`p5_*`, `"graph"` for `p4_mappo`).
   - Stream full 3D-ready frames for both sides every step: `t`, `vehicles` (full `id`, `type`, `x`, `y`, `angle`, `length` for smooth 3D interpolation), `signals`, `metrics` (`avg_passenger_wait`, `passenger_stopped_s`, `ambulance_delay`, `corridor_time`, `queue`, `avg_queue`, `max_queue`, `throughput`, `backlog`, `teleports`), `preemption_enabled`, `preempted_junctions`, `ambulance_routes`, `ambulances`, `corridor` planner details, `clearances`, and `done`.
   - Support commands: `step`, `dispatch` (west→east ambulance in both runs), `pair` (2 seeded ambulances in both runs), `reset` (restart same/new scenario+controllers cleanly without reconnecting WS if preferred, or reconnect on reset).
   - Fix all hardening bugs:
     - Validate `Origin` header on WS connect (allow `localhost`, `127.0.0.1`, empty same-origin dev connections; reject untrusted origins with `1008`).
     - Catch `(asyncio.TimeoutError, TimeoutError)` for Python 3.10–3.12 compatibility.
     - Validate JSON object + `isinstance(config, dict)` + missing keys + stress file existence before spawning processes; send structured `{"type": "error", "message": ...}` over WS before closing.
     - Fix pipe/process cleanup order in `finally`: send `"end"` / `proc.terminate()`, `await asyncio.to_thread(proc.join, 2)`, fallback `proc.kill()`, and **after** workers exit, close `pipe` safely. Ensure `child` pipe is closed if `proc.start()` fails.
     - Add session idle/total timeout (`max_session_sec = 900`) so `lock` cannot be held forever.

### 4.2 Environment, MARL & Script Bugfixes (`env/`, `marl/`, `scripts/`, `.gitignore`)

1. **`env/corridor.py`:**
   - Line 61–64: only set `x[phase, 3] = 1.0` for the directly preempted `phase` (stop marking unrelated request phases `k != phase` as `direct`).
   - Line 13–15: `dimensions(False)` returns `(OBS_DIM, STATE_DIM)` (`(107, 656)`).
2. **`env/traffic_env.py`:**
   - Update `sublane` type hint to `bool | str = False` (same in `marl/workers.py`, `scripts/train.py`).
   - Line 799: look up `int(self._tls_data[jid]["sumo_phase_indices"][str(self._current_phase[jid])])` instead of hardcoding `3 * self._current_phase[jid]`.
   - Ensure `TrafficEnv` also exposes a lightweight method/helper to snapshot stop-line clearance estimates when needed cleanly without duplicating `sublane.py`.
3. **`marl/model.py` & `marl/infer.py`:**
   - In `Actor.forward(obs, mask=None, neighbor_mask=None)`: support optional explicit `neighbor_mask` (boolean `(B, 4)` where `True` = absent) and guard `all_absent = absent.all(dim=-1, keepdim=True)` by zeroing attention output on any all-absent row so `MultiheadAttention` can never emit `NaN`; assert `obs.ndim == 2`; replace magic slice numbers (`108`, `3`, `9`, `82:107:8`) with named constants. Preserve exact parameter names so saved `phase4/mappo_best.pt` checkpoints load seamlessly. (Also compute raw unnormalized neighbor mask inside `MARLController` before `obs_norm.normalize()` and pass it to `Actor` when `graph=True`!)
   - Fix `marl/model.py:155` `torch.load(..., map_location=device, weights_only=True)`.
   - Fix stale error message in `marl/infer.py:36`.
4. **`backend/corridor.py`:** Validate `env is not None` in `LiveCorridor.__init__`.
5. **`scripts/fit_clearance.py`, `evaluate_v2.py`, `final_report.py`, `walkthrough.py`, `export_walkthrough.py`:**
   - `fit_clearance.py`: filter active vehicles per `(j, a)` approach rather than global incoming set.
   - `evaluate_v2.py`: count union of active preempted junctions instead of double-counting.
   - `final_report.py`: verify `a in data and b in data` before pairing.
   - `export_walkthrough.py`: cross-platform Chrome lookup (`shutil.which` + fallback), cleanup temp user-data-dir, `Content-Length` guard, `browser.wait()`.
   - `walkthrough.py`: escape `</script>` cleanly; keep working even after 2D `compare.html` is retired (inline the standalone helper or preserve a tiny replay helper inside `scripts/walkthrough.py` without exposing any `/compare` 2D route in the web app).
6. **`.gitignore`:** Update line 11 from `checkpoints/*resume*` to `checkpoints/**/*resume*`.

### 4.3 Unified 3D Frontend, Responsive HUD & Live 3D Duel (`frontend/`)

1. **UTF-8 & Type Fixes (`frontend/src/main.ts`, `types.ts`, `vite.config.ts`):**
   - Rewrite `frontend/src/main.ts` as clean UTF-8 (`·` properly encoded).
   - Add `/compare` proxy rule in `frontend/vite.config.ts` so Vite dev handles `/ws/compare` directly over same-origin `ws:`/`wss:`.
   - Expand `types.ts` with `ControllerCatalogEntry`, `CorridorJunctionDetail`, `ApproachClearanceForecast`, `DuelFrame`, `DuelTickPair`.

2. **3D Prediction & Priority Visuals (`frontend/src/scene/city.ts`):**
   - Add a `CorridorBeaconLayer` on the 3D ground around each junction `J1–J6`:
     - Hidden when junction state is normal (`POLICY` without reservations).
     - **Thin teal ring + subtle pulse** when `WATCH` (an ambulance `1–2` hops upstream has a tracked reservation).
     - **Bright cyan double ring + approach chevron** pointing toward `forced` phase when `PRE-CLEAR` (early green draining queued vehicles ahead of arrival).
     - **Pulsing red/amber ring** when `PRIORITY` (active direct emergency takeover).
   - Highlight active ambulance corridor routes cleanly whenever either `preemption_enabled && preempted_junctions.length > 0` OR active corridor `PRE-CLEAR`/`WATCH` reservations exist.
   - Update both Single 3D City and Live 3D Duel viewports with these same 3D beacons so **every new backend feature is directly visible inside 3D**.

3. **Uncluttered, Responsive HUD (`frontend/index.html`, `style.css`, `main.ts`):**
   - **No wall of raw monospace text:** Remove the raw `#corridor-details` dump above controller buttons.
   - **Left Panel 3-Tab Switcher (`Controls` | `AI Watch` | `Junctions`):**
     - `Controls`: Top 4 quick-pick pills (`Fixed-Time`, `Actuated`, `IPPO Corridor`, `MAPPO + Priority`) + an organized `<select>` **"All Controllers"** dropdown grouping Baselines, RL + Priority, Sublane AI, and Corridor AI (keeps UI compact while exposing all 17 models with clean labels!), plus Scenario/Seed/Reset + Spawn Ambulance.
     - `AI Watch` (badge shows active prediction/preemption count, e.g. `3`): Clean compact cards showing **only active forecasts/decisions** — per-junction mode badge (`PRIORITY` / `PRE-CLEAR` / `WATCH`), plain-language message (e.g., *"Holding Northbound green · Amb ETA 9.2s vs Queue clear 6.1s"*), and per-approach stop-line clearance estimates (when Sublane/Corridor model is active). Empty state calmly shows *"All junctions in normal policy mode — spawn an ambulance or wait for corridor demand."*
     - `Junctions`: Interactive `J1`–`J6` cards (click or keys `1–6` to fly camera to junction; also shows mini clearance/watch dot).
   - **Top Bar:** Replace `<a href="http://127.0.0.1:8000/compare">Live duel</a>` with `<button id="btn-duel-mode" class="btn btn-accent">Live 3D Duel</button>` next to `Judge Replay`.
   - **Responsive Design (`style.css`):**
     - Add mobile/tablet drawer toggle button (`Menu`) at top-left on `< 980px` screens so the left panel collapses smoothly over smaller windows.
     - Auto-collapse/hide KPI chart on narrow `< 820px` heights/widths; allow responsive grid wrapping in `.kpi-dock` (`7 -> 4 -> 2` cols) and `.duel-grid` (`1fr 1fr` desktop -> `1fr` stacked on `< 900px`).

4. **Live 3D Duel Overlay (`frontend/src/ui/duelView.ts` + shared helper with `replayView.ts`):**
   - Extract shared 3D viewport factory (`createSyncedCityPane`, `disposeSyncedCityPane`) from `replayView.ts` so both `JudgeReplayController` and `LiveDuelController` share the exact same Three.js scene, lighting, HDRI/sky tone, road/buildings, `VehicleManager`, and synced `OrbitControls` with zero duplicated code.
   - **Duel Topbar:**
     - Scenario `<select>` (including `amb_multi_junction`, `amb_conflicting`, `bus_stop`, `surge`, `rain`, `motorcycles`, `peak`, `mixed`, `rush_asymmetric`, `ambulance_frequent` with readable labels).
     - **Play / Pause**, **Speed (`0.5x–5.0x` auto-stepping timer)**, **Overview**, **Follow Amb** (tracks selected ambulance in sync across both viewports!), **Dispatch West→East**, **Dispatch Two**, **Exit to Single 3D**.
   - **Left & Right 3D Panes:**
     - Each pane header has its own **Model `<select>`** containing **all available models** with identical clean names, enforcing **mutual exclusion** (disabled attribute on whichever model the opposite pane currently runs; changing either selector triggers a clean lockstep duel restart or `Apply & Restart`).
     - Live pane strip showing `Wait (Stopped)`, `Pax Delay`, `Amb Delay`, `Queue`, `Throughput` + delta pill on the leading metric (green highlight for whichever side is winning Wait / Amb Delay!).
     - Compact toggleable `AI Signals` chip per pane so you can inspect `WATCH / PRE-CLEAR / PRIORITY` and clearance times on either side without covering the 3D intersection!
   - When Duel overlay closes, cleanly close `/ws/compare`, dispose or pause duel renderers, and resume Single 3D rendering seamlessly.
   - Support deep-link `/?duel=1` on startup (used by `GET /compare` redirect) so visiting `/compare` lands straight in Live 3D Duel.

---

## 5. Error Handling & Verification Plan

- **Backend-to-Duel Protocol:** `/ws/compare` uses the unified 3D frame schema (`vehicles`, `signals`, `metrics`, `preemption_enabled`, `preempted_junctions`, `ambulances`, `ambulance_routes`, `corridor`, `clearances`, `subframes`, `done`) with `base`/`case` accepted as input aliases; `scripts/test_final.py` is updated to match the new 3D schema (`p2_ippo_live` vs `corridor`, `mappo_preempt` vs `p4_mappo`, mutual-exclusion error check).
- **WS & SUMO Process Safety:** Never allow zombie `libsumo` subprocesses on browser refresh/tab close; emit human-readable toast messages on invalid requests, missing route files, or worker errors.
- **Automated Verification Before Completion:**
  1. `python -m unittest scripts.test_phase1 scripts.test_phase2 scripts.test_corridor`
  2. `python -m scripts.test_final` (extended to test `base="p2_ippo_live"`, `left="mappo_preempt"` vs `right="p4_mappo"`, mutual exclusion rejection `left == right`, clean disconnect cleanup)
  3. UTF-8 byte verification across all modified/new source files
  4. `npx tsc --noEmit` & `npm run build` in `frontend/`
  5. Live Playwright/browser inspection of:
     - Single 3D City view (verifying `#corridor-details` / `AI Watch` tab, `Preemption ACTIVE` banner, 3D rings, responsive layout at desktop + narrow viewport, zero `"Phase"` labels)
     - Live 3D Duel view (two full 3D cities running in lockstep, mutual exclusion dropdown behavior, `Dispatch West→East`, zero 2D canvas, zero console/WS errors).
