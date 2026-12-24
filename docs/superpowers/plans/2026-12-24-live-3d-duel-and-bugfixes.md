# Live 3D Duel, 3D Prediction Visuals & Bugfixes Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Fix all 24 verified bugs, retire the 2D `/compare` UI, build a unified **Live 3D Duel** inside the Three.js viewer with every model selectable on both sides (mutually exclusive, zero `"Phase"` labels), and surface backend corridor/clearance predictions in 3D and an uncluttered responsive HUD.

**Architecture:** Unify controller definitions and live wrappers (`107`/`195`/`211`/`319` obs dims) in Python (`backend/protocol.py`, `backend/controllers.py`), upgrade `/ws/compare` to stream `1 s` SUMO subframes for smooth 3D playback across any two distinct controllers, and build `LiveDuelController` in Vite/TypeScript sharing `cityPane.ts` with `JudgeReplayController` alongside a compact tabbed/responsive HUD and 3D junction reservation beacons.

**Tech Stack:** Python 3.12 (`FastAPI`, `libsumo`, `PyTorch`, `unittest`), TypeScript 5.7, Three.js `0.174`, Vite `6.2`.

**Spec:** [2026-12-24-live-3d-duel-and-bugfixes-design.md](file:///e:/New%20folder/AICUXORA/docs/superpowers/specs/2026-12-24-live-3d-duel-and-bugfixes-design.md)

## Global Constraints
- Zero `"Phase 2"`, `"Phase 3"`, `"Phase 4"`, or `"Phase 5"` strings anywhere in UI labels, controller catalog display names, tooltips, or Duel headers.
- All files must be valid UTF-8 (no cp1252 raw `0xB7` bytes); new/modified source code must stay clean, modular, and free of redundant comments.
- Existing v1 checkpoints (`obs_dim=107`), baselines, `scripts/evaluate_v2.py` benchmarks, 13 Indian 3D GLBs, vehicle scales, and `J1–J6`/ambulance camera controls remain intact.
- Python compatibility floor `3.10–3.12` (handle `asyncio.TimeoutError` alongside `TimeoutError`).
- Background single-city WebGL loop pauses whenever Live 3D Duel or Judge Replay overlay is open.

## Review Focus
- Selecting identical canonical controllers via aliases on `/ws/compare` (e.g., `left="corridor"` & `right="p3_ippo"`, or `maxpressure` vs `max_pressure`) must be rejected before spawning SUMO workers.
- Mid-episode controller switching in Single 3D View across `107 -> 195 -> 211 -> 319 -> actuated (107)` must preserve valid `env._last_state`, clean preemption resets, and zero observation shape errors.
- Requesting a `stress` case whose `.rou.xml` is missing on disk must emit a structured WS `{"type": "error"}` payload cleanly instead of crashing workers silently.
- Graph `Actor.forward` receiving an all-masked (`absent` all `True`) row or uninitialized `obs_norm` must yield finite logits without `NaN`s.
- Aborting or timing out `/ws/compare` mid-step must terminate/join/kill both SUMO subprocesses before closing pipes without leaving orphaned processes.

---

### Task 1: Core Environment, MARL, Script & `.gitignore` Bugfixes

**Files:**
- Modify: `.gitignore:11`
- Modify: `env/corridor.py:13-15, 61-64`
- Modify: `env/traffic_env.py:118, 799`
- Modify: `backend/corridor.py:14-18`
- Modify: `marl/model.py:57-78, 155`
- Modify: `marl/infer.py:36, 45-62`
- Modify: `marl/workers.py:42, 156`
- Modify: `scripts/train.py:177`
- Modify: `scripts/fit_clearance.py:16`
- Modify: `scripts/evaluate_v2.py:152-155`
- Modify: `scripts/final_report.py:71-76`
- Modify: `scripts/walkthrough.py:37-40, 74`
- Modify: `scripts/export_walkthrough.py:70, 89, 103, 110`
- Test: `scripts/test_bugfixes.py` (create)

**Interfaces:**
- Consumes: `env.observation`, `env.config` (`OBS_DIM`, `STATE_DIM`, `APPROACH_ORDER`, `JUNCTIONS`).
- Produces:
  - `Actor.forward(self, obs: torch.Tensor, mask: torch.Tensor | None = None, neighbor_mask: torch.Tensor | None = None) -> torch.Tensor`
  - `env.corridor.dimensions(mode: bool | str) -> tuple[int, int]`
  - `scripts.fit_clearance.prune_active_by_approach(active: dict, incoming_by_app: dict[tuple[str, str], set[str]], sim_time: float, data: list) -> None`

- [ ] **Step 1: Write failing regression tests in `scripts/test_bugfixes.py`**

```python
import unittest
from types import SimpleNamespace
import numpy as np
import torch
from env.config import JUNCTIONS, OBS_DIM, STATE_DIM
from env.corridor import GRAPH, P3, Corridor, dimensions
from env.sublane import DIM
from marl.model import Actor

class BugfixRegressionTests(unittest.TestCase):
    def test_dimensions_false_returns_base_dims(self):
        self.assertEqual(dimensions(False), (OBS_DIM, STATE_DIM))

    def test_corridor_direct_flag_only_marks_forced_phase(self):
        # Set up two requests (phase 0 and phase 1) with J2 direct phase=0; assert x[1, 3] == 0.0
        ...

    def test_graph_actor_all_absent_mask_returns_finite(self):
        actor = Actor(obs_dim=GRAPH, hidden_dim=64, num_layers=2, num_actions=4)
        obs = torch.zeros((2, GRAPH), dtype=torch.float32)
        all_absent = torch.ones((2, 4), dtype=torch.bool)
        logits = actor(obs, neighbor_mask=all_absent)
        self.assertTrue(torch.isfinite(logits).all())

    def test_fit_clearance_prunes_per_approach_only(self):
        # Vehicle leaves ("J1", "E") and enters ("J2", "E"); assert ("J1", "E") cohort terminates
        ...

    def test_live_corridor_rejects_none_env(self):
        from backend.corridor import LiveCorridor
        with self.assertRaises(ValueError):
            LiveCorridor(None)
```

- [ ] **Step 2: Run `python -m unittest scripts.test_bugfixes` to verify failure**
Expected: FAIL (`dimensions(False) != (107, 656)`, `Actor.forward` unexpected kwarg `neighbor_mask`, `LiveCorridor(None)` fails later in `TrafficEnv` interaction).

- [ ] **Step 3: Apply all fixes cleanly**
  - `.gitignore:11`: change `checkpoints/*resume*` to `checkpoints/**/*resume*`.
  - `env/corridor.py`: fix `dimensions(mode)` to return `(OBS_DIM, STATE_DIM)` when `not mode`, and fix `x[k, 3]` loop so only `x[phase, 3] = 1` when `direct` is `True`.
  - `env/traffic_env.py`: update `sublane: bool | str = False`; line 799 restore actuated phase using `int(self._tls_data[jid]["sumo_phase_indices"][str(self._current_phase[jid])])`.
  - `backend/corridor.py`: raise `ValueError("LiveCorridor requires a TrafficEnv instance.")` if `env is None`.
  - `marl/model.py` & `marl/infer.py`: add optional `neighbor_mask: torch.Tensor | None = None` to `Actor.forward`, guard `all_absent = absent.all(dim=-1, keepdim=True)` by zeroing context before `cat`, extract named constants (`HISTORY_FLAT = 108`, `NEIGHBOR_SLOTS = 4`, `HISTORY_STEPS = 3`, `HISTORY_FEATS = 9`, `NEIGHBOR_MASK_SLICE = slice(82, 107, 8)`), assert `obs.ndim == 2`, extract raw unnormalized neighbor mask inside `MARLController.act()` when `self.obs_dim == GRAPH`, set `weights_only=True` in `load_policy_checkpoint()`, and update `marl/infer.py:36` error string.
  - `marl/workers.py`, `scripts/train.py`: annotate `sublane: bool | str = False`.
  - `scripts/fit_clearance.py`: extract `prune_active_by_approach()` tracking vehicles per `(jid, approach)` instead of global `incoming`.
  - `scripts/evaluate_v2.py`: compute `len(corridor_active | wrapper_active)` for `priority_junction_steps`.
  - `scripts/final_report.py`: verify `if a not in data or b not in data: continue`.
  - `scripts/walkthrough.py` & `scripts/export_walkthrough.py`: inline minimal HTML/canvas renderer inside `scripts/walkthrough.py` (decoupled from retired `backend/compare.html`), escape `</script>`, cross-platform Chrome resolution (`shutil.which` + Windows fallback), temp-dir cleanup, `Content-Length` check, `browser.wait()`.

- [ ] **Step 4: Run `python -m unittest scripts.test_bugfixes scripts.test_phase1 scripts.test_phase2 scripts.test_corridor`**
Expected: `OK` (all tests pass).

---

### Task 2: Unified Controller Catalog & Live Multi-Model Factory (`backend/protocol.py`, `backend/controllers.py`)

**Files:**
- Modify: `backend/protocol.py`
- Create: `backend/controllers.py`
- Test: `scripts/test_protocol_catalog.py` (create)

**Interfaces:**
- Consumes: `env.traffic_env.TrafficEnv`, `env.sublane` (`MODEL`, `DIM`, `augment`, `features`, `cohort`, `predictors`), `env.corridor` (`Corridor`, `P3`, `GRAPH`), `baselines.*`, `backend.preemption.LivePreemptionWrapper`, `marl.infer.MARLController`.
- Produces:
  - `backend.protocol.CONTROLLER_SPECS: tuple[ControllerSpec, ...]`
  - `backend.protocol.controller_catalog() -> list[dict[str, Any]]`
  - `backend.protocol.available_controllers() -> list[str]`
  - `backend.protocol.is_preemption_controller(controller_name: str) -> bool`
  - `backend.protocol.resolve_controller_id(raw_name: str) -> str | None`
  - `backend.controllers.create_controller(name: str, env: TrafficEnv, live_mode: bool = True) -> BaseController`
  - `backend.controllers.extract_clearance_telemetry(env: TrafficEnv, weights: np.ndarray | None) -> dict[str, dict[str, dict[str, float]]]`

- [ ] **Step 1: Write failing tests in `scripts/test_protocol_catalog.py`**

```python
import unittest
from backend.protocol import (
    controller_catalog, available_controllers, is_preemption_controller, resolve_controller_id
)
from backend.controllers import create_controller
from env.traffic_env import TrafficEnv

class ProtocolCatalogTests(unittest.TestCase):
    def test_no_phase_word_in_catalog_labels(self):
        cat = controller_catalog()
        self.assertGreaterEqual(len(cat), 15)
        for item in cat:
            self.assertNotIn("phase", item["label"].lower())

    def test_aliases_resolve_cleanly(self):
        self.assertEqual(resolve_controller_id("p3_ippo"), "corridor")
        self.assertEqual(resolve_controller_id("max_pressure"), "maxpressure")
        self.assertTrue(is_preemption_controller("corridor"))
        self.assertTrue(is_preemption_controller("p4_mappo"))
        self.assertFalse(is_preemption_controller("mappo"))

    def test_live_switching_across_all_obs_dims(self):
        env = TrafficEnv(scenario="amb_multi_junction", seed=0, split="multi_amb", horizon=40)
        try:
            obs, info = env.reset()
            for cid in ("fixed", "p2_ippo_live", "corridor", "p4_mappo", "p5_ippo", "mappo_preempt"):
                ctrl = create_controller(cid, env=env)
                ctrl.reset()
                acts = ctrl.act(obs, info)
                obs, _, _, info = env.step(acts)
                self.assertEqual(info["invalid_actions"], 0)
        finally:
            env.close()
```

- [ ] **Step 2: Run `python -m unittest scripts.test_protocol_catalog` to verify failure**
Expected: FAIL (`controller_catalog`, `backend.controllers` not found).

- [ ] **Step 3: Implement `backend/protocol.py` and `backend/controllers.py`**
  - In `backend/protocol.py`: define `ControllerSpec` dataclass (`id`, `label`, `category`, `aliases`, `required_paths`, `preemption`, `corridor`, `clearance`, `sublane_mode`) for all 17 controllers from Spec Section 2 (`fixed`, `actuated`, `maxpressure`, `ippo`, `ippo_coop`, `mappo`, `ippo_live`, `ippo_coop_live`, `mappo_preempt`, `p2_ippo_live`, `p2_ippo_coop_live`, `p2_mappo_live`, `corridor`, `p3_ippo_coop`, `p3_mappo`, `p4_mappo`, `p5_ippo`). Implement `available_controllers()`, `controller_catalog()`, `is_preemption_controller()`, `controller_assets_ready(cid)`, `resolve_controller_id()`, and fix `parse_client_command()` to validate `controller_assets_ready(canonical)` for *any* controller.
  - In `backend/controllers.py`: implement `LiveExtendedController` (a clean generalization of `LiveCorridor` supporting `sublane=True` `195`-dim, `corridor`/`p3_*`/`p5_*` `211`-dim, and `graph` `319`-dim policies inside a standard `107`-dim `TrafficEnv`, tracking per-approach `clearances` forecasts, resetting `LivePreemptionWrapper` + `env._preemption` on `reset()` / `reset_preemption_state()`), and `create_controller()` wrapping `FixedTimeController`, `ActuatedController`, `MaxPressureController`, `AntiStarvationGuard(MARLController)` (`ippo`/`ippo_coop`/`mappo`), `LivePreemptionWrapper` (`*_live`/`mappo_preempt`), and `LiveExtendedController` (`p2_*`, `corridor`, `p3_*`, `p4_mappo`, `p5_ippo`).

- [ ] **Step 4: Run `python -m unittest scripts.test_protocol_catalog`**
Expected: `OK`.

---

### Task 3: Live Server, Worker Telemetry & `/compare` Redirect (`backend/sim_process.py`, `backend/server.py`, `run_demo.py`)

**Files:**
- Modify: `backend/sim_process.py`
- Modify: `backend/server.py`
- Modify: `run_demo.py:170-205`
- Delete: `backend/compare.html`
- Test: `scripts/test_server_corridor.py` (create)

**Interfaces:**
- Consumes: `backend.protocol` (`controller_catalog`, `is_preemption_controller`), `backend.controllers` (`create_controller`, `LiveExtendedController`).
- Produces:
  - `GET /status` includes `"controller_catalog"`
  - `wire_tick` includes `"corridor"` and `"clearances"`
  - `GET /compare` returns `200 OK` HTML redirect to `${AICUXORA_FRONTEND_URL}/?duel=1` (and serves `frontend/dist` fallback if present and env var unset).

- [ ] **Step 1: Write failing tests in `scripts/test_server_corridor.py`**

```python
import unittest
from fastapi.testclient import TestClient
from backend.server import app, _sanitize_preemption
from backend.sim_process import _build_ambulance_telemetry, _WorkerState
from backend.controllers import create_controller
from env.traffic_env import TrafficEnv

class ServerCorridorTests(unittest.TestCase):
    def test_sanitize_preemption_allows_corridor_and_sublane_live(self):
        enabled, jns = _sanitize_preemption({"controller": "corridor", "preempted_junctions": [{"junction_id": "J1"}]})
        self.assertTrue(enabled)
        self.assertEqual(len(jns), 1)

    def test_status_and_compare_redirect(self):
        with TestClient(app) as client:
            st = client.get("/status").json()
            self.assertIn("controller_catalog", st)
            for item in st["controller_catalog"]:
                self.assertNotIn("phase", item["label"].lower())
            resp = client.get("/compare")
            self.assertEqual(resp.status_code, 200)
            self.assertIn("?duel=1", resp.text)
            self.assertNotIn("Corridor lab", resp.text)
```

- [ ] **Step 2: Run `python -m unittest scripts.test_server_corridor` to verify failure**
Expected: FAIL (`_sanitize_preemption` returns `False` for `corridor`; `compare` returns old `Corridor lab`).

- [ ] **Step 3: Update `backend/sim_process.py`, `backend/server.py`, `run_demo.py`, and remove `backend/compare.html`**
  - `backend/sim_process.py`:
    - Use `create_controller(name, env=env)` inside `_create_controller`.
    - Fix `_preemption_state()` and `_build_ambulance_telemetry()` using `is_preemption_controller(state.controller_name)` and routing through `ctrl.live_preempt.tracker` (matching `LiveExtendedController` / `LivePreemptionWrapper`) so `received_priority` is accurately flagged.
    - Expose `"corridor": ctrl.corridor_details` and `"clearances": ctrl.clearance_details` in `_build_tick_payload()` (plus compute clearances cleanly for `p2_*` too).
    - Reset `env._preemption`, `ctrl.reset_preemption_state()`, and `state.amb_tracker.reset()` cleanly in `_apply_controller_switch()`, catching `(ValueError, FileNotFoundError)`.
  - `backend/server.py`:
    - Replace all `== "mappo_preempt"` checks (`108, 147, 310`) with `is_preemption_controller()`.
    - Forward `"corridor": latest_tick.get("corridor", {})` and `"clearances": latest_tick.get("clearances", {})` inside `wire_tick` in `_pump_frames()`.
    - Include `"controller_catalog": controller_catalog()` in `GET /status`.
    - Delete `backend/compare.html`; update `GET /compare` to return `200 OK` HTML redirecting immediately to `${AICUXORA_FRONTEND_URL}/?duel=1` (with `frontend/dist` static mount fallback if built and `AICUXORA_FRONTEND_URL` unset).
  - `run_demo.py`: pass `AICUXORA_FRONTEND_URL = f"http://127.0.0.1:{frontend_port}"` to backend process env.

- [ ] **Step 4: Run `python -m unittest scripts.test_server_corridor`**
Expected: `OK`.

---

### Task 4: Live 3D Duel Lockstep Backend (`backend/compare.py`, `scripts/test_final.py`)

**Files:**
- Modify: `backend/compare.py`
- Modify: `scripts/test_final.py`

**Interfaces:**
- Consumes: `backend.protocol` (`resolve_controller_id`, `controller_assets_ready`, `is_preemption_controller`), `backend.controllers` (`create_controller`), `env.traffic_env.TrafficEnv`.
- Produces:
  - `/ws/compare` init config: `{"left": str, "right": str, "scenario": str, "seed"?: int}` (accepts legacy `base`/`case` aliases)
  - `/ws/compare` frame pair `[left_frame, right_frame]` where each frame has `{t, controller, label, label_short, vehicles, signals, metrics, wait, preemption_enabled, preempted_junctions, ambulances, ambulance_routes, corridor, clearances, subframes, done}`
  - Structured errors `{"type": "error", "message": str}`.

- [ ] **Step 1: Update `scripts/test_final.py` with failing regression tests (new 3D schema + mutual exclusion + `p2_ippo_live` + Origin)**
  - Test `left="p2_ippo_live", right="corridor", case="amb_multi_junction"` → asserts `t == 5 * i`, `len(subframes) == 5`, `vehicles`/`signals`/`clearances`/`corridor` present on ticks.
  - Test `left="mappo_preempt", right="p4_mappo", case="amb_conflicting"` → asserts `preemption_enabled` and `corridor` present.
  - Test `left="corridor", right="p3_ippo"` (canonical duplicate) → asserts `{"type": "error"}` returned and connection rejected.
  - Test missing `stress` file or invalid `Origin` header → asserts rejected cleanly without hang.

- [ ] **Step 2: Run `python -m scripts.test_final` to verify failure**
Expected: FAIL (`p2_ippo_live` crashes, `subframes` missing, duplicate `corridor`/`p3_ippo` not rejected).

- [ ] **Step 3: Implement hardened 3D `backend/compare.py`**
  - Define curated `DUEL_SCENARIOS` mapping across `multi_amb` (`seed=0`, `horizon=600`), `peak` (`seed=200`, `horizon=1800`), `test` (`seed=100`, `horizon=1800`), and `stress` (`seed=300`, `horizon=900`), resolving exact route file path up front and failing cleanly with `{"type": "error"}` if missing.
  - Resolve `left`/`right` via `resolve_controller_id()` (defaulting `base -> left`, `right="corridor"` if legacy keys passed); reject `left == right`, unknown IDs, or missing checkpoints before spawning processes.
  - Inside `side()`: instantiate `TrafficEnv` (`sublane=False`, using unified `backend.controllers.create_controller` so all 17 controllers—including `mappo_preempt` via `LivePreemptionWrapper` + `AntiStarvationGuard`, `p2_*`, `corridor`, `p4_mappo`, `p5_ippo`—match Single 3D View identically!). Record all 5 `1 s` `on_tick` snapshots per `5 s` `step()` as `subframes` (`{t, vehicles, signals, kpis, ambulances, ambulance_routes, preempted_junctions, corridor, clearances}`), preserving outer `t = env.sim_time`.
  - In `compare(ws)`:
    - Validate WS `Origin` header (`localhost`, `127.0.0.1`, or empty/missing in local TestClient).
    - Validate JSON `isinstance(config, dict)`, catch `(asyncio.TimeoutError, TimeoutError, json.JSONDecodeError, KeyError, TypeError, WebSocketDisconnect, EOFError, BrokenPipeError)`.
    - Add session ceiling (`900 s`).
    - On worker startup failure or mid-run crash, close `child` pipes cleanly and send error JSON to WS.
    - In `finally`: send `"end"` best-effort, `proc.terminate()`, `await asyncio.to_thread(proc.join, 2)`, `proc.kill()` if still alive, `join(1)`, and close `pipe` ONLY after worker threads/processes stop.

- [ ] **Step 4: Run `python -m scripts.test_final`**
Expected: PASS (`exit 0`).

---

### Task 5: Shared 3D City Pane Factory & 3D Prediction Beacons (`frontend/src/types.ts`, `frontend/src/scene/city.ts`, `frontend/src/ui/cityPane.ts`, `frontend/src/ui/replayView.ts`, `frontend/vite.config.ts`)

**Files:**
- Modify: `frontend/vite.config.ts`
- Modify: `frontend/src/types.ts`
- Modify: `frontend/src/scene/city.ts`
- Create: `frontend/src/ui/cityPane.ts`
- Modify: `frontend/src/ui/replayView.ts`

**Interfaces:**
- Consumes: `buildCityScene`, `VehicleManager`.
- Produces:
  - `city.updateCorridorVisuals(corridor?: Record<string, CorridorJunctionDetail>, preempted?: Array<PreemptedJunctionInfo | string>): void`
  - `cityPane.createSyncedCityPane(canvas: HTMLCanvasElement, network: NetworkPayload): CityPaneInstance`
  - `cityPane.disposeSyncedCityPane(pane: CityPaneInstance): void`
  - `cityPane.resizeCityPane(pane: CityPaneInstance): void`
  - `cityPane.syncPaneCameras(a: CityPaneInstance, b: CityPaneInstance): () => void`

- [ ] **Step 1: Add `/compare` Vite proxy rule in `frontend/vite.config.ts`**

- [ ] **Step 2: Expand `frontend/src/types.ts`**
  - Add `ControllerCatalogEntry`, `CorridorRequest`, `CorridorJunctionDetail`, `ApproachClearanceForecast`, `DuelSubframe`, `DuelFrame`, `DuelErrorMessage`, and extend `ControllerName`, `StatusPayload`, and `TickMessage` (`clearances?`).

- [ ] **Step 3: Add 3D junction reservation rings & approach chevrons in `frontend/src/scene/city.ts`**
  - Create per-junction 3D ring + approach-direction arrow meshes around `J1`–`J6` (`y = 0.08`), updated cleanly by `updateCorridorVisuals()`:
    - Hidden when idle (`POLICY` and no reservations).
    - Thin pulsing teal ring when `WATCH`.
    - Bright cyan double ring + pointing chevron when `PRE-CLEAR` (`forced !== null`).
    - Pulsing amber-red alert ring when `PRIORITY` (`direct === true` or junction in `preempted`).
  - Animate beacon pulse inside `pulseEffects(nowMs)` and dispose all new geometries/materials cleanly in `dispose()`.

- [ ] **Step 4: Extract `frontend/src/ui/cityPane.ts` and refactor `replayView.ts`**
  - Move `ReplayPaneInstance` / `createPane` cleanly into reusable `cityPane.ts` (including `disposeSyncedCityPane`, `resizeCityPane`, ground-clamped `OrbitControls`, `minDistance = 12`, `maxDistance = 420`, camera sync helper, and subtle HUD camera helpers for `focusOverview` / `followAmbulance`). Update `replayView.ts` to use `cityPane.ts`.

- [ ] **Step 5: Run TypeScript check (`npx.cmd tsc --noEmit`)**
Expected: `exit 0`.

---

### Task 6: Responsive Uncluttered HUD & Single 3D AI Prediction Integration (`frontend/index.html`, `frontend/src/style.css`, `frontend/src/main.ts`)

**Files:**
- Modify: `frontend/index.html`
- Modify: `frontend/src/style.css`
- Modify: `frontend/src/main.ts`

**Interfaces:**
- Consumes: `StatusPayload.controller_catalog`, `TickMessage.corridor`, `TickMessage.clearances`, `city.updateCorridorVisuals`.
- Produces: Clean UTF-8 `main.ts`, 3-tab sidebar (`Controls` | `AI Watch` | `Junctions`), mobile drawer toggle, clean model labels without `"Phase"`, `Live 3D Duel` launch trigger, pauseable main render loop during overlays.

- [ ] **Step 1: Fix encoding & rebuild `frontend/index.html` + `frontend/src/style.css`**
  - Replace top-bar `<a href=".../compare">Live duel</a>` with `<button id="btn-duel-mode" class="btn btn-accent">Live 3D Duel</button>`.
  - Add mobile/compact `<button id="btn-toggle-drawer" class="btn drawer-toggle">Menu</button>` for `< 980px` screens.
  - Replace stacked `#left-panel` content with clean 3-tab navigation (`Controls` | `AI Watch <span id="watch-count-badge">` | `Junctions`):
    - `Controls`: 4 quick-pick buttons (`Fixed-Time`, `Actuated`, `IPPO Corridor`, `MAPPO + Priority`) + categorized `<select id="controller-select">` listing every controller from `/status.controller_catalog` with clean names (zero `"Phase"`), plus Scenario/Seed/Reset + Spawn Ambulance.
    - `AI Watch`: Compact scrollable cards showing active junction prediction messages (`PRIORITY` / `PRE-CLEAR` / `WATCH` + ETA vs Queue clear s) and per-approach clearance forecast bars when available, plus a calm empty state.
    - `Junctions`: Existing clickable `J1–J6` phase cards.
  - Add `.duel-overlay`, `.duel-grid`, `.duel-pane`, responsive `@media` breakpoints (`<= 1100px`, `<= 980px`, `<= 700px`) for uncluttered desktop and mobile viewing.

- [ ] **Step 2: Update `frontend/src/main.ts` cleanly as UTF-8**
  - Replace literal `0xB7` byte (`line 636`) and ensure 100% valid UTF-8.
  - Populate quick buttons + `#controller-select` dynamically from `/status` `controller_catalog` and handle `set_controller` with full epoch locking across both quick pills and dropdown.
  - Wire 3-tab switching (`Controls` / `AI Watch` / `Junctions`) and responsive drawer toggle.
  - Connect `msg.corridor`, `msg.clearances`, `msg.preempted_junctions` to:
    1. `city?.updateCorridorVisuals(msg.corridor, preempted)`
    2. `city?.updateAmbulanceRoutes(..., (preemptionEnabled && (preempted.length > 0 || hasActiveCorridor)))`
    3. Clean scannable cards in `#ai-watch-list` + live badge count on `AI Watch`.
  - Pause main 3D renderer while `duelCtrl?.isActive() || replayCtrl?.isActive()`.

- [ ] **Step 3: Verify UTF-8 validity + `npx.cmd tsc --noEmit`**
Expected: Python UTF-8 decode across all `frontend/src/**/*.ts` succeeds and `tsc` exits `0`.

---

### Task 7: Live 3D Duel Overlay (`frontend/src/ui/duelView.ts`, `frontend/src/main.ts`)

**Files:**
- Create: `frontend/src/ui/duelView.ts`
- Modify: `frontend/src/main.ts`

**Interfaces:**
- Consumes: `cityPane.ts`, `types.ts` (`ControllerCatalogEntry`, `DuelFrame`), `/ws/compare`.
- Produces: `LiveDuelController` (`open(catalog, preferredLeft?, preferredRight?)`, `close()`, `isActive()`, `resize()`, `tickRender()`).

- [ ] **Step 1: Implement `frontend/src/ui/duelView.ts`**
  - Renders Left and Right 3D Indian city panes via `createSyncedCityPane`, linked with `syncPaneCameras`.
  - Populates Left and Right `<select>` dropdowns from the exact same `catalog` (`available === true` enabled), enforcing **mutual exclusion**: updating either dropdown marks the other side's active selection `<option disabled>` and automatically prevents matching IDs; changing either side resets cleanly and starts the lockstep `/ws/compare` stream with the newly selected pair.
  - Auto-steps lockstep SUMO over WS, enqueues each frame's `5 × 1 s` `subframes`, plays them smoothly through `VehicleManager.pushTick` + `city.updateSignals` + `city.updateCorridorVisuals` + `city.updateAmbulanceRoutes` + `pulseEffects` at `0.5x–5.0x` (`1.0x = 1 sim-s/wall-s`).
  - Supports **Play/Pause**, **Overview (Synced)**, **Follow Amb** (tracks chosen ambulance in sync across both cities!), **Dispatch W→E**, **Dispatch Two**, **Scenario + Seed**, and toggleable compact **AI Watch** prediction popover per pane.
  - Highlights leading `Wait` and `Amb Delay` delta comparison cleanly in the summary/pane strip.
  - On `close()` or `beforeunload`, closes WS cleanly and pauses/frees frame buffers.

- [ ] **Step 2: Wire `LiveDuelController` and `/?duel=1` deep-link in `frontend/src/main.ts`**

- [ ] **Step 3: Run `npx.cmd tsc --noEmit` and `npm run build` in `frontend/`**
Expected: Both exit `0` with zero TypeScript or Vite bundling errors.

---

### Task 8: Final Verification, Browser Proof & Safety Audit

**Files:** None modified (read-only checks & live verification).

- [ ] **Step 1: Run all backend Python test suites & UTF-8 checks**
```powershell
.venv\Scripts\python.exe -m unittest scripts.test_bugfixes scripts.test_protocol_catalog scripts.test_server_corridor scripts.test_phase1 scripts.test_phase2 scripts.test_corridor
.venv\Scripts\python.exe -m scripts.test_final
```
Expected: All unit tests and `test_final` exit `0`.

- [ ] **Step 2: Run TypeScript + Vite production build**
```powershell
cd frontend; npx.cmd tsc --noEmit; npm.cmd run build
```
Expected: Both exit `0`.

- [ ] **Step 3: Live 3D Browser Verification (`run_demo.py` + `browser` subagent)**
  - Restart `run_demo.py --no-browser` and inspect `http://127.0.0.1:5173/` cleanly:
    - Confirm Single 3D City shows zero `"Phase"` labels, `AI Watch` tab updates live predictions/clearances, 3D junction reservation rings & `Preemption ACTIVE` banner appear properly.
    - Open **Live 3D Duel** (and verify `http://127.0.0.1:8000/compare` redirects into 3D Duel), confirm two 3D cities render vehicles/signals smoothly, verify mutual exclusion between Left and Right dropdowns, dispatch an ambulance across both 3D cities, test mobile/narrow responsive width (`~768px`), and confirm zero console/WS errors.
