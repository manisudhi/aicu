# Live 3D and Scenario-Cap Fix Report

Date: 2026-12-26

## Diagnosis

The Live 3D renderer was receiving a valid stream, but the running SUMO world had accumulated vehicles from previous scenario states. The observed status reached approximately 1,669 active vehicles while the intended scenario cap was 700. Junctions consequently reported 100% stress/spillback and many ambulances were simultaneously marked preempted. This made the viewer appear broken; it was primarily a live-world reset/injection problem rather than a Three.js model-loading problem.

The scenario director also incorrectly kept synthetic burst injection enabled after switching away from `spillback_stress`. Therefore, switching to Peak, Mixed, or Light Traffic could continue adding vehicles using the previous dynamic mode.

## Requested caps implemented

| Scenario | Active cap | Injection schedule |
|---|---:|---|
| Spillback Stress | 500 | 5 vehicles every 20 seconds |
| Peak | 300 | Existing non-spillback demand; cap advertised/enforced by director headroom |
| Mixed Traffic | 200 | Existing non-spillback demand; cap advertised/enforced by director headroom |
| Light Traffic (`cars_light`) | 100 | Existing non-spillback demand; cap advertised/enforced by director headroom |

The scenario subtitles and director metadata now expose these values to the UI.

## Code corrections

### `backend/scenario_director.py`

- Updated the four profile caps.
- Changed Spillback Stress from `10 vehicles / 5 seconds` to `5 vehicles / 20 seconds`.
- Corrected `ScenarioDirector.switch()` so only `spillback_stress` enables dynamic burst injection.

### `backend/v2_live.py`

- Scenario switching now starts a fresh SUMO environment using the selected route and seed.
- Clears sensor state, world-state state, passenger/ambulance wait accumulators, and the policy recurrent state.
- Reinitializes the controller against the new environment.
- Prevents vehicles from the previous scenario from surviving a scenario switch and exceeding the new cap.

## Verification performed

- `backend/scenario_director.py` and `backend/v2_live.py` compile successfully.
- Confirmed profile values programmatically:

```text
spillback_stress = cap 500, interval 20.0 s, burst 5
peak             = cap 300
mixed            = cap 200
cars_light       = cap 100
```

- Confirmed switching from Spillback Stress to Peak results in `dynamic_mode=False`.
- Frontend `npm run build` completed successfully with TypeScript and Vite.
- The Phase-6 preview checkpoint loads successfully on CUDA and reports 216,000 decisions, 3,600 updates, and 2 epochs.

## Required restart

The old backend process must be stopped and restarted once because it still contains the previous in-memory SUMO world and old Python code:

```powershell
Set-Location E:\Smart_Traffic_india
& .\.venv\Scripts\python.exe run_demo.py --v2
```

After opening the viewer, reset or switch to a scenario and confirm `/status` shows a fresh simulation, a reasonable active-vehicle count, and no permanent 100% stress caused by an inherited world.

## Scope note

The caps are wired through the live scenario director and its admission/headroom logic. They govern the synthetic dynamic injector directly. Existing static SUMO demand files are still governed by their route-demand definitions; if strict hard caps must also terminate already-loaded static demand, that requires a separate policy decision because removing active vehicles changes trip accounting.

