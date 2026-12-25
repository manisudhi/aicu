# AICUXORA PS-03 Technical Audit Report

**Audit scope:** Repository, ML checkpoints, SUMO environment, backend/WebSocket integration, Three.js frontend, live demo video, and independent stress tests.

**Overall judge score:** **5.5/10**

## Executive verdict

The project is a working prototype with a strong visual layer and a meaningful MARL traffic-control concept. However, it is not yet competition-ready for a technically strict judge because the isolated ambulance-safety logic passes while the integrated SUMO safety scenarios fail.

The most important claim to fix is end-to-end signal safety. The current tests show that the real simulation can produce conflicting green movements even though the scheduler unit tests pass.

## Evidence summary

| Area | Result |
|---|---|
| Frontend production build | Pass |
| Basic model inference | Pass |
| Short multi-controller evaluation | Pass |
| Report generation | Pass |
| Isolated emergency scheduler | Pass |
| Live SUMO emergency safety | Fail |
| Network topology verification | Fail |
| Model/action phase compatibility tests | Fail |
| Backend controller catalog consistency | Fail |
| Backend scenario catalog consistency | Fail |

## Critical findings

### 1. Integrated signal safety is failing

The regression suite reported **11/17 tests passed**. All six live SUMO ambulance scenarios failed with approximately 1,050–1,095 conflicting-green ticks per scenario:

- `amb_compatible`
- `amb_conflicting`
- `amb_three_plus`
- `amb_bus_blocked`
- `amb_spillback`
- `amb_multi_junction`

This indicates a mismatch between the logical emergency scheduler and the actual SUMO signal state. Likely areas include SUMO link indices, the foes matrix, generated TLS states, logical phase IDs, and signal-state-string mapping.

Relevant files:

- `baselines/emergency.py`
- `env/traffic_env.py`
- `scripts/test_regression_suite.py`

This is the highest-priority blocker because it directly affects the project’s safety claim.

### 2. Network generation and smoke-test expectations disagree

The network generator reported success, but `smoke_phase1.py` failed:

```text
Expected 24 pocket edges (4 per junction), got 0
```

The generated network does not satisfy the topology contract expected by the verification test. The success message from the generator is therefore not sufficient evidence that the intended road layout was produced.

Relevant file: `scripts/smoke_phase1.py`

### 3. Phase configuration is inconsistent

The current configuration uses:

```python
NUM_PHASES = 8
```

But parts of the project and older smoke tests still assume four phases. `smoke_phase4.py` failed with:

```text
The size of tensor a (4) must match the size of tensor b (8)
```

This creates a risk of stale tests, incompatible checkpoints, or incorrect action masks in older integration paths.

Relevant files:

- `env/config.py`
- `marl/model.py`
- `scripts/smoke_phase4.py`

### 4. Backend catalogs are out of sync

The backend catalog tests failed because the API-reported scenarios and available controllers did not exactly match the expected catalogs:

```text
assert set(st["scenarios"]) == set(ALL_SCENARIOS)
assert set(st["available_controllers"]) == set(ALL_MODES)
```

This can cause the frontend to show options that the backend cannot actually execute, or hide valid options. It is particularly risky during a live jury demonstration.

Relevant files:

- `backend/protocol.py`
- `scripts/smoke_phase3.py`
- `scripts/smoke_phase5.py`

### 5. Model performance is demonstrated, but not yet proven robustly

Positive evidence:

- Checkpoints load successfully.
- Inference action selection matches the lower-level implementation.
- The short evaluation completed for all seven controllers.
- No deadlocked runs were reported in the short evaluation.
- The reported held-out metrics show meaningful improvements for the MARL controllers, especially `MAPPO+Preempt`.

However, the evidence needs qualification because the complete test suite is not green, integrated safety checks fail, and the working tree contains many modified checkpoints, route files, network files, and generated artifacts.

The models are performing in simulation, but the current evidence is not sufficient to claim dependable deployment or guaranteed safety.

## 3D viewer audit

The frontend production build passed:

```text
tsc + vite build: PASS
```

The provided demo video showed:

- Approximately 34 FPS.
- Working chase-camera traffic visualization.
- Moving vehicles and a functioning Three.js scene.
- Lighting/time-of-day controls.

Observed weaknesses:

- The lead vehicle is severely overexposed by headlights and bloom.
- Buildings appear relatively simple or placeholder-like in the captured view.
- Traffic density appears sparse compared with the claimed rush-hour scenario.
- The relationship between signal decisions and vehicle behavior is not immediately obvious.
- The visual experience emphasizes rendering more than measurable AI improvement.
- The main view does not strongly explain why the controller made a particular decision.

Relevant file: `frontend/src/main.ts`

## Stress testing performed

The audit included tests beyond a simple build or existing happy path:

- Regression suite.
- Live ambulance scenarios.
- Network-generation smoke test.
- Phase timing and conflict test.
- Checkpoint reload test.
- Random action-mask/model stress test.
- Backend controller catalog checks.
- Backend scenario catalog checks.
- Frontend TypeScript/Vite production build.
- Short multi-controller evaluation.
- Report-generation test.
- Video inspection of the 3D demo.

## Judge assessment

### Strengths

- Ambitious and relevant PS-03 problem selection.
- Complete architecture spanning SUMO, MARL, backend streaming, and 3D visualization.
- Multiple controllers and baselines are included.
- The project includes held-out scenarios and evaluation tooling.
- Ambulance priority and corridor coordination are strong differentiators.
- The frontend is visually presentable and builds cleanly.

### Weaknesses

- Integrated safety invariant is currently violated.
- Test suite has multiple failures caused by stale or inconsistent contracts.
- Results are not yet independently reproducible from a clean final state.
- The ML improvement is not explained sufficiently through ablations.
- The 3D demo does not make the AI’s causal impact obvious.
- The project lacks real-world traffic-data validation.

## Required fixes before submission

1. Fix the SUMO signal-conflict issue first.
2. Make the phase count consistent across configuration, environment, checkpoints, tests, and frontend.
3. Make backend and frontend catalogs derive from one authoritative source.
4. Repair the network smoke test or update the generator’s topology contract.
5. Add an end-to-end invariant test that proves every simulation tick has no conflicting green links.
6. Reduce headlight and bloom exposure in the 3D renderer.
7. Add a visible AI explanation panel showing phase choice, ambulance priority, queue pressure, and estimated benefit.
8. Freeze one final checkpoint, network, demand set, and configuration package.
9. Re-run the full evaluation from a clean checkout.
10. Report mean, standard deviation, sample count, and baseline improvement for every major metric.

## Final recommendation

Do not spend the remaining time only on visual polish. First repair and demonstrate the integrated safety invariant. Then clean the phase/catalog contracts, reproduce the final metrics from a clean state, and improve the demo so the jury can immediately see what the AI decided and what measurable benefit it produced.

The project has a strong foundation, but a technically focused judge can currently challenge the central safety claim using the project’s own live-engine tests.
