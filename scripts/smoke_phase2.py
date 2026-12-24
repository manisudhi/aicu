"""Phase 2 smoke test: verify timing, safety, determinism, APIs, and all 3 baselines."""

from __future__ import annotations

import json
import random
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from baselines.actuated import ActuatedController  # noqa: E402
from baselines.fixed_time import FixedTimeController  # noqa: E402
from baselines.max_pressure import MaxPressureController  # noqa: E402
from env.config import (  # noqa: E402
    ALL_RED_DURATION,
    JUNCTIONS,
    MAX_GREEN,
    MIN_GREEN,
    NET_PATH,
    NUM_PHASES,
    OBS_DIM,
    SCENARIOS,
    STATE_DIM,
    TLS_PHASES_PATH,
    YELLOW_DURATION,
)
from env.traffic_env import TrafficEnv  # noqa: E402

EXPECTED_METRIC_KEYS = {
    "avg_passenger_wait",
    "ambulance_delay",
    "corridor_time",
    "avg_queue",
    "max_queue",
    "queue",
    "throughput",
    "backlog",
    "teleports",
}


def _load_conflict_matrix() -> dict[str, list[str]]:
    root = ET.parse(NET_PATH).getroot()
    matrix: dict[str, list[str]] = {}
    for jid in JUNCTIONS:
        j_elem = root.find(f'.//junction[@id="{jid}"]')
        assert j_elem is not None, f"Missing junction {jid} in {NET_PATH}"
        reqs = sorted(j_elem.findall("request"), key=lambda r: int(r.attrib["index"]))
        matrix[jid] = [r.attrib["foes"] for r in reqs]
    return matrix


def _assert_no_conflict(jid: str, state: str, foes_list: list[str]) -> None:
    n = len(state)
    green_idx = [i for i, ch in enumerate(state) if ch in ("G", "g")]
    for i in green_idx:
        foes = foes_list[i]
        for j in green_idx:
            if i == j:
                continue
            if foes[n - 1 - j] == "1":
                raise AssertionError(
                    f"Conflict at {jid}: link {i} and {j} green together in state={state}"
                )


def _assert_obs_and_state(obs: dict[str, np.ndarray], state: np.ndarray) -> None:
    assert set(obs.keys()) == set(JUNCTIONS)
    for jid in JUNCTIONS:
        vec = obs[jid]
        assert vec.shape == (OBS_DIM,), f"{jid} obs shape {vec.shape} != ({OBS_DIM},)"
        assert np.all(np.isfinite(vec)), f"{jid} obs has NaN or inf"
    assert state.shape == (STATE_DIM,), f"state shape {state.shape} != ({STATE_DIM},)"
    assert np.all(np.isfinite(state)), "global_state has NaN or inf"


def test_timing_safety_and_conflicts(tls_meta: dict, foes_matrix: dict) -> None:
    print("[TEST 1] Timing (3s yellow, 2s all-red), min/max green, and conflict freedom...")
    env = TrafficEnv(scenario="mixed", seed=0, horizon=200, split="train")
    tick_states: list[dict[str, str]] = []

    def on_tick(e: TrafficEnv) -> None:
        snap = e.snapshot()
        tick_states.append({j: snap["signals"][j]["state"] for j in JUNCTIONS})
        for j in JUNCTIONS:
            _assert_no_conflict(j, snap["signals"][j]["state"], foes_matrix[j])

    env.set_tick_callback(on_tick)
    try:
        obs, info = env.reset()
        _assert_obs_and_state(obs, env.global_state())

        # Step 1 (t: 0->5): min_green not met -> trying to switch should be masked & counted
        obs, rewards, done, info = env.step({j: 1 for j in JUNCTIONS})
        assert info["invalid_actions"] == 6, (
            f"Expected 6 invalid actions during min_green, got {info['invalid_actions']}"
        )
        assert all(info["current_phase"][j] == 0 for j in JUNCTIONS)
        _assert_obs_and_state(obs, env.global_state())
        assert "reward_terms" in info and "local_rewards" in info

        # Step 2 (t: 5->10): still phase 0 green; after this step time_in_phase == 10 (switchable!)
        obs, _, _, info = env.step({j: 0 for j in JUNCTIONS})
        assert all(info["action_mask"][j][1] for j in JUNCTIONS)

        # Step 3 (t: 10->15): switch J1 from 0 -> 1, keep others at 0
        before_len = len(tick_states)
        actions = {j: (1 if j == "J1" else 0) for j in JUNCTIONS}
        obs, _, _, info = env.step(actions)
        step_ticks = tick_states[before_len:]
        assert len(step_ticks) == 5, f"Expected 5 substeps, got {len(step_ticks)}"

        j1_yellow = tls_meta["tls"]["J1"]["yellow_states"]["0"]
        j1_all_red = tls_meta["tls"]["J1"]["all_red"]
        j1_new_green = tls_meta["tls"]["J1"]["green_states"]["1"]
        j1_seq = [t["J1"] for t in step_ticks]
        assert j1_seq[:YELLOW_DURATION] == [j1_yellow] * YELLOW_DURATION, (
            f"Expected {YELLOW_DURATION}s yellow for J1, got {j1_seq}"
        )
        assert j1_seq[YELLOW_DURATION : YELLOW_DURATION + ALL_RED_DURATION] == [j1_all_red] * ALL_RED_DURATION, (
            f"Expected {ALL_RED_DURATION}s all-red for J1, got {j1_seq}"
        )
        # New green starts at end of step
        assert env.snapshot()["signals"]["J1"]["state"] == j1_new_green
        assert info["current_phase"]["J1"] == 1
        assert info["time_in_phase"]["J1"] == 0.0
        # Other junctions unaffected (remained green on phase 0)
        j2_green0 = tls_meta["tls"]["J2"]["green_states"]["0"]
        assert all(t["J2"] == j2_green0 for t in step_ticks)

        # Verify max_green forces switch (keep J2 on phase 0 until time_in_phase >= 60)
        while info["time_in_phase"]["J2"] < MAX_GREEN:
            obs, _, _, info = env.step({j: info["current_phase"][j] for j in JUNCTIONS})
        assert not info["action_mask"]["J2"][0], "Expected J2 phase 0 to be masked at max_green"
        assert any(info["action_mask"]["J2"]), "At least one action must always be valid"

        # Verify random actions always obey min_green and max_green
        rng = random.Random(42)
        env.reset()
        _, info = env.reset()
        for _ in range(30):
            # Check mask validity rules
            for j in JUNCTIONS:
                m = info["action_mask"][j]
                assert any(m), f"Empty action mask at {j}"
                if info["time_in_phase"][j] < MIN_GREEN:
                    assert m == [i == info["current_phase"][j] for i in range(NUM_PHASES)]
                elif info["time_in_phase"][j] >= MAX_GREEN:
                    assert not m[info["current_phase"][j]]
            rand_actions = {j: rng.randrange(NUM_PHASES) for j in JUNCTIONS}
            obs, _, _, info = env.step(rand_actions)
            _assert_obs_and_state(obs, env.global_state())
    finally:
        env.close()
        env.close()  # double-close safety
    print("  [OK] Timing, safety masks, double-close, and zero conflicts verified.")


def test_determinism() -> None:
    print("[TEST 2] Determinism across identical scenario, seed, and actions...")
    rng = random.Random(123)
    action_seq = [{j: rng.randrange(NUM_PHASES) for j in JUNCTIONS} for _ in range(12)]

    def run_once() -> tuple[list[dict[str, np.ndarray]], dict]:
        env = TrafficEnv(scenario="mixed", seed=1, horizon=60, split="train")
        try:
            obs, _ = env.reset()
            history = [obs]
            for acts in action_seq:
                obs, _, _, _ = env.step(acts)
                history.append(obs)
            return history, env.get_metrics()
        finally:
            env.close()

    h1, m1 = run_once()
    h2, m2 = run_once()
    assert len(h1) == len(h2)
    for step_idx, (o1, o2) in enumerate(zip(h1, h2)):
        for j in JUNCTIONS:
            assert np.allclose(o1[j], o2[j], atol=1e-6), f"Obs mismatch at step {step_idx} {j}"
    assert m1 == m2, f"Metrics mismatch: {m1} vs {m2}"
    print("  [OK] Identical observations and metrics verified.")


def test_apis_and_switching(foes_matrix: dict) -> None:
    print("[TEST 3] APIs: spawn_ambulance, snapshot, get_metrics, preemption, actuated->maxpressure...")
    env = TrafficEnv(scenario="mixed", seed=2, horizon=None, split="train")
    tick_count = 0

    def on_tick(e: TrafficEnv) -> None:
        nonlocal tick_count
        tick_count += 1
        snap = e.snapshot()
        for j in JUNCTIONS:
            _assert_no_conflict(j, snap["signals"][j]["state"], foes_matrix[j])

    env.set_tick_callback(on_tick)
    try:
        obs, info = env.reset()
        amb_id = env.spawn_ambulance()
        assert isinstance(amb_id, str) and amb_id.startswith("amb_dyn_")

        # Test preemption holds phase valid past max_green
        env.set_preemption("J1", True)
        for _ in range(14):  # 70 s
            obs, _, done, info = env.step({j: 0 for j in JUNCTIONS})
            assert not done, "horizon=None must never set done=True"
        assert info["time_in_phase"]["J1"] >= MAX_GREEN
        assert info["action_mask"]["J1"][0], "Preemption must keep current phase valid past max_green"
        env.set_preemption("J1", False)
        obs, _, _, info = env.step({j: 0 for j in JUNCTIONS})
        # After turning preemption off past max_green, current phase 0 is masked
        assert not info["action_mask"]["J1"][0]

        snap = env.snapshot()
        assert set(snap.keys()) == {"t", "vehicles", "signals"}
        assert isinstance(snap["t"], float) and len(snap["signals"]) == 6
        if snap["vehicles"]:
            v0 = snap["vehicles"][0]
            assert set(v0.keys()) == {"id", "type", "x", "y", "angle", "length"}

        metrics = env.get_metrics()
        assert set(metrics.keys()) == EXPECTED_METRIC_KEYS

        # Switch to SUMO actuated mode and confirm tick callback keeps firing
        before_ticks = tick_count
        act_ctrl = ActuatedController()
        act_ctrl.reset()
        env.set_sumo_actuated(True)
        for _ in range(8):  # 40 s actuated
            actions = act_ctrl.act(obs, info)
            obs, _, _, info = env.step(actions)
            assert info["actuated_mode"] is True
        assert tick_count - before_ticks == 40

        # Switch actuated -> max-pressure during the same run
        mp_ctrl = MaxPressureController()
        mp_ctrl.reset()
        env.set_sumo_actuated(False)
        for _ in range(8):  # 40 s max-pressure
            actions = mp_ctrl.act(obs, info)
            obs, _, _, info = env.step(actions)
            assert info["actuated_mode"] is False
            _assert_obs_and_state(obs, env.global_state())
        assert tick_count - before_ticks == 80
        # Verify info["ambulances"] schema when present
        for amb in info["ambulances"]:
            assert set(amb.keys()) == {"id", "next_junction", "approach", "movement", "eta"}
    finally:
        env.close()
    print("  [OK] All APIs and actuated -> max-pressure live switch verified.")


def test_baselines_all_scenarios() -> None:
    print("[TEST 4] Running 3 baselines on all 5 scenarios (horizon=300s)...")
    controllers = {
        "fixed": FixedTimeController(),
        "actuated": ActuatedController(),
        "maxpressure": MaxPressureController(),
    }
    rows: list[dict] = []
    horizon = 300

    for scenario in SCENARIOS:
        for cname, ctrl in controllers.items():
            ctrl.reset()
            env = TrafficEnv(scenario=scenario, seed=0, horizon=horizon, split="train")
            try:
                obs, info = env.reset()
                if getattr(ctrl, "uses_sumo_actuated", False):
                    env.set_sumo_actuated(True)
                done = False
                while not done:
                    actions = ctrl.act(obs, info)
                    obs, _, done, info = env.step(actions)
                m = env.get_metrics()
                assert set(m.keys()) == EXPECTED_METRIC_KEYS
                rows.append({"scenario": scenario, "controller": cname, **m})
            finally:
                env.close()

    print("\n--- Phase 2 Baseline Metrics (train seed=0, horizon=300s) ---")
    header = (
        f"{'Scenario':19s} {'Controller':11s} {'PaxWait':>8s} {'AmbDelay':>8s} "
        f"{'CorrTime':>8s} {'AvgQ':>6s} {'MaxQ':>5s} {'Thru':>5s} {'Back':>5s} {'Tele':>5s}"
    )
    print(header)
    print("-" * len(header))
    for r in rows:
        print(
            f"{r['scenario']:19s} {r['controller']:11s} "
            f"{r['avg_passenger_wait']:8.2f} {r['ambulance_delay']:8.2f} "
            f"{r['corridor_time']:8.2f} {r['avg_queue']:6.2f} "
            f"{r['max_queue']:5d} {r['throughput']:5d} "
            f"{r['backlog']:5d} {r['teleports']:5d}"
        )


def main() -> None:
    tls_meta = json.loads(TLS_PHASES_PATH.read_text(encoding="utf-8"))
    foes_matrix = _load_conflict_matrix()

    test_timing_safety_and_conflicts(tls_meta, foes_matrix)
    test_determinism()
    test_apis_and_switching(foes_matrix)
    test_baselines_all_scenarios()

    print("\nPhase 2 smoke test PASSED.")


if __name__ == "__main__":
    main()
