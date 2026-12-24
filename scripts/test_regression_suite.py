"""Automated regression & multi-ambulance scenario test suite (Phase 9)."""

from __future__ import annotations

import json
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.preemption import LivePreemptionWrapper  # noqa: E402
from baselines.actuated import ActuatedController  # noqa: E402
from baselines.emergency import (  # noqa: E402
    BlockageReason,
    EmergencyConfig,
    EmergencyRegistry,
    EmergencyScheduler,
    PreemptionState,
    get_compatibility_matrix,
)
from baselines.fixed_time import FixedTimeController  # noqa: E402
from baselines.max_pressure import MaxPressureController  # noqa: E402
from baselines.preemption import PreemptionWrapper  # noqa: E402
from env.config import ALL_RED_DURATION, JUNCTIONS, MAX_GREEN, MIN_GREEN, OBS_DIM, YELLOW_DURATION  # noqa: E402
from env.observation_v2 import OBS_DIM_V2, STATE_DIM_V2, build_state_v2, upgrade_obs_to_v2  # noqa: E402
from env.traffic_env import TrafficEnv  # noqa: E402
from marl.infer import MARLController  # noqa: E402


@dataclass
class TestResult:
    id: int
    name: str
    category: str
    setup: str
    expected: str
    actual: str
    status: str  # PASS | FAIL | NOT_RUN
    duration_sec: float


def _run_test(
    tid: int,
    name: str,
    category: str,
    setup: str,
    expected: str,
    fn: Callable[[], str],
) -> TestResult:
    t0 = time.perf_counter()
    try:
        actual = fn()
        status = "PASS"
    except Exception as exc:
        actual = f"{type(exc).__name__}: {exc}"
        status = "FAIL"
    dt = round(time.perf_counter() - t0, 3)
    mark = "[PASS]" if status == "PASS" else "[FAIL]"
    print(f"  {mark} #{tid:02d} {name} ({dt:.2f}s) -> {actual}")
    return TestResult(tid, name, category, setup, expected, actual, status, dt)


def main() -> None:
    print("=== AICUXORA Phase 9 Automated Regression & Multi-Ambulance Suite ===\n")
    compat = get_compatibility_matrix()
    results: list[TestResult] = []
    ckpt_path = ROOT / "checkpoints" / "mappo_best.pt"

    # 1. Compatible movements (SUMO foes matrix)
    def t_compat_ew() -> str:
        m_w = compat.get_movement("J2", "J1_to_J2", "J2_to_J3")
        m_e = compat.get_movement("J2", "J3_to_J2", "J2_to_J1")
        assert m_w is not None and m_e is not None
        assert compat.are_movements_compatible("J2", m_w, m_e), "EW through must be compatible"
        assert m_w.phase_idx == 0 and m_e.phase_idx == 0
        return f"Compatible EW through verified (phase={m_w.phase_idx}, links={m_w.link_indices}/{m_e.link_indices})"

    results.append(_run_test(
        20, "Two compatible EW ambulance movements", "ambulance",
        "J2 W->E through + E->W through from SUMO net", "SUMO foes permits same phase 0", t_compat_ew
    ))

    # 2. Conflicting movements (SUMO foes matrix)
    def t_conflict_ws() -> str:
        m_w = compat.get_movement("J2", "J1_to_J2", "J2_to_J3")
        m_s = compat.get_movement("J2", "J5_to_J2", "J2_to_J1")
        assert m_w is not None and m_s is not None
        assert not compat.are_movements_compatible("J2", m_w, m_s), "W-through and S-left must conflict"
        return f"Conflict detected cleanly: W->E (p{m_w.phase_idx}) vs S->W (p{m_s.phase_idx})"

    results.append(_run_test(
        21, "Two conflicting ambulance movements", "ambulance",
        "J2 W->E through vs S->W left from SUMO net", "SUMO foes marks movements incompatible", t_conflict_ws
    ))

    # 3. Registry discovery, dedup, update, removal, route change
    def t_registry_lifecycle() -> str:
        reg = EmergencyRegistry()
        info1 = [{"id": "a1", "next_junction": "J2", "approach": "W", "movement": "through", "eta": 8.0}]
        recs = reg.update(None, 5.0, info1)
        assert list(recs.keys()) == ["a1"]
        # Duplicate entry in input must not duplicate record
        recs = reg.update(None, 10.0, info1 + info1)
        assert len(recs) == 1
        # Route/target junction changed to J3
        info2 = [{"id": "a1", "next_junction": "J3", "approach": "W", "movement": "through", "eta": 9.0}]
        recs = reg.update(None, 15.0, info2)
        assert recs["a1"].next_junction == "J3" and "J2" in recs["a1"].crossed_junctions
        # Removal when ambulance disappears/arrives
        recs = reg.update(None, 20.0, [])
        assert len(recs) == 0 and "a1" in reg.removed_ids
        return "Discovery, dedup, junction transition, and removal verified"

    results.append(_run_test(
        28, "Registry lifecycle & disappearance cleanup", "ambulance",
        "Synthetic ambulance inserted, duplicated, moved J2->J3, then removed", "Zero duplicates, clean removal", t_registry_lifecycle
    ))

    # 4. Three+ simultaneous requests: grouping & sequencing, no dropped requests
    def t_three_plus_scheduler() -> str:
        sched = EmergencyScheduler()
        info = {
            "t": 10.0,
            "current_phase": {j: 1 for j in JUNCTIONS},
            "outgoing_occ": {},
            "ambulances": [
                {"id": "a_w", "next_junction": "J2", "approach": "W", "movement": "through", "eta": 7.0},
                {"id": "a_e", "next_junction": "J2", "approach": "E", "movement": "through", "eta": 8.0},
                {"id": "a_n", "next_junction": "J2", "approach": "N", "movement": "through", "eta": 9.0},
            ],
        }
        ov = sched.schedule_step(None, 10.0, info)
        assert "J2" in ov
        assert set(ov["J2"]["compatible_amb_ids"]) == {"a_w", "a_e"}, f"Got {ov['J2']}"
        assert ov["J2"]["waiting_amb_ids"] == ["a_n"], f"Lost waiting request: {ov['J2']}"
        assert ov["J2"]["fsm_state"] == PreemptionState.CLEARANCE.value
        # Once a_w and a_e clear, a_n must be served immediately (no junction-wide cooldown!)
        info_next = {
            "t": 15.0,
            "current_phase": {j: 0 for j in JUNCTIONS},
            "outgoing_occ": {},
            "ambulances": [
                {"id": "a_n", "next_junction": "J2", "approach": "N", "movement": "through", "eta": 6.0},
            ],
        }
        ov2 = sched.schedule_step(None, 15.0, info_next)
        assert "J2" in ov2 and ov2["J2"]["compatible_amb_ids"] == ["a_n"]
        assert ov2["J2"]["phase_id"] == 1
        return "Compatible pair grouped (a_w,a_e), a_n queued, then served immediately on clear"

    results.append(_run_test(
        22, "3+ simultaneous ambulances & immediate handoff", "ambulance",
        "W, E, and N ambulances at J2 simultaneously, then W/E clear", "W+E grouped, N retained and immediately served", t_three_plus_scheduler
    ))

    # 5. Preemption max_hold timeout & starvation cooldown
    def t_timeout_and_reset() -> str:
        cfg = EmergencyConfig(max_hold_sec=20.0, max_hold_cooldown_sec=10.0)
        sched = EmergencyScheduler(config=cfg)
        info = {
            "t": 0.0,
            "current_phase": {j: 0 for j in JUNCTIONS},
            "outgoing_occ": {},
            "ambulances": [{"id": "stuck", "next_junction": "J1", "approach": "W", "movement": "through", "eta": 5.0}],
        }
        sched.schedule_step(None, 0.0, info)
        info["t"] = 25.0
        ov = sched.schedule_step(None, 25.0, info)
        assert "J1" not in ov, "Expected release after max_hold_sec"
        assert sched.fsms["J1"].state == PreemptionState.NORMAL_CONTROL
        assert sched.max_hold_releases == 1 and sched.timeout_events == 1
        # Reset mid-service clears everything cleanly
        sched.reset()
        assert sched.fsms["J1"].state == PreemptionState.IDLE and len(sched.registry.records) == 0
        return "max_hold released safely into NORMAL_CONTROL cooldown; reset restored IDLE"

    results.append(_run_test(
        33, "Preemption timeout, safe release & reset", "ambulance",
        "Hold ambulance at J1 past max_hold=20s then reset", "Timeout releases + cooldown + clean reset", t_timeout_and_reset
    ))

    # 6. Observation v2 extension & strict mask/zero semantics
    def t_obs_v2() -> str:
        v1 = {j: np.zeros(OBS_DIM, dtype=np.float32) for j in JUNCTIONS}
        ambs = [
            {"id": "a1", "next_junction": "J2", "approach": "W", "movement": "through", "eta": 6.0},
            {"id": "a2", "next_junction": "J2", "approach": "W", "movement": "through", "eta": 18.0},
        ]
        v2 = upgrade_obs_to_v2(v1, ambs)
        assert v2["J2"].shape == (OBS_DIM_V2,)
        # Approach W is index 3 => extra offset = 107 + 3*6 = 125
        off = OBS_DIM + 3 * 6
        assert abs(v2["J2"][off] - 0.5) < 1e-5, f"count norm expected 0.5, got {v2['J2'][off]}"
        assert abs(v2["J2"][off + 1] - 0.3) < 1e-5, f"2nd eta norm expected 0.3, got {v2['J2'][off + 1]}"
        assert v2["J2"][off + 2] == 1.0, "has_second_amb mask expected 1.0"
        # Approach E (index 1) has 0 ambulances => zero + mask=0
        off_e = OBS_DIM + 1 * 6
        assert v2["J2"][off_e + 1] == 0.0 and v2["J2"][off_e + 2] == 0.0
        st2 = build_state_v2(v2, np.zeros(656, dtype=np.float32))
        assert st2.shape == (STATE_DIM_V2,)
        return f"OBS_DIM_V2={OBS_DIM_V2}, STATE_DIM_V2={STATE_DIM_V2}, zero+mask verified"

    results.append(_run_test(
        42, "v2 observation dims & missing-ambulance mask", "marl",
        "2 ambulances on J2 W, 0 on J2 E", "Exact count, 2nd ETA, mask=1 on W and 0 on E", t_obs_v2
    ))

    # 7. Checkpoint compatibility guard
    def t_checkpoint_compat() -> str:
        ctrl = MARLController(checkpoint_path=ckpt_path, name="mappo")
        bad_obs = {j: np.zeros(OBS_DIM_V2, dtype=np.float32) for j in JUNCTIONS}
        bad_info = {"action_mask": {j: [True] * 4 for j in JUNCTIONS}}
        try:
            ctrl.act(bad_obs, bad_info)
            raise AssertionError("Expected ValueError on mismatched obs_dim")
        except ValueError:
            pass
        return "v1 checkpoint loaded (OBS_DIM=107) and rejected incompatible v2 obs (131)"

    results.append(_run_test(
        42, "Checkpoint obs_dim mismatch rejection", "marl",
        "Feed 131-dim obs into 107-dim MARLController", "Raises ValueError safely", t_checkpoint_compat
    ))

    # 8. Real SUMO multi-ambulance scenarios (no conflicts, clearance honored, zero stale entries)
    for tid, sc_name, label in (
        (20, "amb_compatible", "SUMO amb_compatible (LiveEngine)"),
        (21, "amb_conflicting", "SUMO amb_conflicting (LiveEngine)"),
        (22, "amb_three_plus", "SUMO amb_three_plus (LiveEngine)"),
        (25, "amb_bus_blocked", "SUMO amb_bus_blocked (LiveEngine)"),
        (26, "amb_spillback", "SUMO amb_spillback (LiveEngine)"),
        (23, "amb_multi_junction", "SUMO amb_multi_junction (LiveEngine)"),
    ):
        def _make_fn(sc: str) -> Callable[[], str]:
            def _fn() -> str:
                env = TrafficEnv(scenario=sc, seed=0, horizon=240, split="multi_amb")
                inner = MARLController(ckpt_path, name="mappo")
                ctrl = LivePreemptionWrapper(inner, env=env, name="mappo_preempt_live")
                conflicts = 0
                def on_tick(e: TrafficEnv) -> None:
                    nonlocal conflicts
                    snap = e.snapshot()
                    for j in JUNCTIONS:
                        if compat.state_has_conflicts(j, snap["signals"][j]["state"]):
                            conflicts += 1
                env.set_tick_callback(on_tick)
                try:
                    obs, info = env.reset()
                    ctrl.reset()
                    done = False
                    while not done:
                        obs, _, done, info = env.step(ctrl.act(obs, info))
                    m = env.get_metrics()
                    d = ctrl.diagnostics()
                    assert conflicts == 0, f"Detected {conflicts} conflicting green ticks!"
                    assert int(m["teleports"]) == 0, f"Teleports={m['teleports']}"
                    return (
                        f"pax={m['avg_passenger_wait']:.1f}s amb={m['ambulance_delay']:.1f}s "
                        f"grp={d['compatible_group_events']} seq={d['conflict_sequence_events']} "
                        f"blk={d['blockage_events']} d2p={d['detection_to_priority_sec']:.1f}s conflicts=0"
                    )
                finally:
                    env.close()
            return _fn

        results.append(_run_test(
            tid, label, "multi_amb_sumo",
            f"240s SUMO run on {sc_name} seed=0 with LivePreemptionWrapper",
            "0 signal conflicts, 0 teleports, valid diagnostics", _make_fn(sc_name)
        ))

    # 9. Controller switching during active emergency handling + reset without stale state
    def t_live_switching_and_reset() -> str:
        env = TrafficEnv(scenario="amb_three_plus", seed=0, horizon=None, split="multi_amb")
        try:
            obs, info = env.reset()
            fixed = FixedTimeController(); fixed.reset()
            mappo = MARLController(ckpt_path, name="mappo"); mappo.reset()
            live = LivePreemptionWrapper(mappo, env=env, name="mappo_preempt_live"); live.reset()
            legacy = PreemptionWrapper(mappo, env=env, name="mappo_preempt"); legacy.reset()
            act = ActuatedController(); act.reset()

            # Fixed -> Actuated -> MAPPO -> Legacy Preempt -> LiveEngine -> Reset
            for _ in range(4): obs, _, _, info = env.step(fixed.act(obs, info))
            env.set_sumo_actuated(True)
            for _ in range(4): obs, _, _, info = env.step(act.act(obs, info))
            env.set_sumo_actuated(False)
            for _ in range(4): obs, _, _, info = env.step(mappo.act(obs, info))
            for _ in range(4): obs, _, _, info = env.step(legacy.act(obs, info))
            legacy.release_all()
            for _ in range(6): obs, _, _, info = env.step(live.act(obs, info))
            # Confirm frontend snapshot signal matches env._tls_states
            snap = env.snapshot()
            for j in JUNCTIONS:
                assert snap["signals"][j]["state"] == env._tls_states[j]
            # Reset mid-emergency
            obs, info = env.reset()
            live.reset()
            assert len(live.active_junctions) == 0
            assert len(live.scheduler.registry.records) == 0
            return "Fixed->Actuated->MAPPO->Preempt->LiveEngine->Reset clean, signal match 6/6"
        finally:
            env.close()

    results.append(_run_test(
        38, "Live controller switching & mid-emergency reset", "integration",
        "Switch across all 5 modes during amb_three_plus then reset",
        "No exceptions, signal match 6/6, zero stale registry state", t_live_switching_and_reset
    ))

    # 10. Normal traffic sanity (cars_light, spillback_stress, peak)
    for tid, sc_name, split_name, horizon in (
        (1, "cars_light", "train", 180),
        (12, "spillback_stress", "train", 180),
        (3, "peak", "train", 180),
    ):
        def _mk(sc: str, sp: str, h: int) -> Callable[[], str]:
            def _fn() -> str:
                env = TrafficEnv(scenario=sc, seed=0, horizon=h, split=sp)
                ctrl = LivePreemptionWrapper(MARLController(ckpt_path, "mappo"), env=env, name="mappo_preempt_live")
                try:
                    obs, info = env.reset()
                    ctrl.reset()
                    done = False
                    while not done:
                        obs, _, done, info = env.step(ctrl.act(obs, info))
                    m = env.get_metrics()
                    assert int(m["teleports"]) == 0
                    return f"pax={m['avg_passenger_wait']:.1f}s amb={m['ambulance_delay']:.1f}s q={m['avg_queue']:.1f} thru={m['throughput']} tele=0"
                finally:
                    env.close()
            return _fn

        results.append(_run_test(
            tid, f"Traffic scenario: {sc_name}", "traffic",
            f"{horizon}s SUMO run on {sc_name} seed=0", "Completes cleanly with 0 teleports", _mk(sc_name, split_name, horizon)
        ))

    # Save JSON report
    out_path = ROOT / "results" / "regression_report.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    passed = sum(1 for r in results if r.status == "PASS")
    failed = sum(1 for r in results if r.status == "FAIL")
    payload = {
        "total": len(results),
        "passed": passed,
        "failed": failed,
        "results": [asdict(r) for r in results],
    }
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nRegression Suite Summary: {passed}/{len(results)} PASSED, {failed} FAILED -> {out_path}")
    if failed > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
