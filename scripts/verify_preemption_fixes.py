from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.preemption import LivePreemptionWrapper
from baselines.emergency import AntiStarvationGuard, get_compatibility_matrix
from env.config import APPROACH_ORDER, JUNCTIONS
from env.traffic_env import TrafficEnv
from marl.infer import MARLController


def test_all_junction_links_map_to_true_green() -> None:
    compat = get_compatibility_matrix()
    env = TrafficEnv(scenario="spillback_stress", seed=100, horizon=10, split="test")
    try:
        env.reset()
        traci = env._traci
        total_checked = 0
        for jid in JUNCTIONS:
            clinks = traci.trafficlight.getControlledLinks(jid)
            for idx, conns in enumerate(clinks):
                for fl, tl, _ in conns:
                    in_edge = fl.rsplit("_", 1)[0]
                    out_edge = tl.rsplit("_", 1)[0]
                    phase_idx, matched_links = compat.resolve_phase_from_sumo(
                        traci, jid, in_edge, out_edge
                    )
                    assert phase_idx is not None, f"No phase for {jid} {in_edge}->{out_edge}"
                    assert idx in matched_links, f"Link {idx} missing from {matched_links}"
                    g_state = compat.green_states[jid][phase_idx]
                    assert g_state[idx] in ("G", "g"), (
                        f"Link {idx} at {jid} ({in_edge}->{out_edge}) not green in phase {phase_idx}: {g_state}"
                    )
                    total_checked += 1
        print(f"[PASS] All {total_checked} controlled link connections across J1..J6 map strictly to 'G'/'g'.")
    finally:
        env.close()


def test_red_light_never_stalls_and_true_green_preemption() -> None:
    compat = get_compatibility_matrix()
    env = TrafficEnv(scenario="spillback_stress", seed=100, horizon=1800, split="test")
    base = AntiStarvationGuard(MARLController(ROOT / "checkpoints" / "mappo_best.pt", "mappo"), env=env, name="mappo")
    live = LivePreemptionWrapper(base, env=env, name="mappo_preempt")
    false_red_stalls = 0
    wrong_phase_preempts = 0
    empty_ew_starv_max = 0
    empty_ew_cur = 0
    standby_while_waiting = 0

    try:
        obs, info = env.reset()
        live.reset()
        for step in range(80):
            if step == 10:
                env.spawn_ambulance(["N2_to_J2", "N2_to_J2.240", "J2_to_J5", "J2_to_J5.240", "J5_to_S5"])
                env.spawn_ambulance(["S5_to_J5", "S5_to_J5.240", "J5_to_J2", "J5_to_J2.240", "J2_to_N2"])
                env.spawn_ambulance(["N3_to_J3", "N3_to_J3.240", "J3_to_J6", "J3_to_J6.240", "J6_to_S6"])
            acts = live.act(obs, info)
            for aid, rec in live.scheduler.registry.records.items():
                if rec.blocked and not rec.link_is_green and rec.blockage_reason.value in ("bus_obstruction", "queue_obstruction", "downstream_spillback"):
                    false_red_stalls += 1
            for jid, ov in live._active_overrides.items():
                target_id = ov["target_amb_id"]
                rec = live.scheduler.registry.records.get(target_id)
                if rec is not None and rec.link_indices:
                    g_state = compat.green_states[jid][int(ov["phase_id"])]
                    if not all(g_state[i] in ("G", "g") for i in rec.link_indices):
                        wrong_phase_preempts += 1
            active_in_range = [
                r for r in live.scheduler.registry.records.values()
                if r.next_junction in ("J2", "J3") and r.eta <= live.cfg.eta_threshold_sec and r.required_phase is not None
            ]
            for jid in ("J2", "J3"):
                j_in = [r for r in active_in_range if r.next_junction == jid]
                if j_in and jid not in live._active_overrides:
                    standby_while_waiting += 1

            p4 = info["current_phase"]["J4"]
            o4 = obs["J4"]
            ew_q = sum(float(o4[i * 14 + 1] + o4[i * 14 + 4] + o4[i * 14 + 7]) for i in (1, 3))
            ns_q = sum(float(o4[i * 14 + 1] + o4[i * 14 + 4] + o4[i * 14 + 7]) for i in (0, 2))
            if p4 in (0, 2) and ew_q <= 0.02 and ns_q >= 0.10:
                empty_ew_cur += 5
                empty_ew_starv_max = max(empty_ew_starv_max, empty_ew_cur)
            else:
                empty_ew_cur = 0

            obs, _, done, info = env.step(acts)
            if done:
                break

        assert false_red_stalls == 0, f"Found {false_red_stalls} false stalls on RED!"
        assert wrong_phase_preempts == 0, f"Found {wrong_phase_preempts} wrong-phase preemptions!"
        assert standby_while_waiting == 0, f"Dropped to STANDBY {standby_while_waiting} times while ambulances waited at J2/J3!"
        assert empty_ew_starv_max < 30, f"J4 held empty EW for {empty_ew_starv_max}s while NS queued!"
        print(
            f"[PASS] spillback_stress seed=100 trace: false_red_stalls=0, wrong_phase_preempts=0, "
            f"standby_while_waiting=0, J4_max_empty_ew_hold={empty_ew_starv_max}s, "
            f"diag={live.diagnostics()}"
        )
    finally:
        env.close()


def test_bus_red_light_never_stalls_unit() -> None:
    from baselines.emergency import EmergencyRegistry

    reg = EmergencyRegistry()
    info = [{"id": "amb_r", "next_junction": "J2", "approach": "N", "movement": "through", "eta": 5.0, "speed": 0.0}]
    class _FakeEnv:
        _traci = None
        _edge_to_approach = {}
        _internal_edge_to_junction = {}
        _tls_states = {"J2": "rrrrGGGrrrrrGGGr"}  # Phase 0 (EW green) => NS links are RED

    fe = _FakeEnv()
    for t in (0.0, 5.0, 10.0, 15.0, 20.0, 25.0):
        recs = reg.update(fe, t, info, outgoing_occ={})
        rec = recs["amb_r"]
        rec.link_indices = (8, 9, 10)
        assert not rec.blocked, f"Ambulance marked blocked at t={t} while signal is RED! reason={rec.blockage_reason}"
    print("[PASS] Red-light stationary ambulance stays blocked=False across 25s.")


if __name__ == "__main__":
    test_all_junction_links_map_to_true_green()
    test_bus_red_light_never_stalls_unit()
    test_red_light_never_stalls_and_true_green_preemption()
    print("\nALL PREEMPTION & STARVATION FIX VERIFICATIONS PASSED.")
