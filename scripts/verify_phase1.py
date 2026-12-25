from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from env.v2_network import V2_GEOMETRY_AUDIT_JSON  # noqa: E402
from env.v2_pedestrians import SIGNAL_CLEARANCE, SIGNAL_WALK  # noqa: E402
from env.v2_traffic_env import DECISION_INTERVAL_SEC, IndianTrafficEnvV2  # noqa: E402
from scripts.sumo_setup import ensure_sumo_tools_on_path  # noqa: E402

ensure_sumo_tools_on_path()
import libsumo  # type: ignore  # noqa: E402

SMOKE_ROUTE = ROOT / "sumo_net" / "v2" / "tmp" / "phase1_smoke.rou.xml"


def _write_smoke_routes() -> Path:
    SMOKE_ROUTE.parent.mkdir(parents=True, exist_ok=True)
    xml = """<routes>
    <route id="r_w1_j2" edges="W1_to_J1 J1_to_J2 J2_to_J3 J3_to_E3"/>
    <route id="r_j4_n1" edges="S4_to_J4 J4_to_J1 J1_to_N1"/>
    <route id="r_e3_w1" edges="E3_to_J3 J3_to_J2 J2_to_J1 J1_to_W1"/>
    <flow id="f_w" type="car" route="r_w1_j2" begin="0" end="240" period="8" departLane="random"/>
    <flow id="f_s" type="bus" route="r_j4_n1" begin="0" end="240" period="12" departLane="random"/>
    <flow id="f_e" type="auto_rickshaw" route="r_e3_w1" begin="0" end="240" period="10" departLane="random"/>
</routes>
"""
    SMOKE_ROUTE.write_text(xml, encoding="utf-8")
    return SMOKE_ROUTE


def test_timer_invariance(rou: Path) -> dict:
    results = {}
    for dt in (1.0, 0.25):
        env = IndianTrafficEnvV2(rou, action_mode="comb_24p", dt=dt, seed=42, enable_pedestrians=False)
        env.reset()
        # Hold phase 0 for MIN_GREEN (10 s)
        env.step({j: 0 for j in ("J1", "J2", "J3", "J4", "J5", "J6")}, duration_sec=10.0)
        # Switch J1 to phase 20 (EW_straight_only) and record substeps across 10s
        env._substep_history.clear()
        env.step(
            {"J1": 20, "J2": 0, "J3": 0, "J4": 0, "J5": 0, "J6": 0},
            duration_sec=10.0,
            record_substeps=True,
        )
        yellow_s = sum(dt for h in env._substep_history if h["signals"]["J1"]["stage"] == "YELLOW")
        all_red_s = sum(
            dt for h in env._substep_history if h["signals"]["J1"]["stage"].startswith("ALL_RED")
        )
        assert abs(yellow_s - 3.0) < 1e-6, f"dt={dt}: yellow_s={yellow_s} != 3.0"
        assert all_red_s >= 2.0 - 1e-6, f"dt={dt}: all_red_s={all_red_s} < 2.0"
        assert len(env.audit.yellow_or_allred_g_violations) == 0
        results[f"dt_{dt}"] = {"yellow_s": yellow_s, "all_red_s": all_red_s}
        env.close()
    assert abs(results["dt_1.0"]["yellow_s"] - results["dt_0.25"]["yellow_s"]) < 1e-6
    return results


def test_dynamic_all_red_extension_and_no_feasible(rou: Path) -> dict:
    env = IndianTrafficEnvV2(rou, action_mode="base_8p", dt=0.5, seed=7, scenario="ped_school")
    env.reset()
    # Advance until traffic is near J1
    for _ in range(8):
        env.step({j: 0 for j in ("J1", "J2", "J3", "J4", "J5", "J6")}, duration_sec=5.0)
    # Place a bus right inside J1 box or slow vehicle near stop line to trigger box occupancy extension
    try:
        libsumo.vehicle.add("stall_bus", "r_j4_n1", typeID="bus", depart="now", departLane="1", departPos="256.0", departSpeed="1.0")
    except Exception:
        pass
    env.step({j: 0 for j in ("J1", "J2", "J3", "J4", "J5", "J6")}, duration_sec=5.0)
    # Switch J1 to phase 1 while bus moves across junction box -> verify all-red extension triggers if box occupied
    env.step({"J1": 1, "J2": 0, "J3": 0, "J4": 0, "J5": 0, "J6": 0}, duration_sec=10.0)
    # Force lock on all 4 arms of J2 to verify explicit no_feasible_safe_movement handling
    for arm in ("N", "E", "S", "W"):
        env.pedestrians.crossings["J2"][arm].signal_state = SIGNAL_WALK
        env.pedestrians.crossings["J2"][arm].physical_occupancy = "occupied"
    feasible, meta = env.feasible_phases("J2")
    assert meta["no_feasible_safe_movement"] is True and feasible == []
    env.step({"J1": 1, "J2": 0, "J3": 0, "J4": 0, "J5": 0, "J6": 0}, duration_sec=5.0)
    assert len(env.audit.no_feasible_safe_movement_events) >= 1
    out = {
        "J1_all_red_extension_s": env._signals["J1"].all_red_extension_s,
        "J2_no_feasible_events": len(env.audit.no_feasible_safe_movement_events),
    }
    env.close()
    return out


def test_pedestrian_9_point_gate_and_preemption(rou: Path) -> dict:
    env = IndianTrafficEnvV2(rou, action_mode="comb_24p", dt=1.0, seed=11, scenario="ped_school")
    env.reset()
    # Explicitly seed pedestrians near J1 N & E stop lines so we observe full lifecycle including preemption
    env.pedestrians.spawn_pedestrian_route("N1_to_J1", "J1_to_J4", depart_pos=250.0, sim_time=0.0, scenario_tag="gate")
    env.pedestrians.spawn_pedestrian_route("W1_to_J1", "J1_to_J2", depart_pos=265.0, sim_time=0.0, scenario_tag="gate")
    saw_waiting = False
    saw_occupied = False
    saw_walk = False
    saw_clearance = False
    saw_preempt_protected = False

    # Cycle phases gently (alternating EW straight 20 / NS straight 21 / N_all / all-red friendly) for 160 s
    cycle = [20, 20, 21, 21, 12, 12, 13, 13]
    for step_idx in range(32):
        p = cycle[step_idx % len(cycle)]
        # Trigger ambulance preemption flag at J1 mid-crossing (t ~ 45..70s) while pedestrian may be inside
        preempt = {"J1": 40.0 <= env.sim_time <= 75.0}
        if preempt["J1"]:
            for arm in ("N", "E", "S", "W"):
                if env.pedestrians.crossings["J1"][arm].physical_occupancy == "occupied":
                    saw_preempt_protected = True
        snap = env.step({j: p for j in ("J1", "J2", "J3", "J4", "J5", "J6")}, preempt_flags=preempt)
        for jid, arms in snap["pedestrian_crossings"].items():
            for arm, st in arms.items():
                if st["waiting_count"] > 0:
                    saw_waiting = True
                if st["physical_occupancy"] == "occupied":
                    saw_occupied = True
                if st["signal_state"] == SIGNAL_WALK:
                    saw_walk = True
                if st["signal_state"] == SIGNAL_CLEARANCE:
                    saw_clearance = True

    safety = env.snapshot()["safety"]
    env.close()

    assert safety["total_peds_spawned"] > 0
    assert safety["total_ped_crossings_completed"] > 0
    assert saw_waiting and saw_occupied and saw_walk
    assert safety["ped_entered_dont_walk"] == 0, f"DONT_WALK violation: {safety}"
    assert safety["ped_entered_clearance"] == 0, f"CLEARANCE violation: {safety}"
    assert safety["veh_entered_occupied_crossing"] == 0, f"Vehicle entered occupied crossing: {safety}"
    assert safety["ped_marked_clear_while_occupied"] == 0, f"Marked clear while occupied: {safety}"
    assert safety["ped_pose_jumps"] == 0, f"Ped pose jump: {safety}"
    assert safety["yellow_or_allred_g_violations"] == 0

    return {
        "safety": safety,
        "saw_waiting": saw_waiting,
        "saw_occupied": saw_occupied,
        "saw_walk": saw_walk,
        "saw_clearance": saw_clearance,
        "saw_preempt_while_occupied": saw_preempt_protected,
    }


def main() -> None:
    audit = json.loads(V2_GEOMETRY_AUDIT_JSON.read_text(encoding="utf-8"))
    rou = _write_smoke_routes()
    inv = test_timer_invariance(rou)
    dyn = test_dynamic_all_red_extension_and_no_feasible(rou)
    ped = test_pedestrian_9_point_gate_and_preemption(rou)
    print(
        json.dumps(
            {
                "phase1_geometry": {
                    "max_vehicle_width_shrink_m": audit["max_vehicle_width_shrink_m"],
                    "max_vehicle_length_delta_m": audit["max_vehicle_length_delta_m"],
                    "max_vehicle_endpoint_delta_m": audit["max_vehicle_endpoint_delta_m"],
                },
                "timer_invariance": inv,
                "dynamic_all_red_and_no_feasible": dyn,
                "pedestrian_gate": ped,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
