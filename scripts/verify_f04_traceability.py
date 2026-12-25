"""F04 Verification & 40-Feature Traceability Audit (results/v2_rev3/).

Covers:
  - A05 3-bus fixture (1.75 / 5.25 / 8.75 m -> 1.05 m contiguous refuge, NEVER 3.15 m)
  - Missing lateral data -> unknown, connected_passage_exists=False
  - C09 stock accounting (10 -> 9, dep=3 -> total_inflow=2) + once-per-edge consistency
  - C12 actual wave arrival error tracking
  - A06 / A09 no silent 's' default on missing ambulance blinker
  - A12 remaining green = 0.0 when red / transitioning vs >0 when serving
  - M06 genuine unusual road users (cycle, handcart, long_truck, wrong_way; 0 ped contamination)
  - Sensor boundary tests (39.9/40.0/40.1 and 149.9/150.0/150.1 m) & zero-route-leakage check
  - Live SUMO 40-feature presence & CSV traceability output
"""
from __future__ import annotations

import ast
import csv
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from env.v2_network import ARMS, DIRECTIONS, JUNCTION_IDS, VEH_FOOTPRINT, V2NetworkRegistry
from env.v2_sensors import ZeroLeakageSensorEngine
from env.v2_traffic_env import DECISION_INTERVAL_SEC, IndianTrafficEnvV2, JunctionSignalRuntime
from env.v2_world_state import FEATURE_REGISTER_IDS, WorldStateEngineV2

REV3_DIR = ROOT / "results" / "v2_rev3"


class _DummyPedMgr:
    def snapshot_crossings(self) -> dict[str, Any]:
        return {
            jid: {
                arm: {
                    "signal_state": "DONT_WALK",
                    "physical_occupancy": "empty",
                    "waiting_count": 0,
                    "inside_count": 0,
                    "oldest_wait_s": 0.0,
                    "remaining_phase_s": 0.0,
                    "blind_area_active": False,
                    "detection_confidence": 0.98,
                    "arrivals": {"green": 0, "yellow": 0, "all_red": 0, "emergency": 0},
                }
                for arm in ARMS
            }
            for jid in JUNCTION_IDS
        }


def _make_stub_env(net: V2NetworkRegistry) -> Any:
    return SimpleNamespace(
        sim_time=0.0,
        _latest_vehicles=[],
        _signals={jid: JunctionSignalRuntime(junction_id=jid, current_phase=12, stage="GREEN", last_lamp_state=net.green_state(jid, 12)) for jid in JUNCTION_IDS},
        pedestrians=_DummyPedMgr(),
        action_mode="comb_24p",
        scenario="mixed",
    )


def test_a05_three_bus_refuge(net: V2NetworkRegistry) -> dict[str, Any]:
    sensors = ZeroLeakageSensorEngine(net, seed=0)
    ws = WorldStateEngineV2(net, sensors)
    eid = net.incoming_edges["J1"]["N"]
    elen = net.edge_lengths[eid]
    amb = {"id": "amb_0", "type": "ambulance", "lane_pos": elen - 35.0, "speed": 5.0, "lat_center_m": 5.25, "ind": "s", "road_id": eid}
    buses = [
        {"id": f"bus_{i}", "type": "bus", "lane_pos": elen - 12.0, "speed": 0.0, "lat_center_m": lat, "length": 10.5, "width": 2.45, "ind": "r", "road_id": eid}
        for i, lat in enumerate((1.75, 5.25, 8.75))
    ]
    res = ws._compute_continuous_lateral_gap(amb, [amb] + buses, elen)
    assert res["connected_passage_exists"] is False, f"Expected blocked passage: {res}"
    assert abs(res["usable_refuge_width_m"] - 1.05) < 1e-6, f"Expected 1.05 m contiguous refuge, got {res['usable_refuge_width_m']}"
    exp_2w = round(1.05 - float(VEH_FOOTPRINT["two_wheeler"][1]), 3)
    exp_auto = round(1.05 - float(VEH_FOOTPRINT["auto_rickshaw"][1]), 3)
    assert abs(res["yielding_vehicle_margin_2w_m"] - exp_2w) < 1e-6, f"Expected {exp_2w} m 2W margin, got {res['yielding_vehicle_margin_2w_m']}"
    assert abs(res["yielding_vehicle_margin_auto_m"] - exp_auto) < 1e-6, f"Expected {exp_auto} m auto margin, got {res['yielding_vehicle_margin_auto_m']}"

    # Missing lateral position must stay unknown and NEVER pass
    buses_unk = [dict(buses[0], lat_center_m=None)]
    res_unk = ws._compute_continuous_lateral_gap(amb, [amb] + buses_unk, elen)
    assert res_unk["connected_passage_exists"] is False
    assert res_unk["reachability_status"] == "unknown"
    return {"status": "PASS", "three_bus_res": res, "missing_lat_status": res_unk["reachability_status"]}


def test_c09_and_c02_once_per_edge(net: V2NetworkRegistry) -> dict[str, Any]:
    sensors = ZeroLeakageSensorEngine(net, seed=0)
    ws = WorldStateEngineV2(net, sensors)
    env = _make_stub_env(net)
    e_in = net.incoming_edges["J1"]["N"]
    # Pick 3 outgoing edges from J1 N (l, s, r)
    out_edges = [vl.to_edge for vl in net.vehicle_links["J1"] if vl.approach == "N"]
    assert len(out_edges) == 3

    # Tick 1 at t=5.0: 10 vehicles on e_in
    env.sim_time = 5.0
    vehs_t1 = [
        {"id": f"v{i}", "type": "car", "road_id": e_in, "lane_pos": 150.0 + i * 6.0, "speed": 0.5 if i >= 5 else 8.0, "lat_center_m": 5.25, "ind": "s"}
        for i in range(10)
    ]
    env._latest_vehicles = vehs_t1
    obs1 = ws.update(env, dt_step=5.0)
    c02_l1 = obs1["junctions"]["J1"]["corridor"]["N_l"]["C02_spillback"]
    c02_s1 = obs1["junctions"]["J1"]["corridor"]["N_s"]["C02_spillback"]
    assert c02_l1 == c02_s1

    # Tick 2 at t=10.0: 3 discharged onto out_edges, 2 new vehicles appeared on e_in => 10 - 3 + 2 = 9 remaining!
    env.sim_time = 10.0
    vehs_t2 = vehs_t1[3:] + [
        {"id": f"v{i}", "type": "car", "road_id": out_edges[i % 3], "lane_pos": 15.0, "speed": 9.0, "lat_center_m": 5.25, "ind": "s"}
        for i in range(3)
    ] + [
        {"id": "new_a", "type": "car", "road_id": e_in, "lane_pos": 20.0, "speed": 0.0, "lat_center_m": 5.25, "ind": "s"},
        {"id": "new_b", "type": "car", "road_id": e_in, "lane_pos": 30.0, "speed": 0.0, "lat_center_m": 5.25, "ind": "s"},
    ]
    env._latest_vehicles = vehs_t2
    obs2 = ws.update(env, dt_step=5.0)
    c09_l = obs2["junctions"]["J1"]["corridor"]["N_l"]["C09_side_inflow"]
    c09_s = obs2["junctions"]["J1"]["corridor"]["N_s"]["C09_side_inflow"]
    c09_r = obs2["junctions"]["J1"]["corridor"]["N_r"]["C09_side_inflow"]
    assert c09_l == c09_s == c09_r, f"C09 varied across movements sharing same edge: {c09_l} vs {c09_s}"
    assert c09_s["total_inflow"] == 2 and c09_s["departed"] == 3, f"Expected 10->9 dep=3 => total_inflow=2, got {c09_s}"
    c02_l2 = obs2["junctions"]["J1"]["corridor"]["N_l"]["C02_spillback"]
    c02_s2 = obs2["junctions"]["J1"]["corridor"]["N_s"]["C02_spillback"]
    assert c02_l2 == c02_s2 and c02_l2["closing_speed_mps"] > 0.0, f"Expected shared C02 closing speed >0, got {c02_l2}"
    return {"status": "PASS", "c09": c09_s, "c02": c02_l2}


def test_c12_wave_arrival_error(net: V2NetworkRegistry) -> dict[str, Any]:
    sensors = ZeroLeakageSensorEngine(net, seed=0)
    ws = WorldStateEngineV2(net, sensors)
    env = _make_stub_env(net)
    # Find link connecting J1 -> J2 (E outgoing of J1 == W incoming of J2)
    link_e = net.outgoing_edges["J1"]["E"]
    assert link_e in net.incoming_edges["J2"].values()
    in_j1 = net.incoming_edges["J1"]["W"]
    out_j2 = net.outgoing_edges["J2"]["E"]
    elen = net.edge_lengths[link_e]

    # t=5.0: veh on W_J1
    env.sim_time = 5.0
    env._latest_vehicles = [{"id": "w1", "type": "car", "road_id": in_j1, "lane_pos": 200.0, "speed": 10.0, "lat_center_m": 5.25, "ind": "s"}]
    ws.update(env, dt_step=5.0)

    # t=10.0: discharged from J1 onto link_e at speed 10.0 m/s -> pred_t = 10.0 + elen/10.0
    env.sim_time = 10.0
    env._latest_vehicles = [{"id": "w1", "type": "car", "road_id": link_e, "lane_pos": 15.0, "speed": 10.0, "lat_center_m": 5.25, "ind": "s"}]
    ws.update(env, dt_step=5.0)
    exp_arr = 10.0 + elen / 10.0

    # t = exp_arr + 6.5: w1 crosses J2 onto out_j2 -> observed error should be 6.5 s on W_J2 link_e!
    env.sim_time = exp_arr + 6.5
    env._latest_vehicles = [{"id": "w1", "type": "car", "road_id": out_j2, "lane_pos": 12.0, "speed": 10.0, "lat_center_m": 5.25, "ind": "s"}]
    obs3 = ws.update(env, dt_step=5.0)
    arm_j2 = next(a for a, e in net.incoming_edges["J2"].items() if e == link_e)
    c12 = obs3["junctions"]["J2"]["corridor"][f"{arm_j2}_s"]["C12_wave_error_s"]
    assert c12["samples"] == 1 and abs(c12["mean_arrival_error_s"] - 6.5) < 0.05 and c12["status"] == "observed", f"Unexpected C12: {c12}"
    return {"status": "PASS", "c12": c12}


def test_a12_no_silent_s_and_m06(net: V2NetworkRegistry) -> dict[str, Any]:
    sensors = ZeroLeakageSensorEngine(net, seed=0)
    ws = WorldStateEngineV2(net, sensors)
    env = _make_stub_env(net)
    eid = net.incoming_edges["J1"]["N"]
    elen = net.edge_lengths[eid]

    # Case 1: N ambulance with NO blinker (ind=""), phase 13 (EW straight GREEN -> N faces RED!)
    env.sim_time = 5.0
    env._signals["J1"] = JunctionSignalRuntime(junction_id="J1", current_phase=13, stage="GREEN", green_elapsed_s=5.0, last_lamp_state=net.green_state("J1", 13))
    vehs = [
        {"id": "amb_unk", "type": "ambulance", "road_id": eid, "lane_pos": elen - 20.0, "speed": 6.0, "lat_center_m": 5.25, "ind": ""},
        {"id": "cyc_1", "type": "cycle", "road_id": eid, "lane_pos": elen - 50.0, "speed": 2.5, "lat_center_m": 1.0, "ind": ""},
        {"id": "hc_1", "type": "handcart", "road_id": eid, "lane_pos": elen - 60.0, "speed": 1.0, "lat_center_m": 1.0, "ind": ""},
        {"id": "lt_1", "type": "long_truck", "road_id": eid, "lane_pos": elen - 80.0, "speed": 3.0, "lat_center_m": 3.5, "ind": ""},
        {"id": "ww_1", "type": "car", "road_id": eid, "lane_pos": elen - 90.0, "speed": 4.0, "lat_center_m": 8.0, "ind": "", "wrong_way": True},
        {"id": "ped_contam", "type": "pedestrian", "road_id": eid, "lane_pos": elen - 5.0, "speed": 1.2, "lat_center_m": 0.2, "ind": ""},
        {"id": "tw_norm", "type": "two_wheeler", "road_id": eid, "lane_pos": elen - 30.0, "speed": 2.0, "lat_center_m": 2.0, "ind": ""},
    ]
    env._latest_vehicles = vehs
    obs_red = ws.update(env, dt_step=5.0)
    amb_obs_red = obs_red["junctions"]["J1"]["ambulances"][0]
    assert amb_obs_red["A02_pose"]["observed_ind"] == "unknown"
    assert amb_obs_red["A06_turn_exit_clear"]["exit_turn"] == "unknown" and amb_obs_red["A06_turn_exit_clear"]["status"] == "unknown"
    assert amb_obs_red["A09_conflicts"]["shared_exit_conflicts"] is None and amb_obs_red["A09_conflicts"]["shared_exit_status"] == "unknown"
    assert amb_obs_red["A12_rem_green_vs_clear"]["rem_green_s"] == 0.0 and amb_obs_red["A12_rem_green_vs_clear"]["can_clear_in_green"] is False

    m06 = obs_red["junctions"]["J1"]["mixed"]["N_s"]["M06_slow_unusual"]
    assert m06["count"] == 4 and set(m06["by_class"].keys()) == {"cycle", "handcart", "long_truck", "wrong_way"}, f"Bad M06: {m06}"

    # Case 2: N straight GREEN (phase 12), ambulance closer with 's' blinker
    env.sim_time = 10.0
    env._signals["J1"] = JunctionSignalRuntime(junction_id="J1", current_phase=12, stage="GREEN", green_elapsed_s=5.0, last_lamp_state=net.green_state("J1", 12))
    env._latest_vehicles = [
        {"id": "amb_grn", "type": "ambulance", "road_id": eid, "lane_pos": elen - 15.0, "speed": 9.0, "lat_center_m": 5.25, "ind": "s"},
    ]
    obs_grn = ws.update(env, dt_step=5.0)
    amb_obs_grn = obs_grn["junctions"]["J1"]["ambulances"][0]
    assert amb_obs_grn["A12_rem_green_vs_clear"]["serving_movement"] is True
    assert amb_obs_grn["A12_rem_green_vs_clear"]["rem_green_s"] == 40.0
    assert amb_obs_grn["A12_rem_green_vs_clear"]["can_clear_in_green"] is True
    return {"status": "PASS", "a12_red": amb_obs_red["A12_rem_green_vs_clear"], "a12_green": amb_obs_grn["A12_rem_green_vs_clear"], "m06": m06}


def test_sensor_boundaries_and_leakage(net: V2NetworkRegistry) -> dict[str, Any]:
    # Static AST audit ensuring zero getRoute/getRouteIndex in sensors and world_state
    for p in (ROOT / "env" / "v2_sensors.py", ROOT / "env" / "v2_world_state.py"):
        tree = ast.parse(p.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr in ("getRoute", "getRouteIndex"):
                raise AssertionError(f"Route leakage attribute {node.attr} found in {p}")

    # Distance boundary test: 39.9 / 40.0 / 40.1 and 149.9 / 150.0 / 150.1
    sensors = ZeroLeakageSensorEngine(net, seed=0)
    eid = net.incoming_edges["J1"]["N"]
    elen = net.edge_lengths[eid]
    res_bounds: dict[str, Any] = {}
    for d in (39.9, 40.0, 40.1, 149.9, 150.0, 150.1):
        sensors_i = ZeroLeakageSensorEngine(net, seed=0)
        v = [{"id": "amb_b", "type": "ambulance", "road_id": eid, "lane_pos": elen - d, "speed": 6.0, "ind": "r"}]
        rd = sensors_i.observe_all_approaches(v, 5.0)["J1"]["N"]
        res_bounds[str(d)] = {"obs_40_r": rd.observed_counts_40m["r"], "zone_40_150": rd.zone_40_150_veh_count, "total_150": rd.total_veh_150m}

    assert res_bounds["39.9"]["obs_40_r"] == 1 and res_bounds["40.0"]["obs_40_r"] == 1
    assert res_bounds["40.1"]["obs_40_r"] == 0 and res_bounds["40.1"]["zone_40_150"] == 1
    assert res_bounds["149.9"]["total_150"] == 1 and res_bounds["150.0"]["total_150"] == 1
    assert res_bounds["150.1"]["total_150"] == 0

    # Permutation invariance when vehicles carry hidden downstream route metadata
    env1 = _make_stub_env(net)
    env2 = _make_stub_env(net)
    v_a = [{"id": "car1", "type": "car", "road_id": eid, "lane_pos": elen - 60.0, "speed": 6.0, "lat_center_m": 4.0, "ind": "", "_hidden_route": ["a", "b", "c"]}]
    v_b = [{"id": "car1", "type": "car", "road_id": eid, "lane_pos": elen - 60.0, "speed": 6.0, "lat_center_m": 4.0, "ind": "", "_hidden_route": ["x", "y", "z"]}]
    ws1 = WorldStateEngineV2(net, ZeroLeakageSensorEngine(net, seed=0))
    ws2 = WorldStateEngineV2(net, ZeroLeakageSensorEngine(net, seed=0))
    env1.sim_time = 5.0
    env2.sim_time = 5.0
    env1._latest_vehicles = v_a
    env2._latest_vehicles = v_b
    o1 = json.dumps(ws1.update(env1, 5.0), sort_keys=True)
    o2 = json.dumps(ws2.update(env2, 5.0), sort_keys=True)
    assert o1 == o2, "Hidden downstream route field affected WorldStateEngineV2 output!"
    return {"status": "PASS", "boundaries": res_bounds, "route_permutation_invariant": True}


def test_live_sumo_40_features(net: V2NetworkRegistry) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    rfile = ROOT / "sumo_net" / "v2" / "demand_v2" / "amb_bus_blocked_s15_3600s.rou.xml"
    env = IndianTrafficEnvV2(rfile, action_mode="comb_24p", dt=1.0, seed=15, scenario="amb_bus_blocked", enable_pedestrians=True, vtypes_profile="damped_balanced")
    sensors = ZeroLeakageSensorEngine(net, seed=15)
    ws = WorldStateEngineV2(net, sensors)
    env.reset(seed=15)
    obs: dict[str, Any] = {}
    sample_amb: dict[str, Any] | None = None
    try:
        for st in range(30):
            rd = sensors.observe_all_approaches(env._latest_vehicles, env.sim_time)
            acts = {jid: 12 if (st % 2 == 0) else 13 for jid in JUNCTION_IDS}
            env.step(acts, duration_sec=DECISION_INTERVAL_SEC)
            obs = ws.update(env, dt_step=DECISION_INTERVAL_SEC, preempt_flags={"J1": st >= 6}, readings=rd)
            if sample_amb is None:
                for jid in JUNCTION_IDS:
                    if obs["junctions"][jid]["ambulances"]:
                        sample_amb = obs["junctions"][jid]["ambulances"][0]
                        break
    finally:
        env.close()

    # Build 40-row traceability table across all 40 registered IDs
    j1 = obs["junctions"]["J1"]
    m_ns = j1["movements"]["N_s"]
    c_ns = j1["corridor"]["N_s"]
    x_ns = j1["mixed"]["N_s"]
    net_o = obs["network"]
    amb_o = sample_amb or {}

    lookup: dict[str, tuple[str, Any]] = {
        "S01": ("junction.movements[*].S01_indication", m_ns["S01_indication"]),
        "S02": ("junction.S02_conflict_box", j1["S02_conflict_box"]),
        "S03": ("junction.S03_pedestrians", j1["S03_pedestrians"]["N"]),
        "S04": ("junction.movements[*].S04_unserved", m_ns["S04_unserved"]),
        "S05": ("junction.S05_authority", j1["S05_authority"]),
        "S06": ("junction.movements[*].S06_late_entrants", m_ns["S06_late_entrants"]),
        "C01": ("junction.corridor[*].C01_exit_space", c_ns["C01_exit_space"]),
        "C02": ("junction.corridor[*].C02_spillback", c_ns["C02_spillback"]),
        "C03": ("junction.corridor[*].C03_released_waves", c_ns["C03_released_waves"]),
        "C04": ("junction.corridor[*].C04_usable_green_s", c_ns["C04_usable_green_s"]),
        "C05": ("junction.corridor[*].C05_competing_feeders", c_ns["C05_competing_feeders"]),
        "C06": ("junction.corridor[*].C06_green_no_flow", c_ns["C06_green_no_flow"]),
        "C07": ("junction.corridor[*].C07_freshness", c_ns["C07_freshness"]),
        "C08": ("junction.corridor[*].C08_far_outlet", c_ns["C08_far_outlet"]),
        "C09": ("junction.corridor[*].C09_side_inflow", c_ns["C09_side_inflow"]),
        "C10": ("junction.corridor[*].C10_turn_split", c_ns["C10_turn_split"]),
        "C11": ("junction.corridor[*].C11_deferred_priority", c_ns["C11_deferred_priority"]),
        "C12": ("junction.corridor[*].C12_wave_error_s", c_ns["C12_wave_error_s"]),
        "C13": ("junction.corridor[*].C13_discharge", c_ns["C13_discharge"]),
        "C14": ("network.C14_boundary_held", net_o["C14_boundary_held"]),
        "C15": ("network.C15_circular_blockage", net_o["C15_circular_blockage"]),
        "A01": ("junction.ambulances[*].A01_status", amb_o.get("A01_status")),
        "A02": ("junction.ambulances[*].A02_pose", amb_o.get("A02_pose")),
        "A03": ("junction.ambulances[*].A03_connected_path", amb_o.get("A03_connected_path")),
        "A04": ("junction.ambulances[*].A04_blockers", amb_o.get("A04_blockers")),
        "A05": ("junction.ambulances[*].A05_yielding_space", amb_o.get("A05_yielding_space")),
        "A06": ("junction.ambulances[*].A06_turn_exit_clear", amb_o.get("A06_turn_exit_clear")),
        "A07": ("junction.ambulances[*].A07_arrival_bounds", amb_o.get("A07_arrival_bounds")),
        "A08": ("junction.ambulances[*].A08_progress", amb_o.get("A08_progress")),
        "A09": ("junction.ambulances[*].A09_conflicts", amb_o.get("A09_conflicts")),
        "A10": ("junction.ambulances[*].A10_delay_cause", amb_o.get("A10_delay_cause")),
        "A11": ("junction.ambulances[*].A11_handoff", amb_o.get("A11_handoff")),
        "A12": ("junction.ambulances[*].A12_rem_green_vs_clear", amb_o.get("A12_rem_green_vs_clear")),
        "A13": ("junction.ambulances[*].A13_roadway_id", amb_o.get("A13_roadway_id")),
        "M01": ("junction.mixed[*].M01_front_row_intent", x_ns["M01_front_row_intent"]),
        "M02": ("junction.mixed[*].M02_kerb_width_loss", x_ns["M02_kerb_width_loss"]),
        "M03": ("junction.mixed[*].M03_local_rules", x_ns["M03_local_rules"]),
        "M04": ("junction.mixed[*].M04_capacity_loss", x_ns["M04_capacity_loss"]),
        "M05": ("junction.mixed[*].M05_pax_uncertainty", x_ns["M05_pax_uncertainty"]),
        "M06": ("junction.mixed[*].M06_slow_unusual", x_ns["M06_slow_unusual"]),
    }
    rows: list[dict[str, Any]] = []
    for fid in FEATURE_REGISTER_IDS:
        path_desc, payload = lookup[fid]
        present = isinstance(payload, dict) and len(payload) > 0
        status_tag = payload.get("status", "missing") if isinstance(payload, dict) else "missing"
        rows.append(
            {
                "feature_id": fid,
                "schema_path": path_desc,
                "present_live": present,
                "epistemic_tag": status_tag,
                "sample_json": json.dumps(payload, sort_keys=True),
            }
        )
    assert len(rows) == 40 and all(r["present_live"] for r in rows), f"Missing live feature rows: {[r['feature_id'] for r in rows if not r['present_live']]}"
    return {"status": "PASS", "feature_count": len(rows), "sample_amb_observed": sample_amb is not None}, rows


def main() -> None:
    REV3_DIR.mkdir(parents=True, exist_ok=True)
    net = V2NetworkRegistry()
    r_a05 = test_a05_three_bus_refuge(net)
    r_c09 = test_c09_and_c02_once_per_edge(net)
    r_c12 = test_c12_wave_arrival_error(net)
    r_a12 = test_a12_no_silent_s_and_m06(net)
    r_sens = test_sensor_boundaries_and_leakage(net)
    r_live, rows = test_live_sumo_40_features(net)

    with (REV3_DIR / "feature_traceability_40.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    summary = {
        "a05_three_bus_refuge": r_a05,
        "c09_c02_once_per_edge": r_c09,
        "c12_wave_arrival_error": r_c12,
        "a12_no_silent_s_and_m06": r_a12,
        "sensor_boundaries_and_leakage": r_sens,
        "live_sumo_40_features": r_live,
    }
    (REV3_DIR / "f04_world_state_audit.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[F04] ALL 6 CHECKS PASSED; 40/40 feature traceability written to", REV3_DIR)


if __name__ == "__main__":
    main()
