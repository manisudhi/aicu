"""S01 (24 Signal States, Full-Body Box Overhang, Timers, 0.26m Sidewalk Audit) & P01 (Pedestrian Safety & Tracing).

Outputs:
  results/v2_rev2/signal_state_results.csv
  results/v2_rev2/transition_results.csv
  results/v2_rev2/pedestrian_events.csv
  results/v2_rev2/s01_p01_summary.json
"""
from __future__ import annotations

import csv
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from env.v2_baselines import MaxPressureV2Controller
from env.v2_network import ARMS, JUNCTION_IDS, V2NetworkRegistry
from env.v2_sensors import ZeroLeakageSensorEngine
from env.v2_traffic_env import (
    DECISION_INTERVAL_SEC,
    IndianTrafficEnvV2,
    MIN_ALL_RED_SEC,
    MIN_GREEN_SEC,
    YELLOW_DURATION_SEC,
)

REV2_DIR = Path(os.environ.get("V2_RESULTS_DIR", str(ROOT / "results" / "v2_rev3")))


def run_s01_signal_and_transition_suite() -> dict[str, Any]:
    rou_mixed = ROOT / "sumo_net" / "v2" / "demand_v2" / "mixed_s0_3600s.rou.xml"
    net = V2NetworkRegistry()
    sig_rows: list[dict[str, Any]] = []
    trans_rows: list[dict[str, Any]] = []

    # 1. Exhaustive 24 x 6 = 144 phase-junction activation test + SUMO TLS lamp verification
    env = IndianTrafficEnvV2(rou_mixed, action_mode="comb_24p", dt=1.0, seed=0, enable_pedestrians=False, protect_unsafe_legacy=False)
    env.reset(seed=0)
    try:
        # Advance 1 step to populate vehicles
        env.step({j: 4 for j in JUNCTION_IDS})
        for p in range(24):
            # Hold green long enough so min_green is met on all switches
            for j in JUNCTION_IDS:
                env._signals[j].green_elapsed_s = MIN_GREEN_SEC + 5.0
                env._signals[j].stage = "GREEN"
                env._signals[j].current_phase = (p - 1) % 24
            env._latest_vehicles = []  # Clear exits for clean acceptance matrix
            snap = env.step({j: p for j in JUNCTION_IDS})
            # Complete transition (3s yellow + 2s all-red = 5s) + 1 step to enter target GREEN
            snap2 = env.step({j: p for j in JUNCTION_IDS})
            for j in JUNCTION_IDS:
                got_p = snap2["signals"][j]["phase"]
                got_stage = snap2["signals"][j]["stage"]
                got_lamp = snap2["signals"][j]["state"]
                exp_lamp = net.green_state(j, p)
                # Strip ped indices when checking vehicle links
                veh_match = all(got_lamp[vl.index] == exp_lamp[vl.index] for vl in net.vehicle_links[j])
                accepted = (got_p == p) and (got_stage == "GREEN") and veh_match
                sig_rows.append(
                    {
                        "test_type": "acceptance_144",
                        "junction": j,
                        "requested_phase": p,
                        "accepted": accepted,
                        "resulting_phase": got_p,
                        "stage": got_stage,
                        "lamp_state": got_lamp,
                        "reason": "ok" if accepted else "mismatch",
                    }
                )

        # Deliberate rejection cases (min_green, exit blocked, ped lock, all blocked)
        # a) min_green_hold
        env._signals["J1"].stage = "GREEN"
        env._signals["J1"].current_phase = 4
        env._signals["J1"].green_elapsed_s = 2.0
        env._latest_vehicles = []
        feas_mg, meta_mg = env.feasible_phases("J1", preempt_urgent=False)
        sig_rows.append(
            {
                "test_type": "deliberate_rejection_min_green",
                "junction": "J1",
                "requested_phase": 5,
                "accepted": 5 not in feas_mg,
                "resulting_phase": feas_mg[0] if feas_mg else -1,
                "stage": "GREEN",
                "lamp_state": "",
                "reason": "min_green_rejected_5" if 5 not in feas_mg else "FAILED_min_green",
            }
        )

        # b) full-body rear overhang protruding into J1 junction box after nose exited onto J1_to_J2
        env._signals["J1"].stage = "GREEN"
        env._signals["J1"].current_phase = 4
        env._signals["J1"].green_elapsed_s = 15.0
        j1_x, j1_y = net.junction_box_polygons["J1"].centroid.x, net.junction_box_polygons["J1"].centroid.y
        # Nose 3m east of junction center while junction box extends ~14m -> wait place nose at j1_x + 15.5 (outside box ~14m) heading East (angle=90), length=10.5m -> rear is at j1_x + 5.0 (INSIDE J1 box!)
        b_maxx = net.junction_box_polygons["J1"].bounds[2]
        env._latest_vehicles = [
            {
                "id": "overhang_bus",
                "type": "bus",
                "x": b_maxx + 1.5,
                "y": j1_y,
                "angle": 90.0,
                "speed": 0.5,
                "length": 10.5,
                "width": 2.5,
                "road_id": net.outgoing_edges["J1"]["E"],
                "lane_id": f"{net.outgoing_edges['J1']['E']}_1",
                "lane_pos": 2.0,
                "ind": "",
            }
        ]
        box_occ, clr_s = env._update_box_occupancy_and_clear_time("J1")
        sig_rows.append(
            {
                "test_type": "full_body_bus_overhang",
                "junction": "J1",
                "requested_phase": 5,
                "accepted": bool(box_occ and clr_s > 0.0),
                "resulting_phase": -1,
                "stage": "BOX_OCCUPIED" if box_occ else "CLEAR",
                "lamp_state": "",
                "reason": f"box_occ={box_occ},clear_s={clr_s}",
            }
        )
    finally:
        env.close()

    # 2. Transition timing parity dt=1.0 vs dt=0.25 (yellow=3.0s, all_red>=2.0s, zero lowercase g)
    for dt_val in (1.0, 0.25):
        env_t = IndianTrafficEnvV2(rou_mixed, action_mode="comb_24p", dt=dt_val, seed=0, enable_pedestrians=False)
        env_t.reset(seed=0)
        try:
            env_t.step({j: 12 for j in JUNCTION_IDS})
            for j in JUNCTION_IDS:
                env_t._signals[j].green_elapsed_s = 15.0
                env_t._latest_vehicles = []
            env_t.step({j: 13 for j in JUNCTION_IDS}, duration_sec=DECISION_INTERVAL_SEC, record_substeps=True)
            hist = list(env_t._substep_history)
            env_t._substep_history.clear()
            # Filter substeps AFTER requesting switch from 4 -> 5
            sw_hist = hist[-int(round(DECISION_INTERVAL_SEC / dt_val)):]
            y_steps = [h for h in sw_hist if h["signals"]["J1"]["stage"] == "YELLOW"]
            r_steps = [h for h in sw_hist if h["signals"]["J1"]["stage"] == "ALL_RED"]
            lowercase_g_hits = 0
            for h in sw_hist:
                st_str = h["signals"]["J1"]["state"]
                veh_part = "".join(st_str[vl.index] for vl in net.vehicle_links["J1"])
                if "g" in veh_part:
                    lowercase_g_hits += 1
            y_dur = round(len(y_steps) * dt_val, 3)
            r_dur = round(len(r_steps) * dt_val, 3)
            passed_dt = abs(y_dur - YELLOW_DURATION_SEC) < 1e-6 and abs(r_dur - MIN_ALL_RED_SEC) < 1e-6 and lowercase_g_hits == 0
            trans_rows.append(
                {
                    "test_id": f"timer_parity_dt_{dt_val}",
                    "dt_sec": dt_val,
                    "yellow_sec": y_dur,
                    "all_red_sec": r_dur,
                    "lowercase_g_count": lowercase_g_hits,
                    "status": "PASS" if passed_dt else "FAIL",
                }
            )
        finally:
            env_t.close()

    with (REV2_DIR / "signal_state_results.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(sig_rows[0].keys()))
        w.writeheader()
        w.writerows(sig_rows)

    with (REV2_DIR / "transition_results.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(trans_rows[0].keys()))
        w.writeheader()
        w.writerows(trans_rows)

    acc_pass = sum(1 for r in sig_rows if r["accepted"])
    return {
        "signal_tests_passed": acc_pass,
        "signal_tests_total": len(sig_rows),
        "transition_tests": trans_rows,
    }


def run_p01_pedestrian_suite() -> dict[str, Any]:
    net = V2NetworkRegistry()
    ped_rows: list[dict[str, Any]] = []
    incidents_detail: list[dict[str, Any]] = []
    min_ped_dist_overall = float("inf")
    min_ped_ttc_overall = float("inf")

    scenarios_runs = [
        ("ped_school", ROOT / "sumo_net" / "v2" / "demand_v2" / "ped_school_s0_3600s.rou.xml", 180.0, False),
        ("ped_station", ROOT / "sumo_net" / "v2" / "demand_v2" / "ped_station_s10_3600s.rou.xml", 180.0, False),
        ("ped_market_preempt", ROOT / "sumo_net" / "v2" / "demand_v2" / "ped_market_s15_3600s.rou.xml", 180.0, True),
        ("ped_random", ROOT / "sumo_net" / "v2" / "demand_v2" / "ped_random_s0_3600s.rou.xml", 180.0, False),
        ("ped_market_3600s", ROOT / "sumo_net" / "v2" / "demand_v2" / "ped_market_s15_3600s.rou.xml", 3600.0, True),
    ]

    for label, rfile, dur_s, do_preempt in scenarios_runs:
        sc_tag = label.replace("_preempt", "").replace("_3600s", "")
        env = IndianTrafficEnvV2(rfile, action_mode="comb_24p", dt=1.0, seed=0, scenario=sc_tag, enable_pedestrians=True)
        sensors = ZeroLeakageSensorEngine(net, seed=0)
        ctrl = MaxPressureV2Controller("comb_24p", net)
        env.reset(seed=0)
        kerb_intrusions = 0
        steps = int(dur_s // DECISION_INTERVAL_SEC)
        try:
            for st_i in range(steps):
                rd = sensors.observe_all_approaches(env._latest_vehicles, env.sim_time)
                acts, pflags = ctrl.select_actions(env, rd)
                if do_preempt and 4 <= (st_i % 24) <= 10:
                    pflags["J4"] = True
                    pflags["J5"] = True
                env.step(acts, preempt_flags=pflags, duration_sec=DECISION_INTERVAL_SEC)
                # S01 check: inspect pedestrian positions on sidewalks relative to 10.50..10.76m kerb
                for prec in env.pedestrians.peds.values():
                    if prec.road_id and not prec.road_id.startswith(":"):
                        # Incoming/outgoing edge lateral distance from road centerline
                        # Compare against road axis
                        for jid in JUNCTION_IDS:
                            for arm in ARMS:
                                e_in = net.incoming_edges[jid][arm]
                                if prec.road_id == e_in:
                                    # Road in grid_2x3: horizontal edges have fixed y, vertical fixed x
                                    c_y = net.junction_centers[jid][1]
                                    c_x = net.junction_centers[jid][0]
                                    lat_off = abs(prec.y - c_y) if arm in ("E", "W") else abs(prec.x - c_x)
                                    if 10.45 <= lat_off < 10.76:
                                        kerb_intrusions += 1
            rep = env.pedestrians.safety
            min_ped_dist_overall = min(min_ped_dist_overall, rep.min_ped_veh_dist_m)
            min_ped_ttc_overall = min(min_ped_ttc_overall, rep.min_ped_veh_ttc_s)
            true_viol = sum(1 for tr in rep.incident_traces if tr["classification"] == "true_violation")
            prem_rel = sum(1 for tr in rep.incident_traces if tr["classification"] == "premature_signal_release")
            bnd_ent = sum(1 for tr in rep.incident_traces if tr["classification"] == "boundary_step_entry")
            ok_run = (
                len(rep.marked_clear_while_occupied) == 0
                and len(rep.vehicle_entered_occupied_crossing) == 0
                and len(rep.entered_during_dont_walk) == 0
                and len(rep.ped_pose_jumps) == 0
            )
            ped_rows.append(
                {
                    "run_label": label,
                    "duration_s": dur_s,
                    "spawned": rep.total_spawned,
                    "completed": rep.total_crossings_completed,
                    "dont_walk_entries": len(rep.entered_during_dont_walk),
                    "clearance_entries": len(rep.entered_during_clearance),
                    "veh_occ_crossing": len(rep.vehicle_entered_occupied_crossing),
                    "marked_clear_occ": len(rep.marked_clear_while_occupied),
                    "pose_jumps": len(rep.ped_pose_jumps),
                    "preempt_finished_safely": rep.crossings_started_under_preemption_finished_safely,
                    "min_dist_m": round(rep.min_ped_veh_dist_m, 3) if rep.min_ped_veh_dist_m < 1e6 else None,
                    "min_ttc_s": round(rep.min_ped_veh_ttc_s, 3) if rep.min_ped_veh_ttc_s < 1e6 else None,
                    "kerb_intrusions_ticks": kerb_intrusions,
                    "true_violations": true_viol,
                    "premature_releases": prem_rel,
                    "boundary_entries": bnd_ent,
                    "incident_episodes": len(rep.incident_episodes),
                    "status": "PASS" if ok_run else "FAIL",
                }
            )
            if rep.incident_traces:
                incidents_detail.append({"run": label, "traces": rep.incident_traces[:15], "episodes": rep.incident_episodes})
        finally:
            env.close()

    with (REV2_DIR / "pedestrian_events.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(ped_rows[0].keys()))
        w.writeheader()
        w.writerows(ped_rows)

    return {
        "ped_runs": ped_rows,
        "incidents_detail": incidents_detail,
        "min_ped_dist_m": min_ped_dist_overall,
        "min_ped_ttc_s": min_ped_ttc_overall,
    }


def main() -> None:
    REV2_DIR.mkdir(parents=True, exist_ok=True)
    s01 = run_s01_signal_and_transition_suite()
    p01 = run_p01_pedestrian_suite()
    summary = {"S01": s01, "P01": p01}
    (REV2_DIR / "s01_p01_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[S01]", s01["signal_tests_passed"], "/", s01["signal_tests_total"], "transitions:", s01["transition_tests"])
    print("[P01] Pedestrian suite summary:")
    for r in p01["ped_runs"]:
        print(" ", r)


if __name__ == "__main__":
    main()
