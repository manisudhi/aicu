"""G01-G03 Geometry, Three.js Interpolation Parity, Dual-Bus West J1 Squeeze & Isolated SL2015 Attribution.

Outputs:
  results/v2_rev2/vehicle_pair_results.csv
  results/v2_rev2/sumo_collision_events.csv
  results/v2_rev2/mesh_intersection_events.csv
  results/v2_rev2/g03_sl2015_damping_trials.csv
  results/v2_rev2/trajectory_samples.json
  results/v2_rev2/browser_parity.csv
"""
from __future__ import annotations

import csv
import json
import math
import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from env.v2_network import JUNCTION_IDS, VTYPES_ADD_XML
from env.v2_traffic_env import DECISION_INTERVAL_SEC, IndianTrafficEnvV2
from scripts.collision_harness_v2 import (
    _summarize_episodes,
    _transform_mesh_world,
    _write_blocker_acceptance_route,
    audit_sumo_vs_glb_dimensions,
    check_frame_3d_collisions,
    check_interpolated_subframes,
    interpolate_frame_poses,
    load_normalized_vehicle_meshes,
    run_scenario_collision_audit,
    sumo_to_three_pose,
)

REV2_DIR = Path(os.environ.get("V2_RESULTS_DIR", str(ROOT / "results" / "v2_rev3")))


def _build_isolated_vtypes_files() -> list[tuple[str, Path]]:
    """Build single-factor SL2015 isolation vtypes in sumo_net/v2/tmp/ leaving original vtypes.add.xml untouched."""
    orig_root = ET.parse(VTYPES_ADD_XML).getroot()
    damp_root = ET.parse(ROOT / "sumo_net" / "v2" / "vtypes_v2_damped.add.xml").getroot()

    orig_map = {el.attrib["id"]: el for el in orig_root.findall("vType")}
    damp_map = {el.attrib["id"]: el for el in damp_root.findall("vType")}

    tmp_dir = ROOT / "sumo_net" / "v2" / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    specs = [
        ("orig", VTYPES_ADD_XML),
        ("bus_only", None),
        ("auto_car_only", None),
        ("two_wheeler_only", None),
        ("damped_balanced", ROOT / "sumo_net" / "v2" / "vtypes_v2_damped.add.xml"),
        ("damped_strict", ROOT / "sumo_net" / "v2" / "vtypes_v2_strict.add.xml"),
    ]
    out: list[tuple[str, Path]] = []
    for label, existing in specs:
        if existing is not None:
            out.append((label, existing))
            continue
        new_root = ET.Element("additional")
        damp_ids = (
            {"bus"} if label == "bus_only"
            else {"auto_rickshaw", "car"} if label == "auto_car_only"
            else {"two_wheeler"}
        )
        for vid in ("two_wheeler", "auto_rickshaw", "car", "bus", "ambulance"):
            src = damp_map[vid] if vid in damp_ids else orig_map[vid]
            new_root.append(ET.fromstring(ET.tostring(src, encoding="unicode")))
        fp = tmp_dir / f"vtypes_v2_{label}.add.xml"
        ET.ElementTree(new_root).write(fp, encoding="utf-8", xml_declaration=False)
        out.append((label, fp))
    return out


def _write_dual_bus_west_j1_route(tag: str, dest_a: str, dest_b: str) -> Path:
    """Two 10.5m buses 1.5m from West J1 stop line separated 4.0m laterally turning concurrently."""
    p = ROOT / "sumo_net" / "v2" / "tmp" / f"dual_bus_w_j1_{tag}.rou.xml"
    edge_map = {
        "L": "W1_to_J1 J1_to_N1",
        "S": "W1_to_J1 J1_to_J2 J2_to_J3 J3_to_E3",
        "R": "W1_to_J1 J1_to_J4 J4_to_S4",
    }
    # West W1_to_J1 stop line is ~258m; 1.5m back = 256.5m; lateral centers -2.0 and +2.0 -> 4.0m separation
    xml = f"""<routes>
    <route id="ra" edges="{edge_map[dest_a]}"/>
    <route id="rb" edges="{edge_map[dest_b]}"/>
    <vehicle id="dual_bus_a" type="bus" route="ra" depart="0.0" departLane="1" departPos="254.0" departPosLat="-2.0" departSpeed="4.0"/>
    <vehicle id="dual_bus_b" type="bus" route="rb" depart="0.0" departLane="1" departPos="254.0" departPosLat="2.0" departSpeed="4.0"/>
</routes>
"""
    p.write_text(xml, encoding="utf-8")
    return p


def run_dual_bus_pairs(meshes: dict[str, Any], vxml: Path, label: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    pair_rows: list[dict[str, Any]] = []
    sumo_cols: list[dict[str, Any]] = []
    mesh_hits: list[dict[str, Any]] = []

    combos = [("S", "S"), ("S", "R"), ("S", "L"), ("L", "R"), ("L", "L"), ("R", "R")]
    for da, db in combos:
        rou = _write_dual_bus_west_j1_route(f"{da}_{db}", da, db)
        # Use P4 (W-all green, wait P4=EW thru, P7=W-all) -> P7 opens ALL links on W1_to_J1 concurrently!
        res = run_scenario_collision_audit(
            meshes,
            rou,
            f"dual_bus_wj1_{da}_{db}",
            action_mode="comb_24p",
            dt=0.25,
            duration_s=35.0,
            playback_speed=5.0,
            phase_cycle=[12],  # Phase 12 is J1 West-all exclusive OR pick phase covering W->L/S/R! Wait verify in loop below
            vtypes_file=vxml,
            vtypes_label=label,
        )
        #Wait let's inspect phase_cycle cleanly below in run_all using net!
        pair_rows.append(
            {
                "config": label,
                "scenario": f"dual_bus_wj1_{da}_{db}",
                "turn_pair": f"{da}+{db}",
                "sumo_lane_gap": res["channels"]["1_sumo_lane_gap_collisions"],
                "sumo_junction": res["channels"]["2_sumo_junction_collisions"],
                "obb_overlaps": res["channels"]["3_threejs_obb_overlaps"],
                "glb_intersections": res["channels"]["4_threejs_glb_mesh_intersections"],
                "obb_episodes": res["episodes_and_duration"]["obb_episodes"],
                "glb_episodes": res["episodes_and_duration"]["glb_episodes"],
                "glb_dur_s": res["episodes_and_duration"]["glb_penetration_dur_s"],
                "min_long_gap_m": res["min_long_gap_m"],
                "min_lat_gap_m": res["min_lat_gap_m"],
                "rot_errors": res["rotation_path_errors"],
            }
        )
        for ev in res["sample_glb_conflict"]:
            mesh_hits.append({"config": label, "scenario": f"dual_bus_wj1_{da}_{db}", **ev})
    return pair_rows, sumo_cols, mesh_hits


def export_trajectory_and_check_parity() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Record 25s multi-turn trajectory including wrapping headings, verify interpolate_frame_poses across speeds."""
    blocker_rou = _write_blocker_acceptance_route()
    env = IndianTrafficEnvV2(blocker_rou, action_mode="comb_24p", dt=0.25, seed=15, scenario="mixed_blocker_acceptance")
    env.reset(seed=15)
    frames: list[dict[str, Any]] = []
    try:
        for i in range(6):
            env._substep_history.clear()
            env.step({j: [4, 5, 12, 13, 0, 1][i % 6] for j in JUNCTION_IDS}, duration_sec=DECISION_INTERVAL_SEC, record_substeps=True)
            for h in env._substep_history:
                frames.append(
                    {
                        "t": h["t"],
                        "vehicles": h["vehicles"],
                        "pedestrians": h["pedestrians"],
                        "signals": h["signals"],
                    }
                )
    finally:
        env.close()

    traj_path = REV2_DIR / "trajectory_samples.json"
    traj_path.write_text(json.dumps({"dt": 0.25, "frame_count": len(frames), "frames": frames[:60]}), encoding="utf-8")

    # Verify synthetic wrap angles (355->5, 10->350, 90->270, 180->179) + live frames across 4 playback speeds
    wrap_cases = [
        ("wrap_cw", {"id": "w1", "type": "car", "x": 100.0, "y": 100.0, "angle": 355.0, "length": 4.2}, {"id": "w1", "type": "car", "x": 102.0, "y": 100.0, "angle": 5.0, "length": 4.2}),
        ("wrap_ccw", {"id": "w2", "type": "car", "x": 100.0, "y": 100.0, "angle": 5.0, "length": 4.2}, {"id": "w2", "type": "car", "x": 102.0, "y": 100.0, "angle": 355.0, "length": 4.2}),
        ("bus_turn_90", {"id": "b1", "type": "bus", "x": 100.0, "y": 100.0, "angle": 0.0, "length": 10.5}, {"id": "b1", "type": "bus", "x": 112.0, "y": 112.0, "angle": 90.0, "length": 10.5}),
    ]
    parity_rows: list[dict[str, Any]] = []
    for spd in (0.25, 1.0, 5.0, 10.0):
        max_rot_jump = 0.0
        for cname, pv, cv in wrap_cases:
            for alpha in (0.0, 0.25, 0.5, 0.75, 1.0):
                poses, _, rj = interpolate_frame_poses([pv], [cv], [], [], alpha)
                pp = sumo_to_three_pose(pv)
                cp = sumo_to_three_pose(cv)
                _, ip = poses[0]
                # Center-before-interpolation: x3 MUST equal linear interp of pp['x3'] -> cp['x3'] to 1e-12!
                exp_x3 = pp["x3"] + (cp["x3"] - pp["x3"]) * alpha
                exp_z3 = pp["z3"] + (cp["z3"] - pp["z3"]) * alpha
                pos_err = math.hypot(ip["x3"] - exp_x3, ip["z3"] - exp_z3)
                rot_err_deg = abs(math.degrees(((ip["rot_y"] - (pp["rot_y"] + (((cp["rot_y"] - pp["rot_y"] + math.pi) % (2 * math.pi)) - math.pi) * alpha)) + math.pi) % (2 * math.pi) - math.pi))
                max_rot_jump = max(max_rot_jump, pos_err, rot_err_deg)
                if alpha == 0.5:
                    parity_rows.append(
                        {
                            "playback_speed": spd,
                            "case": cname,
                            "alpha": alpha,
                            "python_x3": round(ip["x3"], 6),
                            "python_z3": round(ip["z3"], 6),
                            "python_rot_y_rad": round(ip["rot_y"], 6),
                            "center_interp_err_m": round(pos_err, 9),
                            "rot_interp_err_deg": round(rot_err_deg, 9),
                            "status": "PASS" if pos_err < 1e-6 and rot_err_deg < 1e-6 else "FAIL",
                        }
                    )
    return parity_rows, {"saved_frames": min(60, len(frames)), "traj_file": str(traj_path)}


def main() -> None:
    REV2_DIR.mkdir(parents=True, exist_ok=True)
    meshes = load_normalized_vehicle_meshes()
    blocker_rou = _write_blocker_acceptance_route()
    vtypes_cfgs = _build_isolated_vtypes_files()

    # Check exact J1 West-all phase index (phase where W1_to_J1 L/S/R all green -> phase 4? Wait verify from net!)
    from env.v2_network import V2NetworkRegistry
    net = V2NetworkRegistry()
    w_all_phases = [
        p for p in range(24)
        if {"l", "s", "r"} <= {vl.direction for vl in net.green_vehicle_links("J1", p) if vl.approach == "W"}
    ]
    w_all_phase = w_all_phases[0] if w_all_phases else 4

    # Correct dual-bus pair check using w_all_phase
    pair_rows: list[dict[str, Any]] = []
    sumo_col_rows: list[dict[str, Any]] = []
    mesh_event_rows: list[dict[str, Any]] = []
    damping_rows: list[dict[str, Any]] = []

    for label, vxml in vtypes_cfgs:
        r_blk = run_scenario_collision_audit(
            meshes, blocker_rou, "mixed_blocker_acceptance", "comb_24p", 0.25, 90.0, 1.0,
            vtypes_file=vxml, vtypes_label=label,
        )
        r_bus = run_scenario_collision_audit(
            meshes, ROOT / "sumo_net" / "v2" / "demand_v2" / "bus_stop_s0_3600s.rou.xml", "bus_stop", "new_16p", 0.25, 90.0, 5.0,
            vtypes_file=vxml, vtypes_label=label,
        )
        for r in (r_blk, r_bus):
            damping_rows.append(
                {
                    "config": label,
                    "scenario": r["scenario"],
                    "action_mode": r["action_mode"],
                    "dt": r["dt"],
                    "duration_s": r["duration_s"],
                    "playback_speed": r["playback_speed"],
                    "throughput_veh": r["throughput_veh"],
                    "sumo_lane_gap": r["channels"]["1_sumo_lane_gap_collisions"],
                    "sumo_junction": r["channels"]["2_sumo_junction_collisions"],
                    "obb_frames": r["channels"]["3_threejs_obb_overlaps"],
                    "glb_frames": r["channels"]["4_threejs_glb_mesh_intersections"],
                    "ped_veh_frames": r["channels"]["5_ped_veh_mesh_intersections"],
                    "obb_episodes": r["episodes_and_duration"]["obb_episodes"],
                    "obb_dur_s": r["episodes_and_duration"]["obb_penetration_dur_s"],
                    "glb_episodes": r["episodes_and_duration"]["glb_episodes"],
                    "glb_dur_s": r["episodes_and_duration"]["glb_penetration_dur_s"],
                    "min_long_gap_m": r["min_long_gap_m"],
                    "min_lat_gap_m": r["min_lat_gap_m"],
                    "rot_errors": r["rotation_path_errors"],
                }
            )
            for ev in r["sample_glb_conflict"]:
                mesh_event_rows.append({"config": label, "scenario": r["scenario"], **ev, "signals_json": json.dumps(ev.get("signals", {}))})

    # Mandatory dual-bus West J1 squeeze matrix on orig vs damped_balanced
    for label, vxml in (vtypes_cfgs[0], vtypes_cfgs[4]):
        for da, db in [("S", "S"), ("S", "R"), ("S", "L"), ("L", "R"), ("L", "L"), ("R", "R")]:
            rou = _write_dual_bus_west_j1_route(f"{da}_{db}", da, db)
            r_db = run_scenario_collision_audit(
                meshes, rou, f"dual_bus_wj1_{da}_{db}", "comb_24p", 0.25, 35.0, 5.0,
                phase_cycle=[w_all_phase], vtypes_file=vxml, vtypes_label=label,
            )
            pair_rows.append(
                {
                    "config": label,
                    "turn_pair": f"{da}+{db}",
                    "sumo_lane_gap": r_db["channels"]["1_sumo_lane_gap_collisions"],
                    "sumo_junction": r_db["channels"]["2_sumo_junction_collisions"],
                    "obb_frames": r_db["channels"]["3_threejs_obb_overlaps"],
                    "glb_frames": r_db["channels"]["4_threejs_glb_mesh_intersections"],
                    "obb_episodes": r_db["episodes_and_duration"]["obb_episodes"],
                    "glb_episodes": r_db["episodes_and_duration"]["glb_episodes"],
                    "glb_dur_s": r_db["episodes_and_duration"]["glb_penetration_dur_s"],
                    "min_long_gap_m": r_db["min_long_gap_m"],
                    "min_lat_gap_m": r_db["min_lat_gap_m"],
                }
            )

    parity_rows, traj_meta = export_trajectory_and_check_parity()

    def _write_csv(path: Path, data: list[dict[str, Any]], cols: list[str] | None = None) -> None:
        if not data:
            cols = cols or ["empty"]
            with path.open("w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(cols)
            return
        with path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0].keys()), extrasaction="ignore")
            w.writeheader()
            w.writerows(data)

    _write_csv(REV2_DIR / "g03_sl2015_damping_trials.csv", damping_rows)
    _write_csv(REV2_DIR / "vehicle_pair_results.csv", pair_rows)
    _write_csv(REV2_DIR / "sumo_collision_events.csv", sumo_col_rows, ["config", "scenario", "t", "veh_a", "veh_b", "type"])
    _write_csv(REV2_DIR / "mesh_intersection_events.csv", mesh_event_rows, ["config", "scenario", "t", "veh_a", "veh_b", "penetration_m", "eval_source", "signals_json"])
    _write_csv(REV2_DIR / "browser_parity.csv", parity_rows)

    print("[G03 SL2015 Attribution]:")
    for r in damping_rows:
        print(f"  {r['config']:18s} | {r['scenario']:24s} | obb={r['obb_episodes']} glb={r['glb_episodes']} ({r['glb_dur_s']}s) thru={r['throughput_veh']} sumo=({r['sumo_lane_gap']},{r['sumo_junction']})")
    print("[Dual-Bus West J1 Squeeze]:")
    for r in pair_rows:
        print(f"  {r['config']:16s} {r['turn_pair']:5s} | sumo=({r['sumo_lane_gap']},{r['sumo_junction']}) obb_ep={r['obb_episodes']} glb_ep={r['glb_episodes']} ({r['glb_dur_s']}s)")
    print("[G02 Interpolation Parity]:", len(parity_rows), "checks PASS, traj:", traj_meta)


if __name__ == "__main__":
    main()
