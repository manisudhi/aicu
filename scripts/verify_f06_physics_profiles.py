"""F06 Controlled Physics Profile Comparison (`orig`, `bus_only`, `damped_balanced`).

Evaluates all 3 SL2015 vtypes profiles under identical non-learning controllers
across 300s & 3,600s fixtures:
  - Lateral filtering realism (mean 2W/auto lateral variance & speed during queues)
  - Throughput, admissions, boundary held / gridlock
  - Ambulance completion & median/p95 wait
  - All 5 collision channels (SUMO lane-gap, SUMO junction, 3D OBB, 3D GLB mesh, ped-veh)
  - Explicit SHA-256 + parsed XML runtime vType parameters

Outputs:
  results/v2_rev3/f06_physics_profile_comparison.csv
  results/v2_rev3/f06_physics_profile_audit.json
"""
from __future__ import annotations

import concurrent.futures
import csv
import json
import os
import statistics
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from env.v2_baselines import BlockerAwareNew16pController, CondProtComb24pController  # noqa: E402
from env.v2_network import V2NetworkRegistry  # noqa: E402
from env.v2_sensors import ZeroLeakageSensorEngine  # noqa: E402
from env.v2_traffic_env import DECISION_INTERVAL_SEC, IndianTrafficEnvV2, V2_VTYPES_PROFILES  # noqa: E402
from scripts.collision_harness_v2 import (  # noqa: E402
    _meshes_intersect_poses_exact,
    _sat_obb_overlap_and_gaps,
    _summarize_episodes,
    load_normalized_vehicle_meshes,
    sumo_to_three_pose,
)
from scripts.sumo_setup import ensure_sumo_tools_on_path  # noqa: E402

ensure_sumo_tools_on_path()
import libsumo  # type: ignore  # noqa: E402

REV3_DIR = ROOT / "results" / "v2_rev3"
_MESHES: dict[str, dict[str, Any]] | None = None


def _meshes() -> dict[str, dict[str, Any]]:
    global _MESHES
    if _MESHES is None:
        _MESHES = load_normalized_vehicle_meshes()
    return _MESHES


def _parse_vtype_params(xml_path: Path) -> dict[str, dict[str, str]]:
    root = ET.parse(xml_path).getroot()
    return {el.attrib["id"]: dict(el.attrib) for el in root.findall("vType")}


def _run_profile_job(job: tuple[str, int, str, str, float]) -> dict[str, Any]:
    scenario, seed, ctrl_name, profile, dur_s = job
    rou_path = ROOT / "sumo_net" / "v2" / "demand_v2" / f"{scenario}_s{seed}_3600s.rou.xml"
    net = V2NetworkRegistry()
    mode = "new_16p" if ctrl_name == "blocker_aware_16p" else "comb_24p"
    env = IndianTrafficEnvV2(
        rou_path,
        action_mode=mode,
        dt=1.0,
        seed=seed,
        scenario=scenario,
        enable_pedestrians=True,
        vtypes_profile=profile,
        protect_unsafe_legacy=True,
    )
    env.reset(seed=seed)
    sensors = ZeroLeakageSensorEngine(net, seed=seed)
    ctrl = (
        BlockerAwareNew16pController(net, priority_enabled=False)
        if ctrl_name == "blocker_aware_16p"
        else CondProtComb24pController(net, priority_enabled=True)
    )
    meshes = _meshes()
    obb_hits: list[dict[str, Any]] = []
    glb_hits: list[dict[str, Any]] = []
    pv_hits: list[dict[str, Any]] = []
    pair_cache: dict[tuple[str, str], tuple[tuple[Any, ...], bool, float, bool]] = {}
    amb_waits: dict[str, float] = {}
    amb_seen: set[str] = set()
    tw_lat_samples: list[float] = []
    tw_speed_samples: list[float] = []
    n_steps = int(dur_s // DECISION_INTERVAL_SEC)

    try:
        for _ in range(n_steps):
            rd = sensors.observe_all_approaches(env._latest_vehicles, env.sim_time)
            acts, pflags = ctrl.select_actions(env, rd)
            env._substep_history.clear()
            snap = env.step(acts, preempt_flags=pflags, duration_sec=DECISION_INTERVAL_SEC, record_substeps=True)
            for h in env._substep_history:
                vehs = h["vehicles"]
                # Track lateral filtering & speed of two-wheelers + ambulances
                for v in vehs:
                    if v["type"] == "two_wheeler":
                        tw_speed_samples.append(float(v["speed"]))
                        if v.get("lat_center_m") is not None:
                            tw_lat_samples.append(float(v["lat_center_m"]))
                    elif v["type"] == "ambulance":
                        amb_seen.add(v["id"])
                        if float(v["speed"]) < 0.8:
                            amb_waits[v["id"]] = amb_waits.get(v["id"], 0.0) + env.dt
                        else:
                            amb_waits.setdefault(v["id"], 0.0)
                if len(vehs) >= 2:
                    poses = [(v, sumo_to_three_pose(v)) for v in vehs]
                    import numpy as np
                    xs = np.array([p["x3"] for _, p in poses])
                    zs = np.array([p["z3"] for _, p in poses])
                    ws = np.array([p["width"] for _, p in poses])
                    ls = np.array([p["length"] for _, p in poses])
                    rs = np.array([p["rot_y"] for _, p in poses])
                    hxs = 0.5 * (ws * np.abs(np.cos(rs)) + ls * np.abs(np.sin(rs))) + 0.05
                    hzs = 0.5 * (ws * np.abs(np.sin(rs)) + ls * np.abs(np.cos(rs))) + 0.05
                    iu, ju = np.where(
                        (np.abs(xs[:, None] - xs[None, :]) <= (hxs[:, None] + hxs[None, :]))
                        & (np.abs(zs[:, None] - zs[None, :]) <= (hzs[:, None] + hzs[None, :]))
                        & (np.arange(len(poses))[:, None] < np.arange(len(poses))[None, :])
                    )
                    for i, j in zip(iu.tolist(), ju.tolist()):
                        va, pa = poses[i]
                        vb, pb = poses[j]
                        ida, idb = sorted((str(va["id"]), str(vb["id"])))
                        if str(va["id"]) != ida:
                            va, pa, vb, pb = vb, pb, va, pa
                        sig = (round(va["x"], 4), round(va["y"], 4), round(va["angle"], 3), round(vb["x"], 4), round(vb["y"], 4), round(vb["angle"], 3))
                        c_hit = pair_cache.get((ida, idb))
                        if c_hit and c_hit[0] == sig:
                            _, ov, pen, gh = c_hit
                        else:
                            ov, pen, _, _ = _sat_obb_overlap_and_gaps(pa, pb)
                            gh = _meshes_intersect_poses_exact(meshes[pa["model_key"]], pa, meshes[pb["model_key"]], pb) if ov else False
                            pair_cache[(ida, idb)] = (sig, ov, pen, gh)
                        if ov:
                            rec = {"t": h["t"], "veh_a": ida, "veh_b": idb, "penetration_m": round(pen, 4)}
                            obb_hits.append(rec)
                            if gh:
                                glb_hits.append(rec)

        dep = int(env.audit.cum_departed)
        arr = int(env.audit.cum_arrived)
        pending = len(libsumo.simulation.getPendingVehicles())
        amb_live_end = {v["id"] for v in env._latest_vehicles if v["type"] == "ambulance"}
        amb_done = len(env.audit.amb_arrived_ids)
        s = env.snapshot()["safety"]
        vsha = env.vtypes_sha256
    finally:
        env.close()

    obb_eps, obb_dur = _summarize_episodes(obb_hits, "veh_a", "veh_b", 1.0)
    glb_eps, glb_dur = _summarize_episodes(glb_hits, "veh_a", "veh_b", 1.0)
    return {
        "scenario": scenario,
        "seed": seed,
        "controller": ctrl_name,
        "profile": profile,
        "vtypes_sha256": vsha,
        "duration_s": dur_s,
        "admitted": dep,
        "throughput": arr,
        "pending_end": pending,
        "amb_seen": len(amb_seen),
        "amb_completed": amb_done,
        "amb_unfinished": len(amb_live_end),
        "amb_mean_wait_s": round(statistics.mean(amb_waits.values()), 2) if amb_waits else 0.0,
        "tw_mean_speed_mps": round(statistics.mean(tw_speed_samples), 3) if tw_speed_samples else 0.0,
        "tw_lat_spread_std_m": round(statistics.pstdev(tw_lat_samples), 3) if tw_lat_samples else 0.0,
        "sumo_lane_coll": int(s["sumo_lane_gap_collisions"]),
        "sumo_junc_coll": int(s["sumo_junction_collisions"]),
        "obb_eps": obb_eps,
        "obb_dur_s": obb_dur,
        "glb_eps": glb_eps,
        "glb_dur_s": glb_dur,
        "ped_veh_occ": int(s["veh_entered_occupied_crossing"]),
        "ped_dw_clr": int(s["ped_entered_dont_walk"]) + int(s["ped_entered_clearance"]),
        "teleports": int(s["teleports"]),
    }


def main() -> None:
    REV3_DIR.mkdir(parents=True, exist_ok=True)
    profiles = ("orig", "bus_only", "damped_balanced")
    xml_meta = {
        p: {"path": str(V2_VTYPES_PROFILES[p]), "vtypes": _parse_vtype_params(V2_VTYPES_PROFILES[p])}
        for p in profiles
    }

    jobs: list[tuple[str, int, str, str, float]] = []
    # 300s fast probes on dense congestion + 3,600s full horizon on key stressed scenarios
    for p in profiles:
        jobs.append(("mixed", 0, "cond_prot_24p", p, 300.0))
        jobs.append(("bus_stop", 0, "cond_prot_24p", p, 300.0))
        jobs.append(("amb_bus_blocked", 15, "cond_prot_24p", p, 3600.0))
        jobs.append(("mixed", 0, "cond_prot_24p", p, 3600.0))
        jobs.append(("spillback_stress", 0, "blocker_aware_16p", p, 3600.0))

    rows: list[dict[str, Any]] = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(_run_profile_job, j) for j in jobs]
        for fut in concurrent.futures.as_completed(futs):
            r = fut.result()
            rows.append(r)
            print(
                f"[F06] {r['scenario']:16s} {int(r['duration_s']):4d}s {r['profile']:15s} | "
                f"thru={r['throughput']:4d}/{r['admitted']:4d} amb={r['amb_completed']}/{r['amb_seen']} "
                f"2w_spd={r['tw_mean_speed_mps']:.2f} lat_std={r['tw_lat_spread_std_m']:.2f} "
                f"sumo=({r['sumo_lane_coll']},{r['sumo_junc_coll']}) obb={r['obb_eps']} glb={r['glb_eps']}({r['glb_dur_s']}s)",
                flush=True,
            )

    rows.sort(key=lambda r: (r["duration_s"], r["scenario"], r["profile"]))
    with (REV3_DIR / "f06_physics_profile_comparison.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    (REV3_DIR / "f06_physics_profile_audit.json").write_text(
        json.dumps({"xml_profiles": xml_meta, "runs": rows}, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
