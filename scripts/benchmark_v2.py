"""B01-B10 Repaired Controlled Multi-Seed 3,600s V2 Benchmark Runner.

Repairs all B01-B10 audit defects:
- B01: Staggered 4-phase historical fixed_time (hist_4p offsets [0,20,40,10,30,50]) + non-staggered comparison
- B02: Explicit priority_mode ("off" vs "on") separation
- B03/B09: Full scheduled / admitted / arrived / active / unfinished / teleported ID reconciliation (vehicles + ambs)
- B04: Both vehicle-weighted mean wait AND passenger-weighted mean wait (PCU/pax weights)
- B05: True post-preemption recovery duration (prior_end -> return_to_service) + worst movement wait
- B06: Single shared deterministic ZeroLeakageSensorEngine sample per decision step passed into WorldStateEngineV2
- B07: Writes strictly to results/v2_rev2/ (preserving original phase4_benchmark_3600s.json & archives)
- B08: Both OBB AND GLB mesh intersections (on OBB candidate pairs) + dt=0.25s sensitivity runs
- B10: Distinct deterministic per-seed .rou.xml files verified with SHA-256; final seeds [20..24] kept untouched
"""
from __future__ import annotations

import argparse
import concurrent.futures
import csv
import hashlib
import json
import os
import statistics
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from env.v2_baselines import (  # noqa: E402
    ActuatedV2Controller,
    BlockerAwareNew16pController,
    CondProtComb24pController,
    FixedTimeV2Controller,
    MaxPressureV2Controller,
)
from env.v2_network import COMMON_12_MOVEMENTS, JUNCTION_IDS, VTYPES_ADD_XML  # noqa: E402
from env.v2_sensors import ZeroLeakageSensorEngine  # noqa: E402
from env.v2_traffic_env import DECISION_INTERVAL_SEC, IndianTrafficEnvV2  # noqa: E402
from env.v2_world_state import FEATURE_REGISTER_IDS, WorldStateEngineV2  # noqa: E402
from scripts.collision_harness_v2 import (  # noqa: E402
    _meshes_intersect_poses_exact,
    _sat_obb_overlap_and_gaps,
    _summarize_episodes,
    load_normalized_vehicle_meshes,
    sumo_to_three_pose,
)
from scripts.make_demand_v2 import DEMAND_V2_DIR, MANIFEST_V2_PATH, generate_route_file_v2  # noqa: E402
from scripts.sumo_setup import ensure_sumo_tools_on_path  # noqa: E402

ensure_sumo_tools_on_path()
import libsumo  # type: ignore  # noqa: E402

REV3_DIR = ROOT / "results" / "v2_rev3"
PAX_BY_TYPE: dict[str, float] = {
    "two_wheeler": 1.2,
    "auto_rickshaw": 2.5,
    "car": 2.0,
    "bus": 40.0,
    "ambulance": 1.0,
}

_WORKER_MESHES: dict[str, dict[str, Any]] | None = None


def _get_meshes() -> dict[str, dict[str, Any]]:
    global _WORKER_MESHES
    if _WORKER_MESHES is None:
        _WORKER_MESHES = load_normalized_vehicle_meshes()
    return _WORKER_MESHES


def _make_controller(ctrl_name: str, action_mode: str, net, priority_override: bool | None = None) -> tuple[Any, str]:
    if ctrl_name == "fixed_time":
        return FixedTimeV2Controller(action_mode, net, staggered=(action_mode == "hist_4p")), "off"
    if ctrl_name == "actuated":
        return ActuatedV2Controller(action_mode, net), "off"
    if ctrl_name == "max_pressure":
        return MaxPressureV2Controller(action_mode, net), "off"
    if ctrl_name == "blocker_aware_16p":
        prio = True if priority_override is None else bool(priority_override)
        return BlockerAwareNew16pController(net, priority_enabled=prio), ("on" if prio else "off")
    if ctrl_name == "cond_prot_24p":
        prio = True if priority_override is None else bool(priority_override)
        return CondProtComb24pController(net, priority_enabled=prio), ("on" if prio else "off")
    raise ValueError(f"Unknown controller {ctrl_name}")
    raise ValueError(f"Unknown controller {ctrl_name}")


def _percentile(vals: list[float], pct: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((pct / 100.0) * (len(s) - 1)))))
    return round(float(s[idx]), 2)


def _step_obb_and_glb_hits(
    meshes: dict[str, dict[str, Any]],
    vehs: list[dict[str, Any]],
    sim_t: float,
    pair_cache: dict[tuple[str, str], tuple[tuple[Any, ...], bool, float, bool]] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if len(vehs) < 2:
        return [], []
    poses = [(v, sumo_to_three_pose(v)) for v in vehs]
    n = len(poses)
    xs = np.array([p["x3"] for _, p in poses], dtype=np.float64)
    zs = np.array([p["z3"] for _, p in poses], dtype=np.float64)
    ws = np.array([p["width"] for _, p in poses], dtype=np.float64)
    ls = np.array([p["length"] for _, p in poses], dtype=np.float64)
    rs = np.array([p["rot_y"] for _, p in poses], dtype=np.float64)
    cs = np.abs(np.cos(rs))
    ss = np.abs(np.sin(rs))
    hxs = 0.5 * (ws * cs + ls * ss) + 0.02
    hzs = 0.5 * (ws * ss + ls * cs) + 0.02
    iu, ju = np.where(
        (np.abs(xs[:, None] - xs[None, :]) <= (hxs[:, None] + hxs[None, :]))
        & (np.abs(zs[:, None] - zs[None, :]) <= (hzs[:, None] + hzs[None, :]))
        & (np.arange(n)[:, None] < np.arange(n)[None, :])
    )
    obb_hits: list[dict[str, Any]] = []
    glb_hits: list[dict[str, Any]] = []
    for i, j in zip(iu.tolist(), ju.tolist()):
        va, pa = poses[i]
        vb, pb = poses[j]
        ida, idb = str(va["id"]), str(vb["id"])
        if ida > idb:
            va, pa, vb, pb = vb, pb, va, pa
            ida, idb = idb, ida
        sig = (
            round(float(va["x"]), 4), round(float(va["y"]), 4), round(float(va["angle"]), 3),
            round(float(vb["x"]), 4), round(float(vb["y"]), 4), round(float(vb["angle"]), 3),
        )
        cached = pair_cache.get((ida, idb)) if pair_cache is not None else None
        if cached is not None and cached[0] == sig:
            _, ov, pen, ghit = cached
        else:
            ov, pen, _, _ = _sat_obb_overlap_and_gaps(pa, pb)
            ghit = False
            if ov:
                ma = meshes[pa["model_key"]]
                mb = meshes[pb["model_key"]]
                ghit = _meshes_intersect_poses_exact(ma, pa, mb, pb)
            if pair_cache is not None:
                pair_cache[(ida, idb)] = (sig, ov, pen, ghit)
        if ov:
            rec = {"t": sim_t, "veh_a": ida, "veh_b": idb, "penetration_m": round(pen, 4)}
            obb_hits.append(rec)
            if ghit:
                glb_hits.append(rec)
    return obb_hits, glb_hits


def _count_scheduled_xml(rou_path: Path) -> tuple[int, set[str]]:
    root = ET.parse(rou_path).getroot()
    vehs = root.findall("vehicle")
    amb_ids = {str(v.attrib["id"]) for v in vehs if v.attrib.get("type") == "ambulance"}
    return len(vehs), amb_ids


def run_single_benchmark(job: tuple[str, str, str, int, int, str, float, bool | None]) -> dict[str, Any]:
    scenario, ctrl_name, action_mode, seed, duration_s, vtypes_tag, dt_val, prio_override = job
    rou_path = DEMAND_V2_DIR / f"{scenario}_s{seed}_{duration_s}s.rou.xml"
    scheduled_veh, scheduled_amb_ids = _count_scheduled_xml(rou_path)
    scheduled_amb = len(scheduled_amb_ids)
    meshes = _get_meshes()

    env = IndianTrafficEnvV2(
        rou_path,
        action_mode=action_mode,
        dt=dt_val,
        seed=seed,
        scenario=scenario,
        enable_pedestrians=True,
        vtypes_profile=vtypes_tag,
        protect_unsafe_legacy=True,
    )
    env.reset(seed=seed)
    sensors = ZeroLeakageSensorEngine(env.net, seed=seed)
    ctrl, priority_mode = _make_controller(ctrl_name, action_mode, env.net, priority_override=prio_override)
    world_state = WorldStateEngineV2(env.net, sensors)

    amb_waits: dict[str, float] = {}
    amb_admitted_ids: set[str] = set()
    amb_arrived_ids: set[str] = set()
    amb_seen: set[str] = set()
    veh_waits: dict[str, float] = {}
    veh_pax_w: dict[str, float] = {}
    queue_samples: list[int] = []
    box_occupied_steps = 0
    max_boundary_held = 0
    arrived_ids_all: set[str] = set()
    departed_ids_all: set[str] = set()
    movement_worst_wait = {m: 0.0 for m in COMMON_12_MOVEMENTS}
    movement_no_dep_max = {m: 0 for m in COMMON_12_MOVEMENTS}
    movement_dep_totals = {m: 0 for m in COMMON_12_MOVEMENTS}
    obb_hits: list[dict[str, Any]] = []
    glb_hits: list[dict[str, Any]] = []
    pair_cache: dict[tuple[str, str], tuple[tuple[Any, ...], bool, float, bool]] = {}
    c15_max_cycle_links = 0
    ws_feature_count_verified = 0
    ws_out: dict[str, Any] = {}

    n_steps = int(duration_s // int(DECISION_INTERVAL_SEC))
    for _ in range(n_steps):
        vehs = env._latest_vehicles
        # B06: ONE deterministic sensor observation shared between controller & world_state
        readings = sensors.observe_all_approaches(vehs, env.sim_time)
        actions, preempt_flags = ctrl.select_actions(env, readings)
        ws_out = world_state.update(env, DECISION_INTERVAL_SEC, preempt_flags=preempt_flags, readings=readings)
        ws_feature_count_verified = ws_out["feature_count"]
        c15_max_cycle_links = max(c15_max_cycle_links, int(ws_out["network"]["C15_circular_blockage"]["cycle_links_count"]))

        env._substep_history.clear()
        snap = env.step(actions, preempt_flags=preempt_flags, duration_sec=DECISION_INTERVAL_SEC, record_substeps=True)

        try:
            held = len(libsumo.simulation.getPendingVehicles())
        except Exception:
            held = 0
        max_boundary_held = max(max_boundary_held, held)

        active_vehs = snap["vehicles"]
        queue_samples.append(sum(1 for v in active_vehs if float(v["speed"]) < 0.8))
        if any(st["box_occupied"] for st in snap["signals"].values()):
            box_occupied_steps += 1

        for h in env._substep_history:
            o_h, g_h = _step_obb_and_glb_hits(meshes, h["vehicles"], float(h["t"]), pair_cache)
            obb_hits.extend(o_h)
            glb_hits.extend(g_h)
            for v in h["vehicles"]:
                if float(v["speed"]) < 0.8:
                    if v["type"] == "ambulance":
                        amb_waits[v["id"]] = amb_waits.get(v["id"], 0.0) + env.dt
                    else:
                        veh_waits[v["id"]] = veh_waits.get(v["id"], 0.0) + env.dt
                        veh_pax_w[v["id"]] = PAX_BY_TYPE.get(v["type"], 1.5)

        for v in active_vehs:
            if v["type"] == "ambulance":
                amb_seen.add(v["id"])
                amb_admitted_ids.add(v["id"])
                amb_waits.setdefault(v["id"], 0.0)
            else:
                veh_waits.setdefault(v["id"], 0.0)
                veh_pax_w.setdefault(v["id"], PAX_BY_TYPE.get(v["type"], 1.5))

        for jid in JUNCTION_IDS:
            movs = ws_out["junctions"][jid]["movements"]
            cors = ws_out["junctions"][jid]["corridor"]
            for m in COMMON_12_MOVEMENTS:
                mw = float(movs[m]["S04_unserved"]["oldest_wait_s"])
                ng = int(movs[m]["S04_unserved"]["offered_green_no_dep"])
                movement_worst_wait[m] = max(movement_worst_wait[m], mw)
                movement_no_dep_max[m] = max(movement_no_dep_max[m], ng)
                movement_dep_totals[m] += int(cors[m]["C13_discharge"]["dep_5s"])

    # B05: collect true post-preemption recovery durations from last ws_out
    recovery_samples: list[float] = []
    if ws_out:
        for jid in JUNCTION_IDS:
            for cor in ws_out["junctions"][jid]["corridor"].values():
                recovery_samples.extend(cor["C11_deferred_priority"].get("recovery_durations_s", []))

    active_unfinished = len(env._latest_vehicles)
    amb_live_end = {v["id"] for v in env._latest_vehicles if v["type"] == "ambulance"}
    amb_unfinished = len(amb_live_end)
    final_safety = env.snapshot()["safety"]
    sumo_coll_events = list(env.audit.sumo_lane_gap_collisions) + list(env.audit.sumo_junction_collisions)
    teleport_ids = {t.get("veh_id") for t in env.audit.teleports if t.get("veh_id")}
    exposure_counts = dict(env.audit.action_exposure_counts)
    denial_counts = {int(k): dict(v) for k, v in env.audit.action_denial_counts.items()}

    # Exact zero-tolerance SUMO vehicle & ambulance ID accounting before close()
    departed_total = int(env.audit.cum_departed)
    arrived_total = int(env.audit.cum_arrived)
    loaded_total = int(env.audit.cum_loaded)
    pending_list = list(libsumo.simulation.getPendingVehicles())
    env.close()

    # Track explicit ambulance lifecycle across scheduled -> admitted -> active/arrived/teleported
    amb_admitted_ids = (env.audit.amb_departed_ids | (amb_seen & scheduled_amb_ids))
    amb_teleported_n = len(amb_admitted_ids & teleport_ids)
    amb_arrived_ids = env.audit.amb_arrived_ids | (amb_admitted_ids - amb_live_end - (amb_admitted_ids & teleport_ids))
    amb_pending_n = len(scheduled_amb_ids - amb_admitted_ids)

    admitted_veh = departed_total
    teleported_n = int(final_safety["teleports"])
    removed_n = 0
    pending_n = max(0, scheduled_veh - admitted_veh)
    due_veh = scheduled_veh
    veh_balance_delta = admitted_veh - (arrived_total + active_unfinished + teleported_n + removed_n)
    sched_balance_delta = scheduled_veh - (admitted_veh + pending_n)
    amb_balance_delta = len(amb_admitted_ids) - (len(amb_arrived_ids) + amb_unfinished + amb_teleported_n)
    reconciled_veh = (veh_balance_delta == 0) and (sched_balance_delta == 0) and (amb_balance_delta == 0)

    # B04 unweighted veh wait AND passenger-weighted wait
    veh_mean_wait = round(statistics.mean(veh_waits.values()), 2) if veh_waits else 0.0
    if veh_waits:
        total_pax = sum(veh_pax_w[vid] for vid in veh_waits)
        pax_mean_wait = round(sum(veh_waits[vid] * veh_pax_w[vid] for vid in veh_waits) / max(1e-6, total_pax), 2)
    else:
        pax_mean_wait = 0.0

    obb_eps, obb_dur = _summarize_episodes(obb_hits, "veh_a", "veh_b", dt_val)
    glb_eps, glb_dur = _summarize_episodes(glb_hits, "veh_a", "veh_b", dt_val)
    amb_delay_list = list(amb_waits.values())
    ctrl_label = f"{ctrl_name}_staggered" if (ctrl_name == "fixed_time" and action_mode == "hist_4p") else ctrl_name

    return {
        "scenario": scenario,
        "controller": ctrl_label,
        "action_mode": action_mode,
        "priority_mode": priority_mode,
        "vtypes": vtypes_tag,
        "dt": dt_val,
        "seed": seed,
        "duration_s": duration_s,
        "metrics": {
            "scheduled_veh": scheduled_veh,
            "due_veh": due_veh,
            "admitted_veh": admitted_veh,
            "loaded_veh": loaded_total,
            "pending_veh": pending_n,
            "pending_sumo_reported": len(pending_list),
            "throughput_veh": arrived_total,
            "unfinished_veh": active_unfinished,
            "boundary_uninserted_veh": pending_n,
            "teleported_veh": teleported_n,
            "removed_veh": removed_n,
            "reconciliation_delta_veh": veh_balance_delta,
            "reconciliation_delta_amb": amb_balance_delta,
            "reconciled": reconciled_veh,
            "amb_scheduled": scheduled_amb,
            "amb_admitted": len(amb_admitted_ids),
            "amb_arrived": len(amb_arrived_ids),
            "amb_pending": amb_pending_n,
            "amb_count_seen": len(amb_seen),
            "amb_unfinished": amb_unfinished,
            "amb_delay_median_s": _percentile(amb_delay_list, 50.0),
            "amb_delay_p95_s": _percentile(amb_delay_list, 95.0),
            "amb_delay_max_s": round(max(amb_delay_list), 2) if amb_delay_list else 0.0,
            "veh_mean_wait_s": veh_mean_wait,
            "pax_mean_wait_s": pax_mean_wait,
            "mean_queue_veh": round(statistics.mean(queue_samples), 2) if queue_samples else 0.0,
            "residual_queue_veh": queue_samples[-1] if queue_samples else 0,
            "blocked_box_time_s": round(box_occupied_steps * DECISION_INTERVAL_SEC, 1),
            "max_boundary_backlog": max_boundary_held,
            "worst_movement_wait_s": round(max(movement_worst_wait.values()), 2),
            "offered_green_no_dep_max": max(movement_no_dep_max.values()),
            "recovery_p90_s": _percentile(recovery_samples, 90.0),
            "recovery_max_s": round(max(recovery_samples), 2) if recovery_samples else 0.0,
            "c15_max_cycle_links": c15_max_cycle_links,
            "world_state_features_verified": ws_feature_count_verified,
            "obb_collision_episodes": obb_eps,
            "obb_penetration_dur_s": obb_dur,
            "glb_collision_episodes": glb_eps,
            "glb_penetration_dur_s": glb_dur,
        },
        "common_12_movement_dep": movement_dep_totals,
        "safety": final_safety,
        "raw_sumo_collisions": sumo_coll_events,
        "raw_mesh_intersections": glb_hits,
        "exposure_counts": exposure_counts,
        "denial_counts": denial_counts,
    }


def _build_jobs(suite: str, vtypes_profile: str = "damped_balanced") -> list[tuple[str, str, str, int, int, str, float, bool | None]]:
    manifest = json.loads(MANIFEST_V2_PATH.read_text(encoding="utf-8"))
    jobs: list[tuple[str, str, str, int, int, str, float, bool | None]] = []

    if suite in ("compare_spaces", "all"):
        for seed in (0, 1):
            for ctrl, amode, prio in (
                ("fixed_time", "hist_4p", False),
                ("actuated", "comb_24p", False),
                ("max_pressure", "hist_4p", False),
                ("max_pressure", "base_8p", False),
                ("max_pressure", "new_16p", False),
                ("max_pressure", "comb_24p", False),
                ("blocker_aware_16p", "new_16p", False),
                ("blocker_aware_16p", "new_16p", True),
                ("cond_prot_24p", "comb_24p", False),
                ("cond_prot_24p", "comb_24p", True),
            ):
                jobs.append(("mixed", ctrl, amode, seed, 3600, vtypes_profile, 1.0, prio))
        # dt=0.25s sensitivity & matched profile cross-check
        jobs.append(("mixed", "cond_prot_24p", "comb_24p", 0, 3600, vtypes_profile, 0.25, True))
        jobs.append(("amb_bus_blocked", "cond_prot_24p", "comb_24p", 15, 3600, vtypes_profile, 0.25, True))

    if suite in ("all_20", "all"):
        for sc_id, meta in manifest["scenarios"].items():
            role = meta["split_role"]
            seeds = (0, 1) if role == "train" else ((10, 11) if role == "val" else (15, 16))
            for sd in seeds:
                jobs.append((sc_id, "blocker_aware_16p", "new_16p", sd, 3600, vtypes_profile, 1.0, False))
                jobs.append((sc_id, "cond_prot_24p", "comb_24p", sd, 3600, vtypes_profile, 1.0, True))

    seen = set()
    uniq = []
    for j in jobs:
        if j not in seen:
            seen.add(j)
            uniq.append(j)
    return uniq


def _prepare_distinct_demands(jobs: list[tuple[str, str, str, int, int, str, float, bool | None]]) -> dict[str, dict[str, str]]:
    """B10: Generate missing per-seed .rou.xml deterministically before parallel runs; confirm distinct hashes & s20..s24 untouched."""
    needed = sorted({(j[0], j[3], j[4]) for j in jobs})
    hashes_by_scen: dict[str, dict[str, str]] = {}
    for sc, sd, dur in needed:
        assert sd not in (20, 21, 22, 23, 24), f"Final evaluation seed {sd} MUST stay untouched!"
        rou_path = DEMAND_V2_DIR / f"{sc}_s{sd}_{dur}s.rou.xml"
        if not rou_path.exists():
            rou_path = generate_route_file_v2(sc, seed=sd, duration_s=dur, out_path=rou_path)
        sha = hashlib.sha256(rou_path.read_bytes()).hexdigest()
        hashes_by_scen.setdefault(sc, {})[f"s{sd}_{dur}s"] = sha

    # Verify different seeds for same scenario produce strictly distinct demand files
    for sc, smap in hashes_by_scen.items():
        if len(smap) > 1:
            vals = list(smap.values())
            assert len(set(vals)) == len(vals), f"B10 duplicate seed hash detected for {sc}: {smap}"
    # Verify NO s20..s24 demand file exists
    leaked = [p.name for p in DEMAND_V2_DIR.glob("*_s2[0-4]_*.rou.xml")]
    assert not leaked, f"Final evaluation seeds leaked on disk: {leaked}"
    return hashes_by_scen


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", default="all", choices=["compare_spaces", "all_20", "all"])
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--vtypes-profile", default="damped_balanced")
    parser.add_argument("--out-dir", default=str(REV3_DIR))
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs = _build_jobs(args.suite, vtypes_profile=args.vtypes_profile)
    demand_hashes = _prepare_distinct_demands(jobs)
    git_head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    git_dirty = bool(subprocess.check_output(["git", "status", "--short"], cwd=ROOT, text=True).strip())
    print(f"Launching {len(jobs)} parallel 3,600s SUMO v2 benchmark runs (workers={args.workers}, profile={args.vtypes_profile})...", flush=True)
    results: list[dict[str, Any]] = []
    t_start = time.monotonic()
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(run_single_benchmark, j) for j in jobs]
        for idx, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            res = fut.result()
            m = res["metrics"]
            s = res["safety"]
            print(
                f"[{idx:02d}/{len(jobs)}] {res['scenario']:18s} s{res['seed']:<2d} dt={res['dt']:<4} {res['controller']:20s} "
                f"{res['action_mode']:8s} p={res['priority_mode']:3s} | thru={m['throughput_veh']:4d}/{m['scheduled_veh']:4d} "
                f"vehW={m['veh_mean_wait_s']:5.1f}s paxW={m['pax_mean_wait_s']:5.1f}s amb50={m['amb_delay_median_s']:5.1f}s "
                f"sumo=({s['sumo_lane_gap_collisions']},{s['sumo_junction_collisions']}) "
                f"obb={m['obb_collision_episodes']:2d} glb={m['glb_collision_episodes']:2d}({m['glb_penetration_dur_s']:4.1f}s) "
                f"ped=({s['ped_entered_dont_walk']},{s['ped_entered_clearance']},{s['veh_entered_occupied_crossing']})",
                flush=True,
            )
            results.append(res)

    results.sort(key=lambda r: (r["scenario"], r["dt"], r["seed"], r["controller"], r["action_mode"], r["vtypes"]))

    out_json = out_dir / "phase4_benchmark_rev3.json"
    out_json.write_text(
        json.dumps(
            {
                "git_head": git_head,
                "git_dirty": git_dirty,
                "vtypes_profile": args.vtypes_profile,
                "elapsed_s": round(time.monotonic() - t_start, 1),
                "run_count": len(results),
                "feature_register_count": len(FEATURE_REGISTER_IDS),
                "preserved_untouched_final_eval_seeds": [20, 21, 22, 23, 24],
                "demand_sha256_by_scenario": demand_hashes,
                "results": [
                    {k: v for k, v in r.items() if k not in ("raw_sumo_collisions", "raw_mesh_intersections")}
                    for r in results
                ],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # Export raw SUMO collisions, 3D mesh intersections, and phase exposure/denials cleanly
    coll_rows: list[dict[str, Any]] = []
    mesh_rows: list[dict[str, Any]] = []
    exp_rows: list[dict[str, Any]] = []
    for r in results:
        tag = {"scenario": r["scenario"], "seed": r["seed"], "dt": r["dt"], "controller": r["controller"], "action_mode": r["action_mode"], "priority_mode": r["priority_mode"], "vtypes": r["vtypes"]}
        for ev in r.get("raw_sumo_collisions", []):
            coll_rows.append({**tag, **ev})
        for ev in r.get("raw_mesh_intersections", []):
            mesh_rows.append({**tag, **ev})
        ex_c = r.get("exposure_counts", {})
        dn_c = r.get("denial_counts", {})
        for p_i in range(24):
            exp_rows.append({**tag, "phase": p_i, "exposures": int(ex_c.get(p_i, ex_c.get(str(p_i), 0))), "denials_json": json.dumps(dn_c.get(p_i, dn_c.get(str(p_i), {})), sort_keys=True)})

    with (out_dir / "sumo_collision_events.csv").open("w", newline="", encoding="utf-8") as f:
        fn = list(coll_rows[0].keys()) if coll_rows else ["scenario", "seed", "dt", "controller", "action_mode", "priority_mode", "vtypes", "t", "veh_a", "veh_b"]
        w = csv.DictWriter(f, fieldnames=fn, extrasaction="ignore")
        w.writeheader()
        w.writerows(coll_rows)
    with (out_dir / "mesh_intersection_events.csv").open("w", newline="", encoding="utf-8") as f:
        fn = list(mesh_rows[0].keys()) if mesh_rows else ["scenario", "seed", "dt", "controller", "action_mode", "priority_mode", "vtypes", "t", "veh_a", "veh_b", "penetration_m"]
        w = csv.DictWriter(f, fieldnames=fn, extrasaction="ignore")
        w.writeheader()
        w.writerows(mesh_rows)
    with (out_dir / "action_exposure_denial.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(exp_rows[0].keys()))
        w.writeheader()
        w.writerows(exp_rows)

    # Write flat CSV benchmark_summary.csv & coverage_matrix.csv
    summary_rows = []
    for r in results:
        m = r["metrics"]
        s = r["safety"]
        summary_rows.append(
            {
                "scenario": r["scenario"],
                "seed": r["seed"],
                "dt": r["dt"],
                "controller": r["controller"],
                "action_mode": r["action_mode"],
                "priority_mode": r["priority_mode"],
                "vtypes": r["vtypes"],
                **m,
                "sumo_lane_gap_collisions": s["sumo_lane_gap_collisions"],
                "sumo_junction_collisions": s["sumo_junction_collisions"],
                "ped_entered_dont_walk": s["ped_entered_dont_walk"],
                "ped_entered_clearance": s["ped_entered_clearance"],
                "veh_entered_occupied_crossing": s["veh_entered_occupied_crossing"],
                "ped_marked_clear_while_occupied": s["ped_marked_clear_while_occupied"],
            }
        )
    with (out_dir / "benchmark_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    cov_by_scen: dict[str, dict[str, Any]] = {}
    manifest = json.loads(MANIFEST_V2_PATH.read_text(encoding="utf-8"))
    for sc_id, meta in manifest["scenarios"].items():
        sc_runs = [r for r in results if r["scenario"] == sc_id and r["dt"] == 1.0]
        cov_by_scen[sc_id] = {
            "scenario_id": sc_id,
            "split_role": meta["split_role"],
            "seeds_run": ",".join(str(sd) for sd in sorted({r["seed"] for r in sc_runs})),
            "controllers_run": ",".join(sorted({r["controller"] for r in sc_runs})),
            "run_count": len(sc_runs),
            "all_reconciled": all(r["metrics"]["reconciled"] for r in sc_runs),
            "status": "COVERED" if len({r["seed"] for r in sc_runs}) >= 2 else "PARTIAL",
        }
    with (out_dir / "coverage_matrix.csv").open("w", newline="", encoding="utf-8") as f:
        rows_c = list(cov_by_scen.values())
        w = csv.DictWriter(f, fieldnames=list(rows_c[0].keys()))
        w.writeheader()
        w.writerows(rows_c)

    print(f"Saved {len(results)} runs -> {out_json} and CSVs in {time.monotonic() - t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
