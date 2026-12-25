from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import statistics
import sys
import time
from pathlib import Path
from typing import Any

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
from scripts.collision_harness_v2 import _sat_obb_overlap_and_gaps, _summarize_episodes, sumo_to_three_pose  # noqa: E402
from scripts.make_demand_v2 import MANIFEST_V2_PATH, generate_route_file_v2  # noqa: E402
from scripts.sumo_setup import ensure_sumo_tools_on_path  # noqa: E402

ensure_sumo_tools_on_path()
import libsumo  # type: ignore  # noqa: E402

DAMPED_BALANCED_XML = ROOT / "sumo_net" / "v2" / "vtypes_v2_damped.add.xml"


def _make_controller(ctrl_name: str, action_mode: str, net) -> Any:
    if ctrl_name == "fixed_time":
        return FixedTimeV2Controller(action_mode, net)
    if ctrl_name == "actuated":
        return ActuatedV2Controller(action_mode, net)
    if ctrl_name == "max_pressure":
        return MaxPressureV2Controller(action_mode, net)
    if ctrl_name == "blocker_aware_16p":
        return BlockerAwareNew16pController(net)
    if ctrl_name == "cond_prot_24p":
        return CondProtComb24pController(net)
    raise ValueError(f"Unknown controller {ctrl_name}")


def _percentile(vals: list[float], pct: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((pct / 100.0) * (len(s) - 1)))))
    return round(float(s[idx]), 2)


def _fast_obb_overlaps_for_step(vehs: list[dict[str, Any]], sim_t: float) -> list[dict[str, Any]]:
    if len(vehs) < 2:
        return []
    poses = [(v, sumo_to_three_pose(v)) for v in vehs]
    xs = np.array([p["x3"] for _, p in poses], dtype=np.float64)
    zs = np.array([p["z3"] for _, p in poses], dtype=np.float64)
    ls = np.array([p["length"] for _, p in poses], dtype=np.float64)
    dx = xs[:, None] - xs[None, :]
    dz = zs[:, None] - zs[None, :]
    r_mat = 0.5 * (ls[:, None] + ls[None, :]) + 1.2
    iu, ju = np.where((dx * dx + dz * dz <= r_mat * r_mat) & (np.arange(len(poses))[:, None] < np.arange(len(poses))[None, :]))
    hits = []
    for i, j in zip(iu.tolist(), ju.tolist()):
        va, pa = poses[i]
        vb, pb = poses[j]
        ov, pen, _, _ = _sat_obb_overlap_and_gaps(pa, pb)
        if ov:
            hits.append({"t": sim_t, "veh_a": va["id"], "veh_b": vb["id"], "penetration_m": round(pen, 4)})
    return hits


def run_single_benchmark(job: tuple[str, str, str, int, int, str]) -> dict[str, Any]:
    scenario, ctrl_name, action_mode, seed, duration_s, vtypes_tag = job
    rou_path = ROOT / "sumo_net" / "v2" / "demand_v2" / f"{scenario}_s{seed}_{duration_s}s.rou.xml"
    if not rou_path.exists():
        rou_path = generate_route_file_v2(scenario, seed=seed, duration_s=duration_s, out_path=rou_path)

    vtypes_path = DAMPED_BALANCED_XML if vtypes_tag == "damped_balanced" else VTYPES_ADD_XML
    env = IndianTrafficEnvV2(
        rou_path,
        action_mode=action_mode,
        dt=1.0,
        seed=seed,
        scenario=scenario,
        enable_pedestrians=True,
        vtypes_file=vtypes_path,
    )
    env.reset()
    sensors = ZeroLeakageSensorEngine(env.net, seed=seed)
    ctrl = _make_controller(ctrl_name, action_mode, env.net)
    world_state = WorldStateEngineV2(env.net, sensors)

    amb_waits: dict[str, float] = {}
    amb_finished: set[str] = set()
    amb_seen: set[str] = set()
    pax_waits: dict[str, float] = {}
    queue_samples: list[int] = []
    box_occupied_steps = 0
    max_boundary_held = 0
    arrived_total = 0
    movement_worst_wait = {m: 0.0 for m in COMMON_12_MOVEMENTS}
    movement_no_dep_max = {m: 0 for m in COMMON_12_MOVEMENTS}
    movement_dep_totals = {m: 0 for m in COMMON_12_MOVEMENTS}
    recovery_samples: list[float] = []
    prev_recovery_wait: dict[tuple[str, str], float] = {}
    obb_hits: list[dict[str, Any]] = []
    c15_max_cycle_links = 0
    ws_feature_count_verified = 0

    n_steps = int(duration_s // int(DECISION_INTERVAL_SEC))
    for _ in range(n_steps):
        vehs = env._latest_vehicles
        readings = sensors.observe_all_approaches(vehs, env.sim_time)
        ws_out = world_state.update(env, DECISION_INTERVAL_SEC)
        ws_feature_count_verified = ws_out["feature_count"]
        c15_max_cycle_links = max(c15_max_cycle_links, int(ws_out["network"]["C15_circular_blockage"]["cycle_links_count"]))

        actions, preempt_flags = ctrl.select_actions(env, readings)
        env._substep_history.clear()
        snap = env.step(actions, preempt_flags=preempt_flags, duration_sec=DECISION_INTERVAL_SEC, record_substeps=True)

        arrived_total += sum(int(h.get("arrived", 0)) for h in env._substep_history)
        try:
            held = max(0, int(libsumo.simulation.getLoadedNumber()) - int(libsumo.simulation.getDepartedNumber()))
        except Exception:
            held = 0
        max_boundary_held = max(max_boundary_held, held)

        active_vehs = snap["vehicles"]
        queue_samples.append(sum(1 for v in active_vehs if float(v["speed"]) < 0.8))
        if any(st["box_occupied"] for st in snap["signals"].values()):
            box_occupied_steps += 1

        # Sample OBB at 1.0s substeps and track exact uncapped waiting times
        for h in env._substep_history:
            obb_hits.extend(_fast_obb_overlaps_for_step(h["vehicles"], float(h["t"])))
            for v in h["vehicles"]:
                if float(v["speed"]) < 0.8:
                    if v["type"] == "ambulance":
                        amb_waits[v["id"]] = amb_waits.get(v["id"], 0.0) + env.dt
                    else:
                        pax_waits[v["id"]] = pax_waits.get(v["id"], 0.0) + env.dt

        live_ambs = set()
        for v in active_vehs:
            if v["type"] == "ambulance":
                live_ambs.add(v["id"])
                amb_seen.add(v["id"])
                amb_waits.setdefault(v["id"], 0.0)
            else:
                pax_waits.setdefault(v["id"], 0.0)
        for aid in list(amb_seen - live_ambs):
            amb_finished.add(aid)

        for jid in JUNCTION_IDS:
            movs = ws_out["junctions"][jid]["movements"]
            cors = ws_out["junctions"][jid]["corridor"]
            for m in COMMON_12_MOVEMENTS:
                mw = float(movs[m]["S04_unserved"]["oldest_wait_s"])
                ng = int(movs[m]["S04_unserved"]["offered_green_no_dep"])
                movement_worst_wait[m] = max(movement_worst_wait[m], mw)
                movement_no_dep_max[m] = max(movement_no_dep_max[m], ng)
                movement_dep_totals[m] += int(cors[m]["C13_discharge"]["dep_5s"])
                pw = prev_recovery_wait.get((jid, m), 0.0)
                if pw > 15.0 and mw < 1.0:
                    recovery_samples.append(pw)
                prev_recovery_wait[(jid, m)] = mw

    active_unfinished = len(env._latest_vehicles)
    amb_unfinished = len([a for a in amb_seen if a not in amb_finished and a in {v["id"] for v in env._latest_vehicles}])
    final_safety = env.snapshot()["safety"]
    env.close()

    obb_eps, obb_dur = _summarize_episodes(obb_hits, "veh_a", "veh_b", 1.0)
    amb_delay_list = list(amb_waits.values())
    pax_wait_samples = list(pax_waits.values())
    return {
        "scenario": scenario,
        "controller": ctrl_name,
        "action_mode": action_mode,
        "vtypes": vtypes_tag,
        "seed": seed,
        "duration_s": duration_s,
        "metrics": {
            "amb_count_seen": len(amb_seen),
            "amb_unfinished": amb_unfinished,
            "amb_delay_median_s": _percentile(amb_delay_list, 50.0),
            "amb_delay_p95_s": _percentile(amb_delay_list, 95.0),
            "amb_delay_max_s": round(max(amb_delay_list), 2) if amb_delay_list else 0.0,
            "pax_mean_wait_s": round(statistics.mean(pax_wait_samples), 2) if pax_wait_samples else 0.0,
            "mean_queue_veh": round(statistics.mean(queue_samples), 2) if queue_samples else 0.0,
            "residual_queue_veh": queue_samples[-1] if queue_samples else 0,
            "blocked_box_time_s": round(box_occupied_steps * DECISION_INTERVAL_SEC, 1),
            "max_boundary_backlog": max_boundary_held,
            "throughput_veh": arrived_total,
            "unfinished_veh": active_unfinished,
            "worst_movement_wait_s": round(max(movement_worst_wait.values()), 2),
            "offered_green_no_dep_max": max(movement_no_dep_max.values()),
            "recovery_p90_s": _percentile(recovery_samples, 90.0),
            "c15_max_cycle_links": c15_max_cycle_links,
            "world_state_features_verified": ws_feature_count_verified,
            "obb_collision_episodes": obb_eps,
            "obb_penetration_dur_s": obb_dur,
        },
        "common_12_movement_dep": movement_dep_totals,
        "safety": final_safety,
    }


def _build_jobs(suite: str) -> list[tuple[str, str, str, int, int, str]]:
    manifest = json.loads(MANIFEST_V2_PATH.read_text(encoding="utf-8"))
    jobs: list[tuple[str, str, str, int, int, str]] = []
    if suite in ("compare_spaces", "all"):
        # Multi-seed comparison of all action spaces & damping variants on mixed + core stress/emergency scenarios (3,600s)
        for seed in (0, 1):
            for ctrl, amode in (
                ("fixed_time", "hist_4p"),
                ("max_pressure", "hist_4p"),
                ("max_pressure", "base_8p"),
                ("max_pressure", "new_16p"),
                ("blocker_aware_16p", "new_16p"),
                ("cond_prot_24p", "comb_24p"),
            ):
                jobs.append(("mixed", ctrl, amode, seed, 3600, "damped_balanced"))
        # Direct orig vs damped_balanced SL2015 check on mixed & bus_stop
        jobs.append(("mixed", "cond_prot_24p", "comb_24p", 0, 3600, "orig"))
        jobs.append(("bus_stop", "cond_prot_24p", "comb_24p", 0, 3600, "orig"))
    if suite in ("all_20", "all"):
        # Multi-seed controlled sweep across ALL 20 scenarios (preserving seeds 20..24 untouched as final held-out seeds!)
        for sc_id, meta in manifest["scenarios"].items():
            role = meta["split_role"]
            seeds = (0, 1) if role == "train" else ((10, 11) if role == "val" else (15, 16))
            for sd in seeds:
                jobs.append((sc_id, "blocker_aware_16p", "new_16p", sd, 3600, "damped_balanced"))
                jobs.append((sc_id, "cond_prot_24p", "comb_24p", sd, 3600, "damped_balanced"))
    # Deduplicate cleanly preserving order
    seen = set()
    uniq = []
    for j in jobs:
        if j not in seen:
            seen.add(j)
            uniq.append(j)
    return uniq


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", default="all", choices=["compare_spaces", "all_20", "all"])
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    jobs = _build_jobs(args.suite)
    print(f"Launching {len(jobs)} parallel 3,600s SUMO v2 benchmark runs (workers={args.workers})...", flush=True)
    results: list[dict[str, Any]] = []
    t_start = time.monotonic()
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(run_single_benchmark, j) for j in jobs]
        for idx, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            res = fut.result()
            m = res["metrics"]
            s = res["safety"]
            print(
                f"[{idx:02d}/{len(jobs)}] {res['scenario']:18s} s{res['seed']:<2d} {res['controller']:17s} "
                f"{res['action_mode']:8s} {res['vtypes']:6s} | thru={m['throughput_veh']:4d} pax={m['pax_mean_wait_s']:6.1f}s "
                f"amb50={m['amb_delay_median_s']:5.1f}s unfinA={m['amb_unfinished']:2d} | sumoC=({s['sumo_lane_gap_collisions']},{s['sumo_junction_collisions']}) "
                f"obb={m['obb_collision_episodes']:3d}({m['obb_penetration_dur_s']:5.1f}s) ped=({s['ped_entered_dont_walk']},{s['ped_entered_clearance']},{s['veh_entered_occupied_crossing']}) "
                f"worstM={m['worst_movement_wait_s']:5.0f}s",
                flush=True,
            )
            results.append(res)

    out_path = ROOT / "sumo_net" / "v2" / "phase4_benchmark_20scenarios_3600s.json"
    out_path.write_text(
        json.dumps(
            {
                "elapsed_s": round(time.monotonic() - t_start, 1),
                "run_count": len(results),
                "feature_register_count": len(FEATURE_REGISTER_IDS),
                "preserved_untouched_final_eval_seeds": [20, 21, 22, 23, 24],
                "results": results,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved {len(results)} results to {out_path} in {time.monotonic() - t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
