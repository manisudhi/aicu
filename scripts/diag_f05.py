"""Reproduce & Verify F05 Pedestrian Incidents Under Priority Off/On & Heavy Crowds."""
from __future__ import annotations

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from env.v2_baselines import BlockerAwareNew16pController, CondProtComb24pController
from env.v2_network import V2NetworkRegistry
from env.v2_sensors import ZeroLeakageSensorEngine
from env.v2_traffic_env import DECISION_INTERVAL_SEC, IndianTrafficEnvV2

REV3_DIR = ROOT / "results" / "v2_rev3"


def _run_one(task: tuple[str, int, str, bool, float]) -> dict[str, Any]:
    scenario, seed, ctrl_name, priority_on, dur_s = task
    rfile = ROOT / "sumo_net" / "v2" / "demand_v2" / f"{scenario}_s{seed}_3600s.rou.xml"
    net = V2NetworkRegistry()
    mode = "new_16p" if ctrl_name == "blocker_16p" else "comb_24p"
    env = IndianTrafficEnvV2(
        rfile,
        action_mode=mode,
        dt=1.0,
        seed=seed,
        scenario=scenario,
        enable_pedestrians=True,
        vtypes_profile="damped_balanced",
        protect_unsafe_legacy=True,
    )
    sensors = ZeroLeakageSensorEngine(net, seed=seed)
    if ctrl_name == "blocker_16p":
        ctrl = BlockerAwareNew16pController(net, priority_enabled=priority_on)
    else:
        ctrl = CondProtComb24pController(net, priority_enabled=priority_on)
    env.reset(seed=seed)
    steps = int(dur_s // DECISION_INTERVAL_SEC)
    try:
        for _ in range(steps):
            rd = sensors.observe_all_approaches(env._latest_vehicles, env.sim_time)
            acts, pflags = ctrl.select_actions(env, rd)
            env.step(acts, preempt_flags=pflags, duration_sec=DECISION_INTERVAL_SEC)
        rep = env.pedestrians.safety
        return {
            "scenario": scenario,
            "seed": seed,
            "controller": ctrl_name,
            "priority": priority_on,
            "duration_s": dur_s,
            "spawned": rep.total_spawned,
            "completed": rep.total_crossings_completed,
            "dont_walk": len(rep.entered_during_dont_walk),
            "clearance": len(rep.entered_during_clearance),
            "veh_occ": len(rep.vehicle_entered_occupied_crossing),
            "clear_while_occ": len(rep.marked_clear_while_occupied),
            "pose_jumps": len(rep.ped_pose_jumps),
            "sumo_lane": len(env.audit.sumo_lane_gap_collisions),
            "sumo_junc": len(env.audit.sumo_junction_collisions),
            "sample_traces": rep.incident_traces[:12],
            "episodes": rep.incident_episodes,
        }
    finally:
        env.close()


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--dur", type=float, default=3600.0)
    ap.add_argument("--out", type=str, default="f05_repro_traces.json")
    args = ap.parse_args()

    REV3_DIR.mkdir(parents=True, exist_ok=True)
    tasks = [
        ("ped_school", 1, "blocker_16p", False, args.dur),
        ("ped_station", 10, "blocker_16p", False, args.dur),
        ("ped_station", 11, "blocker_16p", False, args.dur),
        ("ped_market", 15, "blocker_16p", False, args.dur),
        ("ped_market", 16, "blocker_16p", False, args.dur),
        ("ped_school", 1, "cond_24p", True, args.dur),
        ("ped_station", 10, "cond_24p", True, args.dur),
        ("ped_station", 11, "cond_24p", True, args.dur),
        ("ped_market", 15, "cond_24p", True, args.dur),
        ("ped_market", 16, "cond_24p", True, args.dur),
    ]
    results: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(_run_one, t) for t in tasks]
        for fut in as_completed(futs):
            res = fut.result()
            results.append(res)
            print(
                f"[F05] {res['scenario']} s{res['seed']} {res['controller']} prio={res['priority']} -> "
                f"dw={res['dont_walk']} clr={res['clearance']} veh_occ={res['veh_occ']} "
                f"clear_occ={res['clear_while_occ']} jump={res['pose_jumps']} sumo=({res['sumo_lane']},{res['sumo_junc']})"
            )
    results.sort(key=lambda r: (r["scenario"], r["controller"]))
    (REV3_DIR / args.out).write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
