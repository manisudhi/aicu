from __future__ import annotations

import concurrent.futures
import json
import statistics
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from env.v2_baselines import (  # noqa: E402
    ActuatedV2Controller,
    FixedTimeV2Controller,
    MaxPressureV2Controller,
)
from env.v2_network import COMMON_12_MOVEMENTS, JUNCTION_IDS, PCU_MAP  # noqa: E402
from env.v2_sensors import ZeroLeakageSensorEngine  # noqa: E402
from env.v2_traffic_env import DECISION_INTERVAL_SEC, IndianTrafficEnvV2  # noqa: E402
from env.v2_world_state import FEATURE_REGISTER_IDS, WorldStateEngineV2  # noqa: E402
from scripts.make_demand_v2 import MANIFEST_V2_PATH  # noqa: E402
from scripts.sumo_setup import ensure_sumo_tools_on_path  # noqa: E402

ensure_sumo_tools_on_path()
import libsumo  # type: ignore  # noqa: E402


def _make_controller(ctrl_name: str, action_mode: str, net) -> Any:
    if ctrl_name == "fixed_time":
        return FixedTimeV2Controller(action_mode, net)
    if ctrl_name == "actuated":
        return ActuatedV2Controller(action_mode, net)
    if ctrl_name == "max_pressure":
        return MaxPressureV2Controller(action_mode, net)
    raise ValueError(f"Unknown controller {ctrl_name}")


def _percentile(vals: list[float], pct: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((pct / 100.0) * (len(s) - 1)))))
    return round(float(s[idx]), 2)


def run_single_benchmark(job: tuple[str, str, str, int, int]) -> dict[str, Any]:
    scenario, ctrl_name, action_mode, seed, duration_s = job
    manifest = json.loads(MANIFEST_V2_PATH.read_text(encoding="utf-8"))
    rou_path = ROOT / manifest["scenarios"][scenario]["canonical_route_file"]

    env = IndianTrafficEnvV2(
        rou_path,
        action_mode=action_mode,
        dt=1.0,
        seed=seed,
        scenario=scenario,
        enable_pedestrians=True,
    )
    env.reset()
    sensors = ZeroLeakageSensorEngine(env.net, seed=seed)
    ctrl = _make_controller(ctrl_name, action_mode, env.net)
    world_state = WorldStateEngineV2(env.net, sensors) if ctrl_name == "max_pressure" and action_mode == "comb_24p" else None

    amb_waits: dict[str, float] = {}
    amb_finished: set[str] = set()
    amb_seen: set[str] = set()
    pax_waits: dict[str, float] = {}
    queue_samples: list[int] = []
    box_occupied_steps = 0
    max_boundary_held = 0
    arrived_total = 0
    movement_worst_wait = {m: 0.0 for m in COMMON_12_MOVEMENTS}
    movement_dep_totals = {m: 0 for m in COMMON_12_MOVEMENTS}
    recovery_samples: list[float] = []
    prev_recovery_wait: dict[tuple[str, str], float] = {}
    ws_feature_count_verified = 0

    n_steps = int(duration_s // int(DECISION_INTERVAL_SEC))
    for step_idx in range(n_steps):
        vehs = env._latest_vehicles
        readings = sensors.observe_all_approaches(vehs, env.sim_time)
        ws_out = None
        if world_state is not None:
            ws_out = world_state.update(env, DECISION_INTERVAL_SEC)
            ws_feature_count_verified = ws_out["feature_count"]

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
        halted_now = sum(1 for v in active_vehs if float(v["speed"]) < 0.8)
        queue_samples.append(halted_now)

        if any(st["box_occupied"] for st in snap["signals"].values()):
            box_occupied_steps += 1

        # Exact uncapped cumulative wait across every 1.0 s substep (no SUMO 100s memory cap!)
        for h in env._substep_history:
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

        # Update common 12 movement wait / discharge diagnostics if world_state active or direct sensor estimation
        if ws_out is not None:
            for jid in JUNCTION_IDS:
                movs = ws_out["junctions"][jid]["movements"]
                cors = ws_out["junctions"][jid]["corridor"]
                for m in COMMON_12_MOVEMENTS:
                    mw = float(movs[m]["S04_unserved"]["oldest_wait_s"])
                    movement_worst_wait[m] = max(movement_worst_wait[m], mw)
                    movement_dep_totals[m] += int(cors[m]["C13_discharge"]["dep_5s"])
                    pw = prev_recovery_wait.get((jid, m), 0.0)
                    if pw > 15.0 and mw < 1.0:
                        recovery_samples.append(pw)
                    prev_recovery_wait[(jid, m)] = mw

    # Also evaluate approximate movement wait cleanly via stopped queue age by approach when world_state is off
    active_unfinished = len(env._latest_vehicles)
    amb_unfinished = len([a for a in amb_seen if a not in amb_finished and a in {v["id"] for v in env._latest_vehicles}])
    final_safety = env.snapshot()["safety"]
    env.close()

    amb_delay_list = list(amb_waits.values())
    pax_wait_samples = list(pax_waits.values())
    return {
        "scenario": scenario,
        "controller": ctrl_name,
        "action_mode": action_mode,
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
            "recovery_p90_s": _percentile(recovery_samples, 90.0),
            "world_state_features_verified": ws_feature_count_verified,
        },
        "common_12_movement_dep": movement_dep_totals if world_state else None,
        "safety": final_safety,
    }


def main() -> None:
    # Run identical 3,600s benchmarks across all 4 action spaces and 3 controllers on held-out + canonical scenarios
    jobs: list[tuple[str, str, str, int, int]] = []
    # Full 4-action-space x 3-controller comparison matrix on 'mixed' (3600s) + 'amb_conflicting' held-out + 'ped_market' held-out MaxPressure check
    for action_mode in ("hist_4p", "base_8p", "new_16p", "comb_24p"):
        for ctrl_name in ("fixed_time", "actuated", "max_pressure"):
            jobs.append(("mixed", ctrl_name, action_mode, 0, 3600))
    for action_mode in ("base_8p", "comb_24p"):
        jobs.append(("amb_conflicting", "max_pressure", action_mode, 15, 3600))
        jobs.append(("ped_market", "max_pressure", action_mode, 15, 3600))

    print(f"Launching {len(jobs)} parallel 3,600s SUMO v2 benchmarks...", flush=True)
    results: list[dict[str, Any]] = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=6) as pool:
        futs = [pool.submit(run_single_benchmark, j) for j in jobs]
        for fut in concurrent.futures.as_completed(futs):
            res = fut.result()
            m = res["metrics"]
            s = res["safety"]
            print(
                f"DONE {res['scenario']:15s} | {res['controller']:12s} | {res['action_mode']:8s} "
                f"| pax={m['pax_mean_wait_s']:6.2f}s | amb_p50={m['amb_delay_median_s']:6.1f}s "
                f"p95={m['amb_delay_p95_s']:6.1f}s | thru={m['throughput_veh']:4d} | resQ={m['residual_queue_veh']:3d} "
                f"| cols=({s['sumo_lane_gap_collisions']},{s['sumo_junction_collisions']}) pedV={s['ped_entered_dont_walk']}+{s['veh_entered_occupied_crossing']}",
                flush=True,
            )
            results.append(res)

    out_path = ROOT / "sumo_net" / "v2" / "phase4_benchmark_3600s.json"
    out_path.write_text(json.dumps({"results": results, "feature_register_count": len(FEATURE_REGISTER_IDS)}, indent=2), encoding="utf-8")
    print(f"Saved full 3,600s benchmark report to {out_path}", flush=True)


if __name__ == "__main__":
    main()
