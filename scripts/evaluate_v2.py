"""Synchronized v2 evaluation framework with single-source-of-truth raw JSONL & audit checks."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import multiprocessing as mp
import os
import subprocess
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.preemption import LivePreemptionWrapper  # noqa: E402
from baselines.actuated import ActuatedController  # noqa: E402
from baselines.base import BaseController  # noqa: E402
from baselines.emergency import get_compatibility_matrix  # noqa: E402
from baselines.fixed_time import FixedTimeController  # noqa: E402
from baselines.max_pressure import MaxPressureController  # noqa: E402
from baselines.preemption import PreemptionWrapper  # noqa: E402
from env.config import DEFAULT_HORIZON, JUNCTIONS, SCENARIOS, TEST_SEEDS  # noqa: E402
from env.traffic_env import TrafficEnv  # noqa: E402
from marl.infer import MARLController  # noqa: E402
from scripts.make_multi_amb_demand import MULTI_AMB_SCENARIOS, MULTI_AMB_SEEDS  # noqa: E402

ALL_EVAL_CONTROLLERS: tuple[str, ...] = (
    "fixed",
    "actuated",
    "maxpressure",
    "ippo",
    "ippo_coop",
    "mappo",
    "mappo_preempt",
    "mappo_preempt_live",
)


def _git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return "unknown"


def _sumo_version() -> str:
    try:
        import libsumo

        return str(libsumo.getVersion()[1])
    except Exception:
        return "unknown"


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _make_controller(name: str, env: TrafficEnv) -> tuple[BaseController, str]:
    if name.endswith("_live") and name != "mappo_preempt_live":
        inner, ckpt = _make_controller(name.removesuffix("_live"), env)
        wrapper = LivePreemptionWrapper(inner, env=env, name=name)
        return wrapper, ckpt
    if name.startswith(("p3_", "p4_", "p5_")):
        path = ROOT / f"checkpoints/phase{name[1]}" / f"{name[3:]}_best.pt"
        return MARLController(path,name=name), _file_sha256(path)
    if name in ("p2_ippo", "p2_ippo_coop", "p2_mappo"):
        path = ROOT / "checkpoints/phase2" / f"{name[3:]}_best.pt"
        return MARLController(path, name=name), _file_sha256(path)
    if name == "fixed":
        return FixedTimeController(), "none"
    if name == "actuated":
        return ActuatedController(), "none"
    if name == "maxpressure":
        return MaxPressureController(), "none"
    if name == "ippo":
        p = ROOT / "checkpoints" / "ippo_best.pt"
        return MARLController(p, name="ippo"), p.name
    if name == "ippo_coop":
        p = ROOT / "checkpoints" / "ippo_coop_best.pt"
        return MARLController(p, name="ippo_coop"), p.name
    if name == "mappo":
        p = ROOT / "checkpoints" / "mappo_best.pt"
        return MARLController(p, name="mappo"), p.name
    if name == "mappo_preempt":
        p = ROOT / "checkpoints" / "mappo_best.pt"
        return PreemptionWrapper(MARLController(p, name="mappo"), env=env, name="mappo_preempt", use_scheduler=False), p.name
    if name == "mappo_preempt_live":
        p = ROOT / "checkpoints" / "mappo_best.pt"
        return LivePreemptionWrapper(MARLController(p, name="mappo"), env=env, name="mappo_preempt_live"), p.name
    raise ValueError(f"Unknown controller: {name}")


def _run_episode(task: tuple[str, str, str, int, int, str, str, str]) -> dict[str, Any]:
    eval_id, git_commit, sumo_ver, horizon, seed, controller_name, scenario, split = task
    try:
        import torch

        torch.set_num_threads(1)
    except Exception:
        pass

    compat = get_compatibility_matrix()
    mode = {"p3":"p3", "p4":"graph","p5":"p3"}.get(controller_name[:2], controller_name.startswith("p2_"))
    env = TrafficEnv(scenario=scenario, seed=seed, gui=False, horizon=horizon, split=split,
                     sublane=mode)
    env.no_flush = controller_name.endswith("_advisory")
    conflict_green_events = 0

    def on_tick(e: TrafficEnv) -> None:
        nonlocal conflict_green_events

        for j in JUNCTIONS:
            if compat.state_has_conflicts(j, e._tls_states[j]):
                conflict_green_events += 1

    env.set_tick_callback(on_tick)
    invalid_phase_requests = 0
    try:
        route_path = env._resolve_route_file(scenario, seed, split)
        route_sha = _file_sha256(route_path)
        ctrl, ckpt_id = _make_controller(controller_name.removesuffix("_advisory"), env)
        obs, info = env.reset(scenario=scenario, seed=seed)
        ctrl.reset()
        if getattr(ctrl, "uses_sumo_actuated", False):
            env.set_sumo_actuated(True)

        priority_steps = 0
        done = False
        while not done:
            actions = ctrl.act(obs, info)
            obs, _, done, info = env.step(actions)
            invalid_phase_requests += int(info.get("invalid_actions", 0))

            corridor_active = set(env.corridor.live.active_junctions) if env.corridor else set()
            wrapper_active = (
                set(env._manual_priority if env._actuated_mode else ctrl.active_junctions)
                if isinstance(ctrl, LivePreemptionWrapper)
                else set()
            )
            priority_steps += len(corridor_active | wrapper_active)
        m = env.get_metrics()
        # Extra vehicle accounting directly from MetricsTracker
        tracker = env._metrics
        completed_veh = int(tracker.throughput)
        uninserted_veh = int(m["backlog"])
        active_veh = int(len(tracker.veh_delay) - completed_veh - uninserted_veh)
        if active_veh < 0:
            active_veh = 0
        all_delays = list(tracker.veh_delay.values())
        avg_veh_wait = float(np.mean(all_delays)) if all_delays else 0.0
        p95_wait = float(np.percentile(all_delays, 95)) if all_delays else 0.0
        amb_delays = [
            d for vid, d in tracker.veh_delay.items() if tracker.veh_type.get(vid) == "ambulance"
        ]
        amb_arrived = sum(
            1 for vid, vt in tracker.veh_type.items() if vt == "ambulance" and vid in tracker.veh_arrived_t
        )
        max_amb_delay = float(max(amb_delays)) if amb_delays else 0.0
        amb_completion_rate = float(amb_arrived / len(amb_delays)) if amb_delays else 1.0

        corridor = env.corridor
        diag = ctrl.diagnostics() if hasattr(ctrl, "diagnostics") else {}
        if corridor:
            diag = corridor.live.diagnostics()
    finally:
        env.close()

    deadlocked = (
        int(m["backlog"]) > 50
        or int(m["teleports"]) > 0
        or (int(m["queue"]) > 0 and int(m["throughput"]) == 0)
    )
    return {
        "eval_id": eval_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit,
        "network_id": "curved_2x3_keepClear_sl2015",
        "sumo_version": sumo_ver,
        "controller": controller_name,
        "checkpoint_id": ckpt_id,
        "split": split,
        "scenario": scenario,
        "seed": int(seed),
        "duration_sec": int(horizon),
        "demand_sha256": route_sha,
        # Passenger & vehicle metrics
        "priority_junction_steps": priority_steps,
        "reservations": corridor.reservations if corridor else 0,
        "preclear_steps": corridor.flushes if corridor else 0,
        "contested_steps": corridor.contested if corridor else 0,
        "ambulances": len(amb_delays),
        "amb_arrived": amb_arrived,
        "passenger_stopped_s": round(sum(tracker.veh_pax[v] * t for v,t in tracker.veh_stopped.items()) / max(sum(tracker.veh_pax.values()), 1), 4),
        "ambulance_stopped_s": round(sum(t for v,t in tracker.veh_stopped.items() if tracker.veh_type[v] == "ambulance") / max(len(amb_delays), 1), 4),
        "avg_passenger_wait": round(float(m["avg_passenger_wait"]), 4),
        "avg_vehicle_wait": round(avg_veh_wait, 4),
        "p95_wait": round(p95_wait, 4),
        "avg_queue": round(float(m["avg_queue"]), 4),
        "max_queue": int(m["max_queue"]),
        "throughput": int(m["throughput"]),
        # Emergency metrics
        "ambulance_delay": round(float(m["ambulance_delay"]), 4),
        "max_ambulance_delay": round(max_amb_delay, 4),
        "corridor_time": round(float(m["corridor_time"]), 4),
        "amb_completion_rate": round(amb_completion_rate, 4),
        "detection_to_priority_sec": round(float(diag.get("detection_to_priority_sec", 0.0)), 4),
        "amb_blockage_duration": round(float(diag.get("total_blockage_sec", 0.0)), 4),
        "compatible_group_events": int(diag.get("compatible_group_events", 0)),
        "conflict_sequence_events": int(diag.get("conflict_sequence_events", 0)),
        # Network health & accounting
        "completed_vehicles": completed_veh,
        "active_vehicles": active_veh,
        "uninserted_vehicles": uninserted_veh,
        "backlog": int(m["backlog"]),
        "teleports": int(m["teleports"]),
        "deadlock_events": int(deadlocked),
        "invalid_route_events": int(diag.get("invalid_route_events", 0)),
        # Safety metrics
        "conflict_green_events": int(conflict_green_events),
        "invalid_phase_requests": int(invalid_phase_requests),
        "preemption_timeout_events": int(diag.get("timeout_events", 0)),
    }


def _mean_std_ci(vals: list[float]) -> dict[str, float]:
    n = len(vals)
    if n == 0:
        return {"mean": 0.0, "std": 0.0, "ci95": 0.0, "n": 0}
    mean = float(np.mean(vals))
    std = float(np.std(vals))
    ci = 1.96 * std / math.sqrt(n) if n > 1 else 0.0
    return {"mean": round(mean, 4), "std": round(std, 4), "ci95": round(ci, 4), "n": n}


def run_suite(
    suite_name: str,
    controllers: tuple[str, ...],
    scenarios: tuple[str, ...],
    seeds: tuple[int, ...],
    split: str,
    horizon: int,
    out_dir: Path,
    workers: int,
) -> tuple[Path, Path]:
    eval_id = f"{suite_name}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    git_commit = _git_commit()
    sumo_ver = _sumo_version()
    tasks = [
        (eval_id, git_commit, sumo_ver, horizon, int(sd), ctrl, sc, split)
        for ctrl in controllers
        for sc in scenarios
        for sd in seeds
    ]
    n_workers = max(1, min(workers, len(tasks)))
    t0 = time.perf_counter()
    print(f"[{suite_name}] Running {len(tasks)} episodes (horizon={horizon}s, workers={n_workers}, eval_id={eval_id})...")

    if n_workers == 1:
        rows = [_run_episode(t) for t in tasks]
    else:
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=n_workers) as pool:
            rows = []
            for idx, r in enumerate(pool.imap(_run_episode, tasks), start=1):
                rows.append(r)
                if idx % 20 == 0 or idx == len(tasks):
                    print(f"  [{suite_name}] {idx}/{len(tasks)} ({time.perf_counter() - t0:.1f}s)")

    # Verify identical demand SHA-256 across controllers for every (scenario, seed)
    hashes: dict[str, str] = {}
    for r in rows:
        key = f"{r['scenario']}:seed{r['seed']}"
        if key in hashes:
            assert hashes[key] == r["demand_sha256"], f"Demand SHA mismatch for {key}"
        else:
            hashes[key] = r["demand_sha256"]

    out_dir.mkdir(parents=True, exist_ok=True)
    raw_jsonl = out_dir / f"{suite_name}_raw.jsonl"
    with raw_jsonl.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")

    # Write synchronized CSV
    csv_path = out_dir / f"{suite_name}.csv"
    cols = list(rows[0].keys())
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)

    # Compute summary directly from raw JSONL rows (single source of truth!)
    metrics_keys = (
        "avg_passenger_wait", "avg_vehicle_wait", "p95_wait",
        "avg_queue", "max_queue", "throughput",
        "ambulance_delay", "max_ambulance_delay", "corridor_time",
        "amb_completion_rate", "detection_to_priority_sec", "amb_blockage_duration",
        "backlog", "teleports", "deadlock_events", "conflict_green_events", "preemption_timeout_events",
    )
    overall: dict[str, dict[str, dict[str, float]]] = {}
    by_scenario: dict[str, dict[str, dict[str, dict[str, float]]]] = defaultdict(dict)
    for ctrl in controllers:
        c_rows = [r for r in rows if r["controller"] == ctrl]
        overall[ctrl] = {mk: _mean_std_ci([float(r[mk]) for r in c_rows]) for mk in metrics_keys}
        for sc in scenarios:
            sc_rows = [r for r in c_rows if r["scenario"] == sc]
            by_scenario[sc][ctrl] = {mk: _mean_std_ci([float(r[mk]) for r in sc_rows]) for mk in metrics_keys}

    # Audit verification: confirm every row matches eval_id and every controller has full seed count
    assert all(r["eval_id"] == eval_id for r in rows)
    expected_n = len(scenarios) * len(seeds)
    for ctrl in controllers:
        assert overall[ctrl]["avg_passenger_wait"]["n"] == expected_n, f"Missing runs for {ctrl}"

    summary = {
        "eval_id": eval_id,
        "suite": suite_name,
        "git_commit": git_commit,
        "sumo_version": sumo_ver,
        "horizon_sec": horizon,
        "split": split,
        "controllers": list(controllers),
        "scenarios": list(scenarios),
        "seeds": list(seeds),
        "total_runs": len(rows),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "demand_hashes": hashes,
        "overall": overall,
        "by_scenario": dict(by_scenario),
        "audit_verified": True,
    }
    summary_path = out_dir / f"{suite_name}_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    # Generate synchronized Markdown report for this suite
    md_lines = [
        f"# Evaluation v2 — `{suite_name}`",
        "",
        f"- **Eval ID**: `{eval_id}` | **Commit**: `{git_commit}` | **SUMO**: `{sumo_ver}` | **Horizon**: `{horizon} s` | **Runs**: `{len(rows)}` (`{len(controllers)}` controllers × `{len(scenarios)}` scenarios × `{len(seeds)}` seeds)",
        "- **Audit**: Single-source-of-truth generated from `" + raw_jsonl.name + "`; identical SHA-256 demand verified across all controllers; `audit_verified = true`.",
        "",
        "## Overall (Mean ± Std [95% CI])",
        "",
        "| Controller | PaxWait (s) | AmbDelay (s) | MaxAmbDelay (s) | Corridor (s) | AvgQ | Thru | AmbComp% | Det→Prio (s) | BlkSec | Conflicts | Timeouts | Tele |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for ctrl in controllers:
        o = overall[ctrl]
        md_lines.append(
            f"| **{ctrl}** | "
            f"{o['avg_passenger_wait']['mean']:.2f} ± {o['avg_passenger_wait']['std']:.2f} [±{o['avg_passenger_wait']['ci95']:.2f}] | "
            f"{o['ambulance_delay']['mean']:.2f} ± {o['ambulance_delay']['std']:.2f} | "
            f"{o['max_ambulance_delay']['mean']:.2f} | "
            f"{o['corridor_time']['mean']:.2f} | "
            f"{o['avg_queue']['mean']:.1f} | "
            f"{o['throughput']['mean']:.0f} | "
            f"{o['amb_completion_rate']['mean']*100:.1f}% | "
            f"{o['detection_to_priority_sec']['mean']:.2f} | "
            f"{o['amb_blockage_duration']['mean']:.1f} | "
            f"{int(round(o['conflict_green_events']['mean']*o['conflict_green_events']['n']))} | "
            f"{int(round(o['preemption_timeout_events']['mean']*o['preemption_timeout_events']['n']))} | "
            f"{o['teleports']['mean']:.2f} |"
        )
    md_lines.append("")
    for sc in scenarios:
        md_lines.extend([
            f"### Scenario: `{sc}`",
            "",
            "| Controller | PaxWait (s) | AmbDelay (s) | Corridor (s) | AvgQ | Thru | AmbComp% | Det→Prio (s) | BlkSec | Conflicts |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for ctrl in controllers:
            s = by_scenario[sc][ctrl]
            md_lines.append(
                f"| {ctrl} | {s['avg_passenger_wait']['mean']:.2f} ± {s['avg_passenger_wait']['std']:.2f} | "
                f"{s['ambulance_delay']['mean']:.2f} ± {s['ambulance_delay']['std']:.2f} | "
                f"{s['corridor_time']['mean']:.2f} | {s['avg_queue']['mean']:.1f} | {s['throughput']['mean']:.0f} | "
                f"{s['amb_completion_rate']['mean']*100:.1f}% | {s['detection_to_priority_sec']['mean']:.2f} | "
                f"{s['amb_blockage_duration']['mean']:.1f} | "
                f"{int(round(s['conflict_green_events']['mean']*s['conflict_green_events']['n']))} |"
            )
        md_lines.append("")

    md_path = out_dir / f"{suite_name}_report.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"[{suite_name}] Saved {csv_path}, {summary_path}, {md_path} in {summary['elapsed_sec']}s.")
    return summary_path, md_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run synchronized v2 evaluations.")
    parser.add_argument("--suite", choices=["peak", "multi_amb", "all"], default="all")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results" / "v2")
    args = parser.parse_args()

    if args.suite in ("peak", "all"):
        run_suite(
            suite_name="peak_v2",
            controllers=ALL_EVAL_CONTROLLERS,
            scenarios=("peak",),
            seeds=(0, 1, 2, 3, 4),
            split="train",
            horizon=DEFAULT_HORIZON,
            out_dir=args.out_dir,
            workers=args.workers,
        )
    if args.suite in ("multi_amb", "all"):
        run_suite(
            suite_name="multi_amb_v2",
            controllers=("fixed", "actuated", "maxpressure", "mappo", "mappo_preempt", "mappo_preempt_live"),
            scenarios=MULTI_AMB_SCENARIOS,
            seeds=MULTI_AMB_SEEDS,
            split="multi_amb",
            horizon=300,
            out_dir=args.out_dir,
            workers=args.workers,
        )


if __name__ == "__main__":
    main()
