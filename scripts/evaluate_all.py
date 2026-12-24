"""Evaluate all 7 controllers across unseen test scenarios and seeds (Phase 6)."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from baselines.actuated import ActuatedController  # noqa: E402
from baselines.base import BaseController  # noqa: E402
from baselines.fixed_time import FixedTimeController  # noqa: E402
from baselines.max_pressure import MaxPressureController  # noqa: E402
from baselines.preemption import PreemptionWrapper  # noqa: E402
from env.config import DEFAULT_HORIZON, SCENARIOS, TEST_SEEDS  # noqa: E402
from env.traffic_env import TrafficEnv  # noqa: E402
from marl.infer import MARLController  # noqa: E402

CONTROLLERS: tuple[str, ...] = (
    "fixed",
    "actuated",
    "maxpressure",
    "ippo",
    "ippo_coop",
    "mappo",
    "mappo_preempt",
)

CSV_COLUMNS: tuple[str, ...] = (
    "controller",
    "scenario",
    "seed",
    "avg_passenger_wait",
    "ambulance_delay",
    "corridor_time",
    "avg_queue",
    "max_queue",
    "throughput",
    "backlog",
    "teleports",
)


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _make_controller(name: str, env: TrafficEnv) -> BaseController:
    if name == "fixed":
        return FixedTimeController()
    if name == "actuated":
        return ActuatedController()
    if name == "maxpressure":
        return MaxPressureController()
    if name == "ippo":
        return MARLController(ROOT / "checkpoints" / "ippo_best.pt", name="ippo")
    if name == "ippo_coop":
        return MARLController(ROOT / "checkpoints" / "ippo_coop_best.pt", name="ippo_coop")
    if name == "mappo":
        return MARLController(ROOT / "checkpoints" / "mappo_best.pt", name="mappo")
    if name == "mappo_preempt":
        inner = MARLController(ROOT / "checkpoints" / "mappo_best.pt", name="mappo")
        return PreemptionWrapper(inner, env=env, name="mappo_preempt")
    raise ValueError(f"Unknown controller '{name}'.")


def _run_single_episode(task: tuple[str, str, int, int]) -> dict[str, Any]:
    controller_name, scenario, seed, horizon = task
    # Prevent CPU thread oversubscription inside spawned libsumo workers
    try:
        import torch

        torch.set_num_threads(1)
    except Exception:
        pass

    env = TrafficEnv(
        scenario=scenario,
        seed=seed,
        gui=False,
        horizon=horizon,
        split="test",
    )
    try:
        route_path = env._resolve_route_file(scenario, seed, "test")
        route_sha = _file_sha256(route_path)

        ctrl = _make_controller(controller_name, env)
        obs, info = env.reset(scenario=scenario, seed=seed)
        ctrl.reset()
        if getattr(ctrl, "uses_sumo_actuated", False):
            env.set_sumo_actuated(True)

        done = False
        while not done:
            actions = ctrl.act(obs, info)
            obs, _, done, info = env.step(actions)

        metrics = env.get_metrics()
    finally:
        env.close()

    deadlocked = (
        int(metrics["backlog"]) > 50
        or int(metrics["teleports"]) > 0
        or (int(metrics["queue"]) > 0 and int(metrics["throughput"]) == 0)
    )
    row = {
        "controller": controller_name,
        "scenario": scenario,
        "seed": int(seed),
        "avg_passenger_wait": float(metrics["avg_passenger_wait"]),
        "ambulance_delay": float(metrics["ambulance_delay"]),
        "corridor_time": float(metrics["corridor_time"]),
        "avg_queue": float(metrics["avg_queue"]),
        "max_queue": int(metrics["max_queue"]),
        "throughput": int(metrics["throughput"]),
        "backlog": int(metrics["backlog"]),
        "teleports": int(metrics["teleports"]),
        "_route_file": route_path.relative_to(ROOT).as_posix(),
        "_route_sha256": route_sha,
        "_deadlocked": bool(deadlocked),
    }
    return row


def run_evaluation(
    controllers: tuple[str, ...] = CONTROLLERS,
    scenarios: tuple[str, ...] = SCENARIOS,
    seeds: tuple[int, ...] = TEST_SEEDS,
    horizon: int = DEFAULT_HORIZON,
    workers: int | None = None,
    out_csv: Path = ROOT / "results" / "eval.csv",
    out_json: Path = ROOT / "results" / "eval_summary.json",
) -> tuple[Path, Path]:
    tasks: list[tuple[str, str, int, int]] = [
        (ctrl, sc, int(seed), int(horizon))
        for ctrl in controllers
        for sc in scenarios
        for seed in seeds
    ]
    n_workers = workers if workers is not None else min(8, os.cpu_count() or 1)
    n_workers = max(1, min(n_workers, len(tasks)))

    t0 = time.perf_counter()
    print(
        f"Running {len(tasks)} test episodes ({len(controllers)} controllers × "
        f"{len(scenarios)} scenarios × {len(seeds)} seeds, horizon={horizon}s, "
        f"workers={n_workers}, split='test', --time-to-teleport -1, bluelight=OFF)..."
    )

    if n_workers == 1:
        rows = [_run_single_episode(t) for t in tasks]
    else:
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=n_workers) as pool:
            rows = []
            for idx, res in enumerate(pool.imap(_run_single_episode, tasks), start=1):
                rows.append(res)
                if idx % 25 == 0 or idx == len(tasks):
                    elapsed = time.perf_counter() - t0
                    print(f"  Completed {idx}/{len(tasks)} episodes ({elapsed:.1f}s)...")

    # Verify identical demand across every controller for each (scenario, seed)
    demand_hashes: dict[str, str] = {}
    deadlocked_runs: list[dict[str, Any]] = []
    for r in rows:
        key = f"{r['scenario']}:seed{r['seed']}"
        sha = r["_route_sha256"]
        if key in demand_hashes:
            assert demand_hashes[key] == sha, f"Demand mismatch for {key} across controllers!"
        else:
            demand_hashes[key] = sha
        if r["_deadlocked"]:
            deadlocked_runs.append(
                {
                    "controller": r["controller"],
                    "scenario": r["scenario"],
                    "seed": r["seed"],
                    "backlog": r["backlog"],
                    "teleports": r["teleports"],
                    "throughput": r["throughput"],
                }
            )

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(CSV_COLUMNS))
        writer.writeheader()
        for r in rows:
            writer.writerow({col: r[col] for col in CSV_COLUMNS})

    summary_payload = {
        "split": "test",
        "horizon": int(horizon),
        "controllers": list(controllers),
        "scenarios": list(scenarios),
        "seeds": [int(s) for s in seeds],
        "total_runs": len(rows),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "demand_hashes": demand_hashes,
        "deadlocked_runs": deadlocked_runs,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary_payload, indent=2) + "\n", encoding="utf-8")

    print(
        f"Saved {out_csv} ({len(rows)} rows) and {out_json} in {summary_payload['elapsed_sec']}s. "
        f"Deadlocked runs flagged: {len(deadlocked_runs)}."
    )
    return out_csv, out_json


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate all 7 controllers on unseen test demand.")
    parser.add_argument("--horizon", type=int, default=DEFAULT_HORIZON)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--scenarios", nargs="+", default=list(SCENARIOS))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(TEST_SEEDS))
    parser.add_argument("--out-csv", type=Path, default=ROOT / "results" / "eval.csv")
    parser.add_argument("--out-json", type=Path, default=ROOT / "results" / "eval_summary.json")
    args = parser.parse_args()

    run_evaluation(
        scenarios=tuple(args.scenarios),
        seeds=tuple(args.seeds),
        horizon=args.horizon,
        workers=args.workers,
        out_csv=args.out_csv,
        out_json=args.out_json,
    )


if __name__ == "__main__":
    main()
