"""Matched Phase 1 comparison. Run from the repository root with python -m scripts.phase1."""
import csv
import multiprocessing as mp
import time
from datetime import datetime, timezone

from scripts.evaluate_v2 import (
    ROOT, SCENARIOS, TEST_SEEDS, MULTI_AMB_SCENARIOS, MULTI_AMB_SEEDS,
    TrafficEnv, _run_episode, _git_commit, _sumo_version,
)
from scripts.make_demand import generate_route_file

BASE = ("fixed", "actuated", "maxpressure", "ippo", "ippo_coop", "mappo")
CONTROLLERS = tuple(name + suffix for name in BASE for suffix in ("", "_live"))
OUT = ROOT / "results" / "phase1"
SUITES = (
    ("multi_amb", MULTI_AMB_SCENARIOS, MULTI_AMB_SEEDS, 600),
    ("test", SCENARIOS, TEST_SEEDS, 1800),
    ("peak_test", ("peak",), range(200, 205), 1800),
)


def main():
    OUT.mkdir(exist_ok=True)
    env = TrafficEnv()
    for seed in range(200, 205):
        path = ROOT / "sumo_net" / "demand" / "peak" / f"peak_seed{seed}.rou.xml"
        if not path.exists():
            generate_route_file("peak", seed, path, env._route_table)
    run = (datetime.now(timezone.utc).strftime("phase1_%Y%m%dT%H%M%SZ"), _git_commit(), _sumo_version())
    tasks = [(*run, horizon, seed, ctrl, sc, split)
             for split, scenarios, seeds, horizon in SUITES
             for sc in scenarios for seed in seeds for ctrl in CONTROLLERS]
    start = time.monotonic()
    with mp.get_context("spawn").Pool(12) as pool, (OUT / "runs.csv").open("w", newline="") as f:
        for i, row in enumerate(pool.imap_unordered(_run_episode, tasks), 1):
            if i == 1:
                writer = csv.DictWriter(f, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            f.flush()
            if i % 12 == 0:
                print(i, len(tasks), round(time.monotonic()-start, 1), flush=True)


if __name__ == "__main__":
    main()
    from scripts.phase1_report import report
    report()
