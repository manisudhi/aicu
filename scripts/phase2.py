"""Replay the 60 matched cases for all three new policies with priority off/on."""
import csv
from datetime import datetime, timezone
import multiprocessing as mp
import time

from scripts.evaluate_v2 import _run_episode, _git_commit, _sumo_version
from scripts.phase1 import SUITES
from scripts.train_phase2 import OUT

POLICIES = ("ippo", "ippo_coop", "mappo")
NAMES = tuple(a + suffix for a in POLICIES for suffix in ("", "_live"))


def evaluate():
    run = (datetime.now(timezone.utc).strftime("phase2_%Y%m%dT%H%M%SZ"), _git_commit(), _sumo_version())
    tasks = [(*run, h, sd, "p2_" + name, sc, split)
             for split, scenarios, seeds, h in SUITES
             for sc in scenarios for sd in seeds for name in NAMES]
    start = time.monotonic()
    with mp.get_context("spawn").Pool(12) as pool, (OUT / "runs.csv").open("w", newline="") as f:
        for i, row in enumerate(pool.imap_unordered(_run_episode, tasks), 1):
            if i == 1:
                writer = csv.DictWriter(f, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            f.flush()
            if i % 12 == 0:
                print(i, len(tasks), round(time.monotonic()-start,1), flush=True)


if __name__ == "__main__":
    evaluate()
    from scripts.phase2_report import report
    report()
