"""Grid-search fixed-time cycle splits and offsets on TRAINING demand only."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from baselines.fixed_time import FixedTimeController  # noqa: E402
from env.config import (  # noqa: E402
    FIXED_TIME_CYCLE_CANDIDATES,
    FIXED_TIME_OFFSET_STEPS,
    FIXED_TIME_PLAN_PATH,
    JUNCTIONS,
)
from env.traffic_env import TrafficEnv  # noqa: E402

# Training-only tuning subset (never touch test demand!)
TUNE_SCENARIOS = ("mixed", "rush_asymmetric")
TUNE_SEED = 0
TUNE_HORIZON = 600


def _build_offset_map(step: int) -> dict[str, int]:
    # Progressive green-wave offsets along W->E columns (J1->J2->J3, J4->J5->J6)
    # and slight stagger on the south row (J4..J6).
    return {
        "J1": 0,
        "J2": step,
        "J3": 2 * step,
        "J4": step // 2,
        "J5": step + step // 2,
        "J6": 2 * step + step // 2,
    }


def _score_plan(greens: tuple[int, int, int, int], offsets: dict[str, int]) -> float:
    delays: list[float] = []
    for scenario in TUNE_SCENARIOS:
        ctrl = FixedTimeController(green_durations=greens, offsets=offsets, plan_path=None)
        ctrl.reset()
        env = TrafficEnv(
            scenario=scenario,
            seed=TUNE_SEED,
            horizon=TUNE_HORIZON,
            split="train",
        )
        try:
            obs, info = env.reset()
            done = False
            while not done:
                actions = ctrl.act(obs, info)
                obs, _, done, info = env.step(actions)
            m = env.get_metrics()
            delays.append(float(m["avg_passenger_wait"]))
        finally:
            env.close()
    return sum(delays) / len(delays)


def main() -> None:
    best_greens = FIXED_TIME_CYCLE_CANDIDATES[0]
    best_score = float("inf")

    print("Stage 1: Searching cycle green splits (offsets=0) on training demand...")
    zero_offsets = {j: 0 for j in JUNCTIONS}
    for greens in FIXED_TIME_CYCLE_CANDIDATES:
        score = _score_plan(greens, zero_offsets)
        print(f"  greens={greens} -> mean avg_passenger_wait={score:.3f}s")
        if score < best_score:
            best_score = score
            best_greens = greens

    print(f"\nBest green split: {best_greens} (wait={best_score:.3f}s)")
    print("Stage 2: Searching progressive offsets on training demand...")
    best_offset_step = 0
    best_offsets = zero_offsets
    for step in FIXED_TIME_OFFSET_STEPS:
        offsets = _build_offset_map(step)
        score = _score_plan(best_greens, offsets)
        print(f"  offset_step={step}s ({offsets}) -> mean avg_passenger_wait={score:.3f}s")
        if score < best_score:
            best_score = score
            best_offset_step = step
            best_offsets = offsets

    plan = {
        "green_durations": list(best_greens),
        "offsets": best_offsets,
        "offset_step_sec": best_offset_step,
        "tuned_on": {
            "split": "train",
            "scenarios": list(TUNE_SCENARIOS),
            "seed": TUNE_SEED,
            "horizon_sec": TUNE_HORIZON,
        },
        "mean_avg_passenger_wait": round(best_score, 4),
    }
    FIXED_TIME_PLAN_PATH.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved tuned fixed-time plan to {FIXED_TIME_PLAN_PATH}:")
    print(json.dumps(plan, indent=2))


if __name__ == "__main__":
    main()
