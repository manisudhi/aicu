"""Run a baseline controller on a single scenario/seed and print canonical metrics."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from baselines.actuated import ActuatedController  # noqa: E402
from baselines.base import BaseController  # noqa: E402
from baselines.fixed_time import FixedTimeController  # noqa: E402
from baselines.max_pressure import MaxPressureController  # noqa: E402
from env.config import DEFAULT_HORIZON, SCENARIOS  # noqa: E402
from env.traffic_env import TrafficEnv  # noqa: E402


def make_controller(name: str) -> BaseController:
    key = name.lower().replace("-", "_")
    if key == "fixed":
        return FixedTimeController()
    if key == "actuated":
        return ActuatedController()
    if key in ("maxpressure", "max_pressure"):
        return MaxPressureController()
    raise ValueError(f"Unknown controller '{name}'. Choose from: fixed, actuated, maxpressure.")


def run_episode(
    controller_name: str,
    scenario: str,
    seed: int,
    horizon: int = DEFAULT_HORIZON,
    split: str = "train",
    gui: bool = False,
) -> dict[str, float | int]:
    controller = make_controller(controller_name)
    controller.reset()
    env = TrafficEnv(scenario=scenario, seed=seed, gui=gui, horizon=horizon, split=split)
    try:
        obs, info = env.reset()
        if getattr(controller, "uses_sumo_actuated", False):
            env.set_sumo_actuated(True)
        done = False
        while not done:
            actions = controller.act(obs, info)
            obs, _, done, info = env.step(actions)
        return env.get_metrics()
    finally:
        env.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a baseline traffic controller.")
    parser.add_argument(
        "--controller",
        required=True,
        choices=["fixed", "actuated", "maxpressure", "max_pressure"],
        help="Baseline controller name.",
    )
    parser.add_argument("--scenario", required=True, choices=SCENARIOS, help="Scenario name.")
    parser.add_argument("--seed", type=int, default=0, help="Demand seed.")
    parser.add_argument("--horizon", type=int, default=DEFAULT_HORIZON, help="Episode length (s).")
    parser.add_argument("--split", choices=["train", "test"], default="train", help="Demand split.")
    parser.add_argument("--gui", action="store_true", help="Launch SUMO GUI.")
    args = parser.parse_args()

    metrics = run_episode(
        controller_name=args.controller,
        scenario=args.scenario,
        seed=args.seed,
        horizon=args.horizon,
        split=args.split,
        gui=args.gui,
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
