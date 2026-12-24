"""Record side-by-side compressed replay comparison (Fixed-Time vs MAPPO) for judges."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from baselines.fixed_time import FixedTimeController  # noqa: E402
from env.config import JUNCTIONS, STEP_DURATION  # noqa: E402
from env.traffic_env import TrafficEnv  # noqa: E402
from marl.infer import MARLController  # noqa: E402

VEHICLE_TYPES = ["two_wheeler", "auto_rickshaw", "car", "bus", "ambulance"]
VTYPE_TO_IDX = {vt: i for i, vt in enumerate(VEHICLE_TYPES)}

DEFAULT_SCENARIO = "ambulance_frequent"
DEFAULT_SEED = 100
DEFAULT_SPLIT = "test"
DEFAULT_HORIZON = 300


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _record_episode(
    controller_name: str,
    controller: Any,
    scenario: str,
    seed: int,
    split: str,
    horizon: int,
) -> dict[str, Any]:
    env = TrafficEnv(scenario=scenario, seed=seed, gui=False, horizon=horizon, split=split)
    frames: list[dict[str, Any]] = []

    def on_tick(cur_env: TrafficEnv) -> None:
        snap = cur_env.snapshot()
        kpis = cur_env.get_metrics()
        compact_vehs = [
            [
                v["id"],
                VTYPE_TO_IDX.get(v["type"], 2),
                round(float(v["x"]), 2),
                round(float(v["y"]), 2),
                round(float(v["angle"]), 1),
                round(float(v["length"]), 2),
            ]
            for v in snap["vehicles"]
        ]
        compact_sigs = {
            jid: [int(snap["signals"][jid]["phase"]), str(snap["signals"][jid]["state"])]
            for jid in JUNCTIONS
        }
        frames.append(
            {
                "t": round(float(snap["t"]), 1),
                "v": compact_vehs,
                "s": compact_sigs,
                "k": kpis,
            }
        )

    env.set_tick_callback(on_tick)
    try:
        obs, info = env.reset(scenario=scenario, seed=seed)
        controller.reset()
        route_path = env._resolve_route_file(scenario, seed, split)
        route_sha = _file_sha256(route_path)

        # Capture initial frame at t=0
        on_tick(env)

        done = False
        steps = horizon // STEP_DURATION
        for _ in range(steps):
            if done:
                break
            actions = controller.act(obs, info)
            obs, _, done, info = env.step(actions)

        summary = env.get_metrics()
    finally:
        env.close()

    return {
        "controller": controller_name,
        "scenario": scenario,
        "seed": seed,
        "split": split,
        "horizon": horizon,
        "route_file": route_path.relative_to(ROOT).as_posix(),
        "route_sha256": route_sha,
        "summary": summary,
        "frames": frames,
    }


def record_comparison(
    scenario: str = DEFAULT_SCENARIO,
    seed: int = DEFAULT_SEED,
    split: str = DEFAULT_SPLIT,
    horizon: int = DEFAULT_HORIZON,
    checkpoint_path: Path = ROOT / "checkpoints" / "mappo_best.pt",
    out_dir: Path = ROOT / "results" / "replay",
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    fixed_ctrl = FixedTimeController()
    mappo_ctrl = MARLController(checkpoint_path=checkpoint_path, name="mappo")

    print(f"Recording Fixed-Time replay ({scenario}, {split} seed={seed}, {horizon}s)...")
    fixed_data = _record_episode("fixed", fixed_ctrl, scenario, seed, split, horizon)
    print(f"Recording MAPPO replay ({scenario}, {split} seed={seed}, {horizon}s)...")
    mappo_data = _record_episode("mappo", mappo_ctrl, scenario, seed, split, horizon)

    assert fixed_data["route_sha256"] == mappo_data["route_sha256"], (
        "Fixed and MAPPO replays did not use identical demand!"
    )

    payload = {
        "scenario": scenario,
        "seed": seed,
        "split": split,
        "horizon": horizon,
        "vehicle_types": VEHICLE_TYPES,
        "junctions": list(JUNCTIONS),
        "route_file": fixed_data["route_file"],
        "route_sha256": fixed_data["route_sha256"],
        "fixed": {
            "summary": fixed_data["summary"],
            "frames": fixed_data["frames"],
        },
        "mappo": {
            "summary": mappo_data["summary"],
            "frames": mappo_data["frames"],
        },
    }

    gz_path = out_dir / "comparison.json.gz"
    raw_bytes = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    with gzip.open(gz_path, "wb", compresslevel=9) as fh:
        fh.write(raw_bytes)

    manifest = {
        "scenario": scenario,
        "seed": seed,
        "split": split,
        "horizon": horizon,
        "file": "comparison.json.gz",
        "size_bytes": gz_path.stat().st_size,
        "frame_count": len(fixed_data["frames"]),
        "route_file": fixed_data["route_file"],
        "route_sha256": fixed_data["route_sha256"],
        "fixed_summary": fixed_data["summary"],
        "mappo_summary": mappo_data["summary"],
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    print(
        f"Saved {gz_path} ({gz_path.stat().st_size / 1024:.1f} KB, "
        f"{len(fixed_data['frames'])} frames).\n"
        f"  Fixed-Time: {fixed_data['summary']}\n"
        f"  MAPPO:      {mappo_data['summary']}"
    )
    return gz_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Record Fixed vs MAPPO comparison replay.")
    parser.add_argument("--scenario", default=DEFAULT_SCENARIO)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--split", choices=("train", "test"), default=DEFAULT_SPLIT)
    parser.add_argument("--horizon", type=int, default=DEFAULT_HORIZON)
    args = parser.parse_args()
    record_comparison(
        scenario=args.scenario,
        seed=args.seed,
        split=args.split,
        horizon=args.horizon,
    )


if __name__ == "__main__":
    main()
