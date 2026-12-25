from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.scenario_director import ScenarioDirector  # noqa: E402
from backend.v2_live import V2SimManager  # noqa: E402
from env.traffic_env import TrafficEnv  # noqa: E402


def verify_spillback_lifecycle_and_no_dup() -> dict:
    # 1. Verify ScenarioDirector startup/reset consistency
    d_init = ScenarioDirector("spillback_stress", seed=0)
    assert d_init.dynamic_mode is True and d_init.spillback_stage == "accumulate", (
        f"Init failed: {d_init.dynamic_mode}, {d_init.spillback_stage}"
    )
    d_init.reset("peak", seed=0)
    assert d_init.dynamic_mode is False and d_init.spillback_stage == "idle"
    d_init.reset("spillback_stress", seed=0)
    assert d_init.dynamic_mode is True and d_init.spillback_stage == "accumulate"

    # 2. Verify accumulate -> clearing -> cleared lifecycle
    rt = {"W1_J3": ["W1_to_J1", "J1_to_J2", "J2_to_J3", "J3_to_E3"]}
    spawns, _, b1 = d_init.plan_step(0.0, 20, rt)
    assert len(spawns) == 10 and b1["spillback_stage"] == "accumulate"
    spawns2, _, b2 = d_init.plan_step(10.0, 1000, rt)
    assert len(spawns2) == 0 and b2["spillback_stage"] == "clearing"
    spawns3, _, b3 = d_init.plan_step(50.0, 0, rt)
    assert len(spawns3) == 0 and b3["spillback_stage"] == "cleared"

    # 3. Verify static spawns are stripped when dynamic_mode resets directly into spillback_stress
    env = TrafficEnv(scenario="spillback_stress", seed=0, gui=False, split="train")
    env.reset(scenario="spillback_stress", seed=0)
    before_pending = len(env._traci.simulation.getPendingVehicles())
    env.freeze_static_spawns()
    after_pending = len(env._traci.simulation.getPendingVehicles())
    env.close()
    assert after_pending == 0, f"Static spawns still pending: {after_pending}"

    return {
        "init_spillback": "accumulate",
        "lifecycle": [b1["spillback_stage"], b2["spillback_stage"], b3["spillback_stage"]],
        "static_pending_before_freeze": before_pending,
        "static_pending_after_freeze": after_pending,
    }


def verify_v2_live_manager() -> dict:
    mgr = V2SimManager(initial_scenario="spillback_stress", initial_seed=0, initial_controller="maxpressure")
    mgr.start()
    ticks = []
    deadline = time.monotonic() + 20.0
    try:
        while time.monotonic() < deadline and len(ticks) < 3:
            try:
                msg = mgr.frame_queue.get(timeout=2.0)
                if msg.get("type") == "tick":
                    ticks.append(msg)
            except Exception:
                pass
    finally:
        mgr.stop(timeout=3.0)
    assert len(ticks) >= 1, "No v2 live tick received!"
    last = ticks[-1]
    assert last["v2_mode"] is True
    assert last["world_state_summary"]["feature_count"] == 40
    assert last["scenario_director"]["spillback_stage"] == "accumulate"
    return {
        "ticks_received": len(ticks),
        "t": last["t"],
        "active_vehicles": last["active_vehicles"],
        "pedestrians": len(last["pedestrians"]),
        "signal_len_J1": len(last["signals"]["J1"]["state"]),
        "feature_count": last["world_state_summary"]["feature_count"],
        "spillback_stage": last["scenario_director"]["spillback_stage"],
    }


if __name__ == "__main__":
    res = {
        "spillback_lifecycle": verify_spillback_lifecycle_and_no_dup(),
        "v2_live": verify_v2_live_manager(),
    }
    print(json.dumps(res, indent=2))
