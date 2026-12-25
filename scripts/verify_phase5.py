from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from env.v2_sensors import ZeroLeakageSensorEngine, verify_zero_route_leakage_ast  # noqa: E402
from env.v2_traffic_env import DECISION_INTERVAL_SEC, IndianTrafficEnvV2  # noqa: E402
from env.v2_world_state import FEATURE_REGISTER_IDS, WorldStateEngineV2  # noqa: E402


def verify_40_features_and_isolation() -> dict:
    # AST zero-leakage check across ALL v2 modules
    ast_violations = verify_zero_route_leakage_ast(
        [
            ROOT / "env" / "v2_network.py",
            ROOT / "env" / "v2_pedestrians.py",
            ROOT / "env" / "v2_sensors.py",
            ROOT / "env" / "v2_traffic_env.py",
            ROOT / "env" / "v2_baselines.py",
            ROOT / "env" / "v2_world_state.py",
        ]
    )
    assert not ast_violations, f"AST leakage violations: {ast_violations}"

    rou = ROOT / "sumo_net" / "v2" / "demand_v2" / "ambulance_frequent_s0_3600s.rou.xml"
    env = IndianTrafficEnvV2(rou, action_mode="comb_24p", dt=1.0, seed=0, scenario="ambulance_frequent")
    env.reset()
    sensors = ZeroLeakageSensorEngine(env.net, seed=0)
    ws = WorldStateEngineV2(env.net, sensors)

    saw_amb = False
    saw_unknown_tag = False
    saw_estimated_tag = False
    saw_observed_tag = False
    last_out = None
    for step_idx in range(18):
        p = [20, 21, 8, 9, 10, 11][step_idx % 6]
        env.step({j: p for j in ("J1", "J2", "J3", "J4", "J5", "J6")})
        out = ws.update(env, DECISION_INTERVAL_SEC)
        last_out = out
        if any(out["junctions"][j]["ambulances"] for j in ("J1", "J2", "J3", "J4", "J5", "J6")):
            saw_amb = True
        txt = json.dumps(out)
        if '"unknown"' in txt or '"observed_with_unknown"' in txt:
            saw_unknown_tag = True
        if '"estimated"' in txt or '"estimated_far_observed_near"' in txt:
            saw_estimated_tag = True
        if '"observed"' in txt:
            saw_observed_tag = True
    env.close()

    assert last_out is not None
    assert last_out["feature_count"] == 40
    assert last_out["feature_ids"] == list(FEATURE_REGISTER_IDS)
    assert saw_amb and saw_observed_tag and saw_estimated_tag and saw_unknown_tag

    meta = json.loads((ROOT / "checkpoints_v2_24p" / "metadata.json").read_text(encoding="utf-8"))
    assert meta["training_started"] is False
    assert meta["legacy_8p_weights_blocked"] is True
    assert meta["num_actions"] == 24

    return {
        "ast_violations": ast_violations,
        "feature_count": last_out["feature_count"],
        "saw_ambulance_channels": saw_amb,
        "tags_present": {"observed": saw_observed_tag, "estimated": saw_estimated_tag, "unknown": saw_unknown_tag},
        "checkpoint_isolation": meta,
    }


if __name__ == "__main__":
    print(json.dumps(verify_40_features_and_isolation(), indent=2))
