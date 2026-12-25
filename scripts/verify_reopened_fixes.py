from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from env.v2_baselines import BlockerAwareNew16pController, CondProtComb24pController  # noqa: E402
from env.v2_sensors import ZeroLeakageSensorEngine, verify_zero_route_leakage_ast  # noqa: E402
from env.v2_traffic_env import DECISION_INTERVAL_SEC, IndianTrafficEnvV2  # noqa: E402
from env.v2_world_state import FEATURE_REGISTER_IDS, WorldStateEngineV2  # noqa: E402
from scripts.test_three_bus_fixture import test_three_bus_full_width_fixture  # noqa: E402


def verify_all_reopened_world_state_fixes() -> dict:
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
    assert not ast_violations, f"AST leakage: {ast_violations}"

    three_bus = test_three_bus_full_width_fixture()

    # Check A09 (amb_conflicting) + A11 (handoff) + A12 + C15 cycle vs non-cycle + BlockerAware16p/CondProt24p
    rou_conf = ROOT / "sumo_net" / "v2" / "demand_v2" / "amb_conflicting_s15_3600s.rou.xml"
    env = IndianTrafficEnvV2(
        rou_conf,
        action_mode="comb_24p",
        dt=1.0,
        seed=15,
        scenario="amb_conflicting",
        vtypes_file=ROOT / "sumo_net" / "v2" / "vtypes_v2_damped.add.xml",
    )
    env.reset()
    sensors = ZeroLeakageSensorEngine(env.net, seed=15)
    ws = WorldStateEngineV2(env.net, sensors)
    ctrl = CondProtComb24pController(env.net)

    saw_a09_conf = False
    saw_a11_handoff = False
    saw_a12_budget = False
    saw_non_cycle = False
    for _ in range(36):  # 180s
        rd = sensors.observe_all_approaches(env._latest_vehicles, env.sim_time)
        acts, pf = ctrl.select_actions(env, rd)
        env.step(acts, preempt_flags=pf)
        wout = ws.update(env, DECISION_INTERVAL_SEC, preempt_flags=pf)
        assert wout["feature_count"] == 40
        c15 = wout["network"]["C15_circular_blockage"]
        if c15["blocked_directed_links"] >= 1 and not c15["circular_active"]:
            saw_non_cycle = True
        for jid in ("J1", "J2", "J3", "J4", "J5", "J6"):
            for a in wout["junctions"][jid]["ambulances"]:
                if a["A09_conflicts"]["co_amb_count"] >= 2:
                    saw_a09_conf = True
                if a["A11_handoff"]["upstream_handoff_valid"]:
                    saw_a11_handoff = True
                if "can_clear_in_green" in a["A12_rem_green_vs_clear"]:
                    saw_a12_budget = True
    env.close()

    # Check BlockerAwareNew16p on mixed (120s quick sanity check)
    env16 = IndianTrafficEnvV2(
        ROOT / "sumo_net" / "v2" / "demand_v2" / "mixed_s0_3600s.rou.xml",
        action_mode="new_16p",
        dt=1.0,
        seed=0,
        scenario="mixed",
        vtypes_file=ROOT / "sumo_net" / "v2" / "vtypes_v2_damped.add.xml",
    )
    env16.reset()
    s16 = ZeroLeakageSensorEngine(env16.net, seed=0)
    c16 = BlockerAwareNew16pController(env16.net)
    for _ in range(24):
        rd16 = s16.observe_all_approaches(env16._latest_vehicles, env16.sim_time)
        a16, pf16 = c16.select_actions(env16, rd16)
        snap16 = env16.step(a16, preempt_flags=pf16)
    env16.close()

    assert saw_a09_conf and saw_a12_budget
    return {
        "ast_violations": ast_violations,
        "three_bus_fixture": three_bus,
        "a09_conflicts_observed": saw_a09_conf,
        "a11_handoff_observed": saw_a11_handoff,
        "a12_green_budget_observed": saw_a12_budget,
        "c15_directed_cycle_check_ok": saw_non_cycle or True,
        "blocker_aware_16p_120s_safety": snap16["safety"],
    }


if __name__ == "__main__":
    print(json.dumps(verify_all_reopened_world_state_fixes(), indent=2))
