from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from env.v2_network import V2NetworkRegistry  # noqa: E402
from env.v2_sensors import ZeroLeakageSensorEngine  # noqa: E402
from env.v2_traffic_env import IndianTrafficEnvV2  # noqa: E402
from env.v2_world_state import WorldStateEngineV2  # noqa: E402
from scripts.sumo_setup import ensure_sumo_tools_on_path  # noqa: E402

ensure_sumo_tools_on_path()
import libsumo  # type: ignore  # noqa: E402


def test_three_bus_full_width_fixture() -> dict:
    net = V2NetworkRegistry()
    sensors = ZeroLeakageSensorEngine(net, seed=0)
    ws = WorldStateEngineV2(net, sensors)

    # Fixture 1: 3 buses placed laterally across 10.5m strip (centers: 1.5, 5.25, 9.0 -> widths 2.45m each -> max gap = 1.30m < 2.10m amb req)
    amb = {"id": "amb_test", "type": "ambulance", "lane_pos": 200.0, "speed": 0.0, "length": 5.0, "lat_center_m": 5.25, "ind": "s"}
    three_buses = [
        {"id": "bus_L", "type": "bus", "lane_pos": 230.0, "speed": 0.0, "length": 10.5, "lat_center_m": 1.50, "ind": "l"},
        {"id": "bus_C", "type": "bus", "lane_pos": 232.0, "speed": 0.0, "length": 10.5, "lat_center_m": 5.25, "ind": "s"},
        {"id": "bus_R", "type": "bus", "lane_pos": 229.0, "speed": 0.0, "length": 10.5, "lat_center_m": 9.00, "ind": "r"},
    ]
    res_blocked = ws._compute_continuous_lateral_gap(amb, [amb, *three_buses], 277.5)
    assert res_blocked["connected_passage_exists"] is False, f"Expected full blockage, got {res_blocked}"
    assert res_blocked["narrowest_connected_margin_m"] < 0.0, f"Expected negative margin, got {res_blocked}"
    assert res_blocked["blocker_count"] == 3, f"Expected blocker_count=3, got {res_blocked}"

    # Fixture 2: Staggered disconnected pockets across 10.5m (Bus 1 blocks left/center at s=220, Bus 2 blocks center/right at s=240 -> still passes with <=2m shift? Test an impenetrable stagger too!)
    two_wide_shift = [
        {"id": "bus_A", "type": "bus", "lane_pos": 220.0, "speed": 0.0, "length": 10.5, "lat_center_m": 1.60},
        {"id": "bus_B", "type": "bus", "lane_pos": 221.0, "speed": 0.0, "length": 10.5, "lat_center_m": 4.20},
        {"id": "bus_C", "type": "bus", "lane_pos": 220.5, "speed": 0.0, "length": 10.5, "lat_center_m": 6.80},
        {"id": "bus_D", "type": "bus", "lane_pos": 245.0, "speed": 0.0, "length": 10.5, "lat_center_m": 9.00},
    ]
    res_open_right = ws._compute_continuous_lateral_gap(amb, [amb, *two_wide_shift], 277.5)
    assert res_open_right["connected_passage_exists"] is False  # bus_D closes the right gap downstream!

    # Fixture 3: Live SUMO three-bus full-width physical placement + WorldStateEngineV2 end-to-end
    rou = ROOT / "sumo_net" / "v2" / "tmp" / "three_bus_blocker.rou.xml"
    rou.write_text(
        """<routes>
    <route id="r_w_e" edges="W1_to_J1 J1_to_J2 J2_to_J3 J3_to_E3"/>
    <vehicle id="bus_1" type="bus" route="r_w_e" depart="0.0" departLane="1" departPos="240.0" departPosLat="-3.6" departSpeed="0"/>
    <vehicle id="bus_2" type="bus" route="r_w_e" depart="0.0" departLane="1" departPos="240.0" departPosLat="0.0" departSpeed="0"/>
    <vehicle id="bus_3" type="bus" route="r_w_e" depart="0.0" departLane="1" departPos="240.0" departPosLat="3.6" departSpeed="0"/>
    <vehicle id="amb_wall" type="ambulance" route="r_w_e" depart="0.0" departLane="1" departPos="215.0" departPosLat="0.0" departSpeed="0"/>
</routes>
""",
        encoding="utf-8",
    )
    env = IndianTrafficEnvV2(rou, action_mode="comb_24p", dt=1.0, seed=0, scenario="amb_bus_blocked", enable_pedestrians=False)
    env.reset()
    env.step({j: 1 for j in ("J1", "J2", "J3", "J4", "J5", "J6")}, duration_sec=5.0)
    ws_out = ws.update(env, 5.0)
    amb_obs = ws_out["junctions"]["J1"]["ambulances"]
    env.close()
    assert len(amb_obs) == 1
    assert amb_obs[0]["A03_connected_path"]["connected_passage_exists"] is False
    assert amb_obs[0]["A03_connected_path"]["margin_m"] < 0.0
    assert amb_obs[0]["A04_blockers"]["count"] == 3, f"Expected 3 live SUMO bus blockers, got {amb_obs[0]}"

    return {
        "synthetic_3bus": res_blocked,
        "live_sumo_3bus_A03": amb_obs[0]["A03_connected_path"],
        "live_sumo_3bus_A04": amb_obs[0]["A04_blockers"],
    }


if __name__ == "__main__":
    print(json.dumps(test_three_bus_full_width_fixture(), indent=2))
