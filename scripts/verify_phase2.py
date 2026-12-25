from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from env.v2_network import V2_NET_XML, V2NetworkRegistry, VTYPES_ADD_XML  # noqa: E402
from env.v2_sensors import ZeroLeakageSensorEngine, verify_zero_route_leakage_ast  # noqa: E402
from env.v2_traffic_env import IndianTrafficEnvV2  # noqa: E402
from scripts.make_demand_v2 import MANIFEST_V2_PATH, SCENARIO_SPECS_V2  # noqa: E402
from scripts.sumo_setup import ensure_sumo_tools_on_path, get_binary  # noqa: E402

ensure_sumo_tools_on_path()
import libsumo  # type: ignore  # noqa: E402


def verify_manifest_and_demands() -> dict:
    manifest = json.loads(MANIFEST_V2_PATH.read_text(encoding="utf-8"))
    assert manifest["scenario_count"] == 20
    assert set(manifest["scenarios"].keys()) == set(SCENARIO_SPECS_V2.keys())
    splits = {"train": 0, "val": 0, "test_held_out": 0}
    min_last_dep = 3600.0
    for sid, meta in manifest["scenarios"].items():
        splits[meta["split_role"]] += 1
        min_last_dep = min(min_last_dep, float(meta["last_departure_s"]))
        rpath = ROOT / meta["canonical_route_file"]
        assert rpath.exists(), f"Missing route file: {rpath}"
        assert meta["duration_s"] == 3600
        assert meta["last_departure_s"] >= 3540.0, f"{sid} ends early at {meta['last_departure_s']}"
    assert splits["test_held_out"] >= 4
    return {"scenario_count": 20, "splits": splits, "min_last_departure_s": min_last_dep}


def verify_route_permutation_invariance() -> dict:
    # Build two identical route files except downstream turns at J2 (2 junctions away from W1_to_J1 vehicles)
    net = V2NetworkRegistry(V2_NET_XML)
    sensors_a = ZeroLeakageSensorEngine(net, seed=99)
    sensors_b = ZeroLeakageSensorEngine(net, seed=99)

    tmp_dir = ROOT / "sumo_net" / "v2" / "tmp"
    r_a = tmp_dir / "leak_test_a.rou.xml"
    r_b = tmp_dir / "leak_test_b.rou.xml"
    for rpath, tail in (
        (r_a, "J2_to_N2"),
        (r_b, "J2_to_J5 J5_to_S5"),
    ):
        xml = f"""<routes>
    <route id="r1" edges="W1_to_J1 J1_to_J2 {tail}"/>
    <vehicle id="probe_far" type="car" route="r1" depart="0.0" departLane="1" departPos="155.0" departSpeed="0.0"/>
    <vehicle id="probe_near" type="car" route="r1" depart="0.0" departLane="1" departPos="245.0" departSpeed="0.0"/>
</routes>
"""
        rpath.write_text(xml, encoding="utf-8")

    snaps = {}
    for label, rp in (("A", r_a), ("B", r_b)):
        eng = sensors_a if label == "A" else sensors_b
        env = IndianTrafficEnvV2(rp, dt=1.0, seed=99, enable_pedestrians=False)
        env.reset()
        env.step({j: 7 for j in ("J1", "J2", "J3", "J4", "J5", "J6")}, duration_sec=5.0)
        vehs = env._latest_vehicles
        rd = eng.observe_all_approaches(vehs, env.sim_time)["J1"]["W"]
        snaps[label] = {
            "observed_counts_40m": dict(rd.observed_counts_40m),
            "zone_40_150_pcu": rd.zone_40_150_pcu,
            "estimated_turn_splits_40_150": dict(rd.estimated_turn_splits_40_150),
            "total_pcu_150m": rd.total_pcu_150m,
        }
        env.close()

    assert snaps["A"] == snaps["B"], f"Route leakage detected! A={snaps['A']} B={snaps['B']}"
    assert snaps["A"]["zone_40_150_pcu"] >= 0.0
    return {"permutation_invariance_passed": True, "sample_J1_W": snaps["A"]}


def main() -> None:
    ast_violations = verify_zero_route_leakage_ast(
        [
            ROOT / "env" / "v2_network.py",
            ROOT / "env" / "v2_pedestrians.py",
            ROOT / "env" / "v2_sensors.py",
            ROOT / "env" / "v2_traffic_env.py",
        ]
    )
    assert not ast_violations, f"AST route leakage found: {ast_violations}"
    man = verify_manifest_and_demands()
    perm = verify_route_permutation_invariance()
    print(
        json.dumps(
            {
                "ast_violations": ast_violations,
                "manifest_verification": man,
                "route_leakage_test": perm,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
