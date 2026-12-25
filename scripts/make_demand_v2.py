from __future__ import annotations

import hashlib
import json
import random
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.make_demand import ENTRY_EDGES, EXIT_EDGES, LONG_CORRIDORS, RUSH_ENTRY_WEIGHTS  # noqa: E402
from scripts.sumo_setup import ensure_sumo_tools_on_path  # noqa: E402

ensure_sumo_tools_on_path()
import sumolib  # type: ignore  # noqa: E402

V2_NET_XML = ROOT / "sumo_net" / "v2" / "grid_2x3_v2.net.xml"
DEMAND_V2_DIR = ROOT / "sumo_net" / "v2" / "demand_v2"
MANIFEST_V2_PATH = DEMAND_V2_DIR / "manifest_v2.json"

SCENARIO_SPECS_V2: dict[str, dict[str, Any]] = {
    "cars_light": {
        "veh_per_hour": 900,
        "weights": {"two_wheeler": 0.25, "auto_rickshaw": 0.15, "car": 0.50, "bus": 0.08, "ambulance": 0.02},
        "ped_rate_hz": 0.15,
        "condition": "clear_light",
        "split_role": "train",
        "seed_range": [0, 9],
    },
    "mixed": {
        "veh_per_hour": 2400,
        "weights": {"two_wheeler": 0.44, "auto_rickshaw": 0.26, "car": 0.20, "bus": 0.08, "ambulance": 0.02},
        "ped_rate_hz": 0.18,
        "condition": "clear_mixed",
        "split_role": "train",
        "seed_range": [0, 9],
    },
    "rush_asymmetric": {
        "veh_per_hour": 3200,
        "weights": {"two_wheeler": 0.46, "auto_rickshaw": 0.26, "car": 0.19, "bus": 0.07, "ambulance": 0.02},
        "ped_rate_hz": 0.28,
        "condition": "asymmetric_commute",
        "asymmetric": True,
        "split_role": "train",
        "seed_range": [0, 9],
    },
    "spillback_stress": {
        "veh_per_hour": 4200,
        "weights": {"two_wheeler": 0.42, "auto_rickshaw": 0.26, "car": 0.21, "bus": 0.09, "ambulance": 0.02},
        "ped_rate_hz": 0.22,
        "condition": "spillback_waves",
        "waves": True,
        "split_role": "train",
        "seed_range": [0, 9],
    },
    "ambulance_frequent": {
        "veh_per_hour": 2600,
        "weights": {"two_wheeler": 0.40, "auto_rickshaw": 0.22, "car": 0.23, "bus": 0.07, "ambulance": 0.08},
        "ped_rate_hz": 0.18,
        "condition": "frequent_emergency",
        "split_role": "train",
        "seed_range": [0, 9],
    },
    "peak": {
        "veh_per_hour": 3800,
        "weights": {"two_wheeler": 0.47, "auto_rickshaw": 0.26, "car": 0.18, "bus": 0.07, "ambulance": 0.02},
        "ped_rate_hz": 0.30,
        "condition": "evening_peak",
        "asymmetric": True,
        "split_role": "train",
        "seed_range": [0, 9],
    },
    "bus_stop": {
        "veh_per_hour": 2500,
        "weights": {"two_wheeler": 0.36, "auto_rickshaw": 0.22, "car": 0.19, "bus": 0.21, "ambulance": 0.02},
        "ped_rate_hz": 0.32,
        "condition": "heavy_bus_friction",
        "split_role": "train",
        "seed_range": [0, 9],
    },
    "surge": {
        "veh_per_hour": 3900,
        "weights": {"two_wheeler": 0.45, "auto_rickshaw": 0.25, "car": 0.20, "bus": 0.08, "ambulance": 0.02},
        "ped_rate_hz": 0.25,
        "condition": "periodic_platoon_surge",
        "waves": True,
        "split_role": "val",
        "seed_range": [10, 14],
    },
    "motorcycles": {
        "veh_per_hour": 3100,
        "weights": {"two_wheeler": 0.72, "auto_rickshaw": 0.16, "car": 0.08, "bus": 0.02, "ambulance": 0.02},
        "ped_rate_hz": 0.20,
        "condition": "two_wheeler_swarm",
        "split_role": "train",
        "seed_range": [0, 9],
    },
    "rain": {
        "veh_per_hour": 2800,
        "weights": {"two_wheeler": 0.32, "auto_rickshaw": 0.28, "car": 0.29, "bus": 0.09, "ambulance": 0.02},
        "ped_rate_hz": 0.14,
        "condition": "wet_monsoon_reduced_grip",
        "speed_factor": 0.78,
        "split_role": "val",
        "seed_range": [10, 14],
    },
    "amb_multi_junction": {
        "veh_per_hour": 2800,
        "weights": {"two_wheeler": 0.42, "auto_rickshaw": 0.24, "car": 0.22, "bus": 0.08, "ambulance": 0.04},
        "ped_rate_hz": 0.20,
        "condition": "multi_junction_ambulance_platoon",
        "scripted_amb": "multi_junction",
        "split_role": "val",
        "seed_range": [10, 14],
    },
    "amb_conflicting": {
        "veh_per_hour": 3000,
        "weights": {"two_wheeler": 0.40, "auto_rickshaw": 0.25, "car": 0.22, "bus": 0.09, "ambulance": 0.04},
        "ped_rate_hz": 0.22,
        "condition": "orthogonal_conflicting_ambulances",
        "scripted_amb": "conflicting",
        "split_role": "test_held_out",
        "seed_range": [15, 24],
    },
    "amb_compatible": {
        "veh_per_hour": 2800,
        "weights": {"two_wheeler": 0.42, "auto_rickshaw": 0.24, "car": 0.23, "bus": 0.07, "ambulance": 0.04},
        "ped_rate_hz": 0.18,
        "condition": "same_axis_compatible_ambulances",
        "scripted_amb": "compatible",
        "split_role": "train",
        "seed_range": [0, 9],
    },
    "amb_three_plus": {
        "veh_per_hour": 3100,
        "weights": {"two_wheeler": 0.41, "auto_rickshaw": 0.24, "car": 0.21, "bus": 0.08, "ambulance": 0.06},
        "ped_rate_hz": 0.22,
        "condition": "three_plus_simultaneous_ambulances",
        "scripted_amb": "three_plus",
        "split_role": "test_held_out",
        "seed_range": [15, 24],
    },
    "amb_spillback": {
        "veh_per_hour": 4000,
        "weights": {"two_wheeler": 0.42, "auto_rickshaw": 0.25, "car": 0.20, "bus": 0.09, "ambulance": 0.04},
        "ped_rate_hz": 0.20,
        "condition": "ambulance_under_spillback",
        "scripted_amb": "multi_junction",
        "waves": True,
        "split_role": "test_held_out",
        "seed_range": [15, 24],
    },
    "amb_bus_blocked": {
        "veh_per_hour": 3200,
        "weights": {"two_wheeler": 0.36, "auto_rickshaw": 0.22, "car": 0.20, "bus": 0.18, "ambulance": 0.04},
        "ped_rate_hz": 0.22,
        "condition": "ambulance_behind_turning_buses",
        "scripted_amb": "bus_blocked",
        "split_role": "test_held_out",
        "seed_range": [15, 24],
    },
    "ped_school": {
        "veh_per_hour": 2200,
        "weights": {"two_wheeler": 0.38, "auto_rickshaw": 0.26, "car": 0.22, "bus": 0.12, "ambulance": 0.02},
        "ped_rate_hz": 0.70,
        "condition": "school_zone_crossing_bursts",
        "split_role": "train",
        "seed_range": [0, 9],
    },
    "ped_station": {
        "veh_per_hour": 2900,
        "weights": {"two_wheeler": 0.40, "auto_rickshaw": 0.28, "car": 0.18, "bus": 0.12, "ambulance": 0.02},
        "ped_rate_hz": 0.85,
        "condition": "transit_station_ped_surge",
        "split_role": "val",
        "seed_range": [10, 14],
    },
    "ped_market": {
        "veh_per_hour": 2700,
        "weights": {"two_wheeler": 0.44, "auto_rickshaw": 0.30, "car": 0.14, "bus": 0.10, "ambulance": 0.02},
        "ped_rate_hz": 0.80,
        "condition": "market_side_friction_crossings",
        "split_role": "test_held_out",
        "seed_range": [15, 24],
    },
    "ped_random": {
        "veh_per_hour": 2400,
        "weights": {"two_wheeler": 0.42, "auto_rickshaw": 0.25, "car": 0.22, "bus": 0.09, "ambulance": 0.02},
        "ped_rate_hz": 0.45,
        "condition": "random_pedestrian_arrivals",
        "split_role": "train",
        "seed_range": [0, 9],
    },
}


def _build_route_table_v2(net: sumolib.net.Net) -> dict[tuple[str, str], list[str]]:
    table: dict[tuple[str, str], list[str]] = {}
    for src in ENTRY_EDGES:
        se = net.getEdge(src)
        for dst in EXIT_EDGES:
            de = net.getEdge(dst)
            if src.split("_to_")[0] == dst.split("_to_")[-1]:
                continue
            path, _ = net.getShortestPath(se, de, vClass="passenger")
            if path:
                table[(src, dst)] = [e.getID() for e in path]
    return table


def generate_route_file_v2(
    scenario: str,
    seed: int,
    duration_s: int = 3600,
    out_path: Path | None = None,
    route_table: dict[tuple[str, str], list[str]] | None = None,
) -> Path:
    if scenario not in SCENARIO_SPECS_V2:
        raise KeyError(f"Unknown scenario {scenario}")
    spec = SCENARIO_SPECS_V2[scenario]
    if route_table is None:
        net = sumolib.net.readNet(str(V2_NET_XML))
        route_table = _build_route_table_v2(net)
    if out_path is None:
        out_path = DEMAND_V2_DIR / f"{scenario}_s{seed}_{duration_s}s.rou.xml"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    seed_bytes = hashlib.sha256(f"{scenario}:{seed}:{duration_s}".encode("utf-8")).digest()
    rng = random.Random(int.from_bytes(seed_bytes[:8], "big"))
    vtypes_order = list(spec["weights"].keys())
    vtype_w = [spec["weights"][vt] for vt in vtypes_order]
    pairs = list(route_table.keys())
    asymmetric = bool(spec.get("asymmetric", False))
    pair_weights = []
    for src, dst in pairs:
        w = RUSH_ENTRY_WEIGHTS.get(src, 1.0) if asymmetric else 1.0
        if (src, dst) in LONG_CORRIDORS:
            w *= 1.35
        pair_weights.append(w)

    events: list[tuple[float, str, str, list[str], str]] = []
    t = 0.2
    idx = 0
    base_rate = float(spec["veh_per_hour"]) / 3600.0
    waves = bool(spec.get("waves", False))
    while t < float(duration_s) - 2.0:
        wave_mult = 1.0
        if waves:
            cycle = t % 480.0
            wave_mult = 1.45 if cycle < 240.0 else 0.72
        dt_gap = rng.expovariate(max(0.05, base_rate * wave_mult))
        t += max(0.25, dt_gap)
        if t >= float(duration_s) - 1.0:
            break
        vt = rng.choices(vtypes_order, weights=vtype_w, k=1)[0]
        src, dst = rng.choices(pairs, weights=pair_weights, k=1)[0]
        edges = route_table[(src, dst)]
        idx += 1
        events.append((t, f"{scenario}_s{seed}_{vt}_{idx}", vt, edges, "0"))

    # Add repeating scripted emergency bursts every 360 s so longer horizons never run dry of test cases
    scripted = spec.get("scripted_amb")
    if scripted:
        for base_t in range(45, duration_s - 60, 360):
            if scripted == "multi_junction":
                corridors = [("W1_to_J1", "J3_to_E3"), ("N2_to_J2", "J5_to_S5")]
            elif scripted == "conflicting":
                corridors = [("W1_to_J1", "J3_to_E3"), ("N1_to_J1", "J4_to_S4")]
            elif scripted == "compatible":
                corridors = [("W1_to_J1", "J3_to_E3"), ("E6_to_J6", "J4_to_W4")]
            elif scripted == "three_plus":
                corridors = [("W1_to_J1", "J3_to_E3"), ("N2_to_J2", "J5_to_S5"), ("S6_to_J6", "J3_to_N3")]
            else:  # bus_blocked
                corridors = [("N1_to_J1", "J4_to_S4")]
                # Pre-insert two buses ahead of ambulance
                for bi in range(2):
                    idx += 1
                    edges = route_table[("N1_to_J1", "J1_to_W1")] if ("N1_to_J1", "J1_to_W1") in route_table else route_table[("N1_to_J1", "J4_to_S4")]
                    events.append((float(base_t + bi * 2), f"{scenario}_s{seed}_blk_bus_{base_t}_{bi}", "bus", edges, "0"))
            for ci, (src, dst) in enumerate(corridors):
                if (src, dst) in route_table:
                    idx += 1
                    events.append((float(base_t + 6 + ci * 2), f"{scenario}_s{seed}_amb_script_{base_t}_{ci}", "ambulance", route_table[(src, dst)], "max"))

    events.sort(key=lambda item: item[0])
    speed_fac = float(spec.get("speed_factor", 1.0))

    lines = ["<routes>"]
    route_cache: dict[tuple[str, ...], str] = {}
    rid_seq = 0
    for _, _, _, edges, _ in events:
        key = tuple(edges)
        if key not in route_cache:
            rid_seq += 1
            rid = f"rv2_{rid_seq}"
            route_cache[key] = rid
            lines.append(f'    <route id="{rid}" edges="{" ".join(edges)}"/>')
    for dep_t, vid, vt, edges, dep_spd in events:
        rid = route_cache[tuple(edges)]
        spd_attr = f' departSpeed="{dep_spd}"' if speed_fac >= 0.95 else f' departSpeed="{8.5 * speed_fac:.2f}"'
        lines.append(
            f'    <vehicle id="{vid}" type="{vt}" route="{rid}" depart="{dep_t:.2f}" departLane="1" departPos="base" departPosLat="random"{spd_attr}/>'
        )
    lines.append("</routes>")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def build_all_v2_demands(canonical_horizon_s: int = 3600) -> Path:
    DEMAND_V2_DIR.mkdir(parents=True, exist_ok=True)
    net = sumolib.net.readNet(str(V2_NET_XML))
    route_table = _build_route_table_v2(net)
    assert len(route_table) >= 60, f"Unexpected route count {len(route_table)}"

    manifest_scenarios: dict[str, dict[str, Any]] = {}
    for scen_name, spec in SCENARIO_SPECS_V2.items():
        s_lo, s_hi = spec["seed_range"]
        rep_seed = s_lo
        rou_path = generate_route_file_v2(
            scen_name,
            seed=rep_seed,
            duration_s=canonical_horizon_s,
            route_table=route_table,
        )
        # Verify continuous inflow through 3600s
        txt = rou_path.read_text(encoding="utf-8")
        last_lines = [ln for ln in txt.splitlines() if 'depart="' in ln]
        last_dep = float(last_lines[-1].split('depart="')[1].split('"')[0])
        assert last_dep >= canonical_horizon_s - 60.0, f"{scen_name} dried out early at {last_dep}s"
        manifest_scenarios[scen_name] = {
            "scenario_id": scen_name,
            "split_role": spec["split_role"],
            "seed_range": spec["seed_range"],
            "canonical_route_file": str(rou_path.relative_to(ROOT)).replace("\\", "/"),
            "duration_s": canonical_horizon_s,
            "supported_horizons_s": [900, 1800, 2700, 3600],
            "veh_per_hour": spec["veh_per_hour"],
            "vehicle_mix": spec["weights"],
            "pedestrian_mix": {"arrival_rate_hz": spec["ped_rate_hz"], "speed_range_mps": [1.15, 1.55]},
            "condition": spec["condition"],
            "last_departure_s": round(last_dep, 2),
            "vehicle_count_3600s": len(last_lines),
        }

    manifest = {
        "schema_version": "v2_20scenarios",
        "network_file": "sumo_net/v2/grid_2x3_v2.net.xml",
        "scenario_count": len(manifest_scenarios),
        "scenarios": manifest_scenarios,
    }
    MANIFEST_V2_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({"manifest": str(MANIFEST_V2_PATH), "scenario_count": len(manifest_scenarios)}, indent=2))
    return MANIFEST_V2_PATH


if __name__ == "__main__":
    build_all_v2_demands(3600)
