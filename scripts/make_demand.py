"""Generate seeded, reproducible SUMO demand for train and test scenarios."""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.sumo_setup import ensure_sumo_tools_on_path

ensure_sumo_tools_on_path()
import sumolib

NET_PATH = ROOT / "sumo_net" / "grid_2x3.net.xml"
DEMAND_DIR = ROOT / "sumo_net" / "demand"

TRAIN_SEEDS = [0, 1, 2, 3, 4]
TEST_SEEDS = [100, 101, 102, 103, 104]
DURATION_SEC = 1800

SCENARIOS = (
    "cars_light",
    "mixed",
    "rush_asymmetric",
    "spillback_stress",
    "ambulance_frequent",
)

VTYPES = [
    {
        "id": "two_wheeler",
        "vClass": "motorcycle",
        "guiShape": "motorcycle",
        "length": "2.0",
        "width": "0.75",
        "accel": "2.8",
        "decel": "4.5",
        "minGap": "1.1",
        "maxSpeed": "13.89",
        "sigma": "0.2",
        "tau": "1.2",
        "laneChangeModel": "SL2015",
        "latAlignment": "arbitrary",
        "minGapLat": "0.55",
        "maxSpeedLat": "1.4",
        "lcSublane": "1.1",
        "lcSpeedGain": "1.8",
        "lcAssertive": "1.0",
        "lcPushy": "0.0",
        "lcSigma": "0.0",
        "lcCooperative": "1.0",
        "lcKeepRight": "0",
        "color": "0.2,0.8,0.9",
        "passengers": "1.2",
    },
    {
        "id": "auto_rickshaw",
        "vClass": "passenger",
        "guiShape": "passenger/hatchback",
        "length": "2.7",
        "width": "1.35",
        "accel": "1.8",
        "decel": "3.5",
        "minGap": "1.3",
        "maxSpeed": "11.11",
        "sigma": "0.2",
        "tau": "1.2",
        "laneChangeModel": "SL2015",
        "latAlignment": "arbitrary",
        "minGapLat": "0.60",
        "maxSpeedLat": "1.2",
        "lcSublane": "1.1",
        "lcSpeedGain": "1.4",
        "lcAssertive": "1.0",
        "lcPushy": "0.0",
        "lcSigma": "0.0",
        "lcCooperative": "1.0",
        "lcKeepRight": "0",
        "color": "1.0,0.85,0.0",
        "passengers": "2.5",
    },
    {
        "id": "car",
        "vClass": "passenger",
        "guiShape": "passenger",
        "length": "4.2",
        "width": "1.75",
        "accel": "2.4",
        "decel": "4.5",
        "minGap": "1.8",
        "maxSpeed": "13.89",
        "sigma": "0.2",
        "tau": "1.2",
        "laneChangeModel": "SL2015",
        "latAlignment": "arbitrary",
        "minGapLat": "0.65",
        "maxSpeedLat": "1.0",
        "lcSublane": "0.9",
        "lcSpeedGain": "1.2",
        "lcAssertive": "1.0",
        "lcPushy": "0.0",
        "lcSigma": "0.0",
        "lcCooperative": "1.0",
        "lcKeepRight": "0",
        "color": "0.2,0.5,0.95",
        "passengers": "2.0",
    },
    {
        "id": "bus",
        "vClass": "bus",
        "guiShape": "bus",
        "length": "10.5",
        "width": "2.45",
        "accel": "1.1",
        "decel": "3.0",
        "minGap": "2.6",
        "maxSpeed": "11.11",
        "sigma": "0.15",
        "tau": "1.4",
        "laneChangeModel": "SL2015",
        "latAlignment": "compact",
        "minGapLat": "0.90",
        "maxSpeedLat": "0.7",
        "lcSublane": "0.3",
        "lcAssertive": "1.0",
        "lcPushy": "0.0",
        "lcSigma": "0.0",
        "lcCooperative": "1.0",
        "lcKeepRight": "0",
        "color": "0.9,0.4,0.1",
        "passengers": "40",
    },
    {
        "id": "ambulance",
        "vClass": "emergency",
        "guiShape": "emergency",
        "length": "5.0",
        "width": "1.95",
        "accel": "2.8",
        "decel": "4.5",
        "minGap": "1.8",
        "maxSpeed": "16.67",
        "sigma": "0.2",
        "tau": "1.2",
        "laneChangeModel": "SL2015",
        "latAlignment": "arbitrary",
        "minGapLat": "0.60",
        "maxSpeedLat": "1.5",
        "lcSublane": "1.1",
        "lcSpeedGain": "2.0",
        "lcAssertive": "1.0",
        "lcPushy": "0.0",
        "lcSigma": "0.0",
        "lcCooperative": "1.0",
        "lcKeepRight": "0",
        "color": "1.0,0.1,0.1",
        "passengers": "1.0",
        "bluelight": "false",
    },
]

SCENARIO_SPECS = {
    "cars_light": {
        "veh_per_hour": 900,
        "weights": {
            "car": 0.80,
            "two_wheeler": 0.08,
            "auto_rickshaw": 0.05,
            "bus": 0.04,
            "ambulance": 0.03,
        },
        "asymmetric": False,
    },
    "mixed": {
        "veh_per_hour": 1800,
        "weights": {
            "two_wheeler": 0.44,
            "auto_rickshaw": 0.20,
            "car": 0.26,
            "bus": 0.08,
            "ambulance": 0.02,
        },
        "asymmetric": False,
    },
    "rush_asymmetric": {
        "veh_per_hour": 2400,
        "weights": {
            "two_wheeler": 0.44,
            "auto_rickshaw": 0.22,
            "car": 0.24,
            "bus": 0.08,
            "ambulance": 0.02,
        },
        "asymmetric": True,
    },
    "spillback_stress": {
        "veh_per_hour": 3000,
        "weights": {
            "two_wheeler": 0.42,
            "auto_rickshaw": 0.22,
            "car": 0.25,
            "bus": 0.09,
            "ambulance": 0.02,
        },
        "asymmetric": True,
    },
    "ambulance_frequent": {
        "veh_per_hour": 1950,
        "weights": {
            "two_wheeler": 0.40,
            "auto_rickshaw": 0.20,
            "car": 0.25,
            "bus": 0.07,
            "ambulance": 0.08,
        },
        "asymmetric": False,
    },
    "peak": {
        "veh_per_hour": 4100,
        "weights": {
            "two_wheeler": 0.48,
            "auto_rickshaw": 0.27,
            "car": 0.17,
            "bus": 0.06,
            "ambulance": 0.02,
        },
        "asymmetric": True,
    },
}

ENTRY_EDGES = [
    "W1_to_J1",
    "W4_to_J4",
    "E3_to_J3",
    "E6_to_J6",
    "N1_to_J1",
    "N2_to_J2",
    "N3_to_J3",
    "S4_to_J4",
    "S5_to_J5",
    "S6_to_J6",
]

EXIT_EDGES = [
    "J1_to_W1",
    "J4_to_W4",
    "J3_to_E3",
    "J6_to_E6",
    "J1_to_N1",
    "J2_to_N2",
    "J3_to_N3",
    "J4_to_S4",
    "J5_to_S5",
    "J6_to_S6",
]

LONG_CORRIDORS = [
    ("W1_to_J1", "J3_to_E3"),
    ("E3_to_J3", "J1_to_W1"),
    ("W4_to_J4", "J6_to_E6"),
    ("E6_to_J6", "J4_to_W4"),
    ("W1_to_J1", "J6_to_E6"),
    ("W4_to_J4", "J3_to_E3"),
    ("N1_to_J1", "J4_to_S4"),
    ("S4_to_J4", "J1_to_N1"),
    ("N2_to_J2", "J5_to_S5"),
    ("S5_to_J5", "J2_to_N2"),
    ("N3_to_J3", "J6_to_S6"),
    ("S6_to_J6", "J3_to_N3"),
]

RUSH_ENTRY_WEIGHTS = {
    "W1_to_J1": 2.8,
    "W4_to_J4": 2.4,
    "N1_to_J1": 1.8,
    "N2_to_J2": 2.2,
    "N3_to_J3": 1.6,
    "E3_to_J3": 0.8,
    "E6_to_J6": 0.8,
    "S4_to_J4": 0.7,
    "S5_to_J5": 0.7,
    "S6_to_J6": 0.7,
}


def _vtype_xml_lines() -> list[str]:
    lines: list[str] = []
    for vt in VTYPES:
        attrs = " ".join(
            f'{k}="{v}"'
            for k, v in vt.items()
            if k not in ("passengers", "bluelight")
        )
        lines.append(f"    <vType {attrs}>")
        lines.append(f'        <param key="passengers" value="{vt["passengers"]}"/>')
        if "bluelight" in vt:
            lines.append(
                f'        <param key="has.bluelight.device" value="{vt["bluelight"]}"/>'
            )
        lines.append("    </vType>")
    return lines


def _build_route_table(net) -> dict[tuple[str, str], list[str]]:
    table: dict[tuple[str, str], list[str]] = {}
    for src_id in ENTRY_EDGES:
        src_edge = net.getEdge(src_id)
        src_boundary = src_id.split("_to_")[0]
        for dst_id in EXIT_EDGES:
            dst_boundary = dst_id.split("_to_")[1]
            if src_boundary == dst_boundary:
                continue
            dst_edge = net.getEdge(dst_id)
            path, _ = net.getShortestPath(src_edge, dst_edge)
            if path and len(path) >= 2:
                table[(src_id, dst_id)] = [e.getID() for e in path]
    return table


def write_vtypes_file(out_path: Path) -> None:
    lines = ["<additional>"] + _vtype_xml_lines() + ["</additional>"]
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_sumocfg(out_path: Path, net_rel: str, route_rel: str, end_sec: int = DURATION_SEC) -> None:
    content = f"""<configuration>
    <input>
        <net-file value="{net_rel}"/>
        <route-files value="{route_rel}"/>
    </input>
    <time>
        <begin value="0"/>
        <end value="{end_sec}"/>
        <step-length value="1.0"/>
    </time>
    <processing>
        <lateral-resolution value="0.5"/>
        <time-to-teleport value="-1"/>
        <collision.action value="warn"/>
        <ignore-route-errors value="false"/>
    </processing>
    <report>
        <verbose value="false"/>
        <no-step-log value="true"/>
    </report>
</configuration>
"""
    out_path.write_text(content, encoding="utf-8")


def generate_route_file(
    scenario: str,
    seed: int,
    out_path: Path,
    route_table: dict[tuple[str, str], list[str]],
    duration_sec: int = DURATION_SEC,
) -> dict[str, int]:
    if scenario not in SCENARIO_SPECS:
        raise ValueError(f"Unknown scenario: {scenario}")

    spec = SCENARIO_SPECS[scenario]
    rng = random.Random(f"{scenario}:{seed}")
    rate_per_sec = spec["veh_per_hour"] / 3600.0

    depart_times: list[float] = []
    t = 0.5
    while t < duration_sec - 1.0:
        depart_times.append(round(t, 2))
        t += rng.expovariate(rate_per_sec)
        if depart_times and t <= depart_times[-1] + 0.05:
            t = depart_times[-1] + 0.05

    vtype_names = list(spec["weights"].keys())
    vtype_probs = list(spec["weights"].values())
    types_seq = rng.choices(vtype_names, weights=vtype_probs, k=len(depart_times))

    early_indices = [i for i, dt in enumerate(depart_times) if dt < 550.0]
    if len(early_indices) >= len(VTYPES):
        present_early = {types_seq[i] for i in early_indices}
        missing = [vt["id"] for vt in VTYPES if vt["id"] not in present_early]
        if missing:
            candidates = rng.sample(early_indices, k=len(missing))
            for idx, mtype in zip(candidates, missing):
                types_seq[idx] = mtype

    all_od_keys = list(route_table.keys())
    entry_weights_list = [
        RUSH_ENTRY_WEIGHTS[src] if spec["asymmetric"] else 1.0
        for (src, _) in all_od_keys
    ]

    counts = {vt["id"]: 0 for vt in VTYPES}
    lines = ["<routes>"] + _vtype_xml_lines()

    for idx, (dep, vtype) in enumerate(zip(depart_times, types_seq)):
        if vtype == "ambulance" and rng.random() < 0.75:
            src, dst = rng.choice(LONG_CORRIDORS)
        elif spec["asymmetric"]:
            src, dst = rng.choices(all_od_keys, weights=entry_weights_list, k=1)[0]
        else:
            src, dst = rng.choice(all_od_keys)

        edges = route_table[(src, dst)]
        counts[vtype] += 1
        vid = f"{scenario}_s{seed}_{vtype}_{idx}"
        edges_str = " ".join(edges)
        lines.append(
            f'    <vehicle id="{vid}" type="{vtype}" depart="{dep:.2f}" '
            f'departLane="best" departPosLat="random_free" departSpeed="desired">'
        )
        lines.append(f'        <route edges="{edges_str}"/>')
        lines.append("    </vehicle>")

    lines.append("</routes>")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return counts


def generate_all() -> Path:
    if not NET_PATH.exists():
        raise FileNotFoundError(
            f"Network file not found at {NET_PATH}. Run scripts/build_network.py first."
        )

    net = sumolib.net.readNet(str(NET_PATH))
    route_table = _build_route_table(net)

    vtypes_path = ROOT / "sumo_net" / "vtypes.add.xml"
    write_vtypes_file(vtypes_path)

    manifest = {
        "network": "sumo_net/grid_2x3.net.xml",
        "vtypes": "sumo_net/vtypes.add.xml",
        "duration_sec": DURATION_SEC,
        "scenarios": list(SCENARIOS),
        "train_seeds": TRAIN_SEEDS,
        "test_seeds": TEST_SEEDS,
        "files": {"train": {}, "test": {}},
    }

    for split_name, seeds in (("train", TRAIN_SEEDS), ("test", TEST_SEEDS)):
        for scenario in SCENARIOS:
            manifest["files"][split_name][scenario] = {}
            for seed in seeds:
                rel_path = f"sumo_net/demand/{split_name}/{scenario}_seed{seed}.rou.xml"
                out_path = ROOT / rel_path
                counts = generate_route_file(scenario, seed, out_path, route_table)
                manifest["files"][split_name][scenario][str(seed)] = {
                    "path": rel_path,
                    "counts": counts,
                    "total": sum(counts.values()),
                }

    write_sumocfg(
        ROOT / "sumo_net" / "grid_2x3.sumocfg",
        net_rel="grid_2x3.net.xml",
        route_rel="demand/train/mixed_seed0.rou.xml",
    )

    manifest_path = DEMAND_DIR / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    total_files = len(SCENARIOS) * (len(TRAIN_SEEDS) + len(TEST_SEEDS))
    print(f"Generated {total_files} demand files and {manifest_path}.")
    return manifest_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate SUMO train/test demand files.")
    parser.add_argument("--scenario", choices=tuple(SCENARIO_SPECS.keys()), help="Optional single scenario.")
    parser.add_argument("--seed", type=int, help="Optional single seed.")
    parser.add_argument("--out", type=Path, help="Optional output .rou.xml path.")
    args = parser.parse_args()

    if args.scenario and args.seed is not None and args.out:
        net = sumolib.net.readNet(str(NET_PATH))
        route_table = _build_route_table(net)
        counts = generate_route_file(args.scenario, args.seed, args.out, route_table)
        print(f"Generated {args.out}: {counts}")
    else:
        generate_all()


if __name__ == "__main__":
    main()
