"""Generate deterministic multi-ambulance stress & coordination scenarios (Phase 10)."""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.make_demand import _build_route_table, _vtype_xml_lines  # noqa: E402
from scripts.sumo_setup import ensure_sumo_tools_on_path  # noqa: E402

ensure_sumo_tools_on_path()
import sumolib  # type: ignore  # noqa: E402

NET_PATH = ROOT / "sumo_net" / "grid_2x3.net.xml"
OUT_DIR = ROOT / "sumo_net" / "demand" / "multi_amb"

MULTI_AMB_SCENARIOS: tuple[str, ...] = (
    "amb_compatible",
    "amb_conflicting",
    "amb_three_plus",
    "amb_spillback",
    "amb_bus_blocked",
    "amb_multi_junction",
)
MULTI_AMB_SEEDS: tuple[int, ...] = (0, 1, 2, 3, 4)


def _write_route_xml(
    out_path: Path,
    vehicles: list[tuple[str, str, float, list[str], str]],
) -> None:
    vehicles.sort(key=lambda item: (item[2], item[0]))
    lines = ["<routes>"] + _vtype_xml_lines()
    for vid, vtype, dep, edges, depart_lane in vehicles:
        e_str = " ".join(edges)
        lines.append(
            f'    <vehicle id="{vid}" type="{vtype}" depart="{dep:.2f}" '
            f'departLane="{depart_lane}" departPosLat="random_free" departSpeed="desired">'
        )
        lines.append(f'        <route edges="{e_str}"/>')
        lines.append("    </vehicle>")
    lines.append("</routes>")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _add_bg_traffic(
    rng: random.Random,
    route_table: dict[tuple[str, str], list[str]],
    rate_per_hour: float,
    duration_sec: int,
    prefix: str,
    weights: dict[str, float] | None = None,
) -> list[tuple[str, str, float, list[str], str]]:
    w_map = weights or {"two_wheeler": 0.42, "auto_rickshaw": 0.24, "car": 0.24, "bus": 0.10}
    vt_names = list(w_map.keys())
    vt_probs = list(w_map.values())
    od_keys = sorted(route_table.keys())
    rate_s = rate_per_hour / 3600.0
    out: list[tuple[str, str, float, list[str], str]] = []
    t = 0.5
    idx = 0
    while t < duration_sec - 2.0:
        vt = rng.choices(vt_names, weights=vt_probs, k=1)[0]
        od = rng.choice(od_keys)
        out.append((f"{prefix}_bg_{idx}", vt, round(t, 2), route_table[od], "best"))
        idx += 1
        t += max(0.1, rng.expovariate(rate_s))
    return out


def generate_multi_amb_scenario(
    scenario: str,
    seed: int,
    route_table: dict[tuple[str, str], list[str]],
    duration_sec: int = 300,
) -> Path:
    rng = random.Random(f"multi_amb:{scenario}:{seed}")
    vehs: list[tuple[str, str, float, list[str], str]] = []

    if scenario == "amb_compatible":
        # Two compatible EW through ambulances approaching J2 simultaneously (W->E and E->W)
        vehs.extend(_add_bg_traffic(rng, route_table, 1200, duration_sec, f"{scenario}_s{seed}"))
        for wave_i, t0 in enumerate((30.0, 95.0, 165.0)):
            vehs.append((f"amb_w_{seed}_{wave_i}", "ambulance", t0, route_table[("W1_to_J1", "J3_to_E3")], "best"))
            vehs.append((f"amb_e_{seed}_{wave_i}", "ambulance", t0 + 0.5, route_table[("E3_to_J3", "J1_to_W1")], "best"))

    elif scenario == "amb_conflicting":
        # Conflicting W->E through vs N->S through/left hitting J2 & J1 near-simultaneously
        vehs.extend(_add_bg_traffic(rng, route_table, 1400, duration_sec, f"{scenario}_s{seed}"))
        for wave_i, t0 in enumerate((30.0, 100.0, 175.0)):
            vehs.append((f"amb_ew_{seed}_{wave_i}", "ambulance", t0, route_table[("W1_to_J1", "J3_to_E3")], "best"))
            vehs.append((f"amb_ns_{seed}_{wave_i}", "ambulance", t0 + 1.0, route_table[("S5_to_J5", "J1_to_W1")], "best"))

    elif scenario == "amb_three_plus":
        # 3+ simultaneous ambulances converging on J2 from W, E, and N/S
        vehs.extend(_add_bg_traffic(rng, route_table, 1400, duration_sec, f"{scenario}_s{seed}"))
        for wave_i, t0 in enumerate((35.0, 120.0)):
            vehs.append((f"amb3_w_{seed}_{wave_i}", "ambulance", t0, route_table[("W1_to_J1", "J3_to_E3")], "best"))
            vehs.append((f"amb3_e_{seed}_{wave_i}", "ambulance", t0 + 0.4, route_table[("E3_to_J3", "J1_to_W1")], "best"))
            vehs.append((f"amb3_n_{seed}_{wave_i}", "ambulance", t0 + 0.8, route_table[("N2_to_J2", "J5_to_S5")], "best"))
            vehs.append((f"amb3_s_{seed}_{wave_i}", "ambulance", t0 + 1.2, route_table[("S5_to_J5", "J2_to_N2")], "best"))

    elif scenario == "amb_spillback":
        # Heavy congestion + spillback with ambulances on both EW and NS corridors
        vehs.extend(_add_bg_traffic(rng, route_table, 3200, duration_sec, f"{scenario}_s{seed}"))
        for wave_i, t0 in enumerate((50.0, 120.0, 190.0)):
            vehs.append((f"ambsp_ew_{seed}_{wave_i}", "ambulance", t0, route_table[("W1_to_J1", "J3_to_E3")], "best"))
            vehs.append((f"ambsp_ns_{seed}_{wave_i}", "ambulance", t0 + 5.0, route_table[("N2_to_J2", "J5_to_S5")], "best"))

    elif scenario == "amb_bus_blocked":
        # Heavy bus share + ambulance spawned right behind buses on the same approach lane
        vehs.extend(
            _add_bg_traffic(
                rng,
                route_table,
                1800,
                duration_sec,
                f"{scenario}_s{seed}",
                weights={"two_wheeler": 0.25, "auto_rickshaw": 0.15, "car": 0.20, "bus": 0.40},
            )
        )
        for wave_i, t0 in enumerate((30.0, 100.0, 175.0)):
            vehs.append((f"busblk_{seed}_{wave_i}", "bus", t0, route_table[("W1_to_J1", "J3_to_E3")], "0"))
            vehs.append((f"ambblk_{seed}_{wave_i}", "ambulance", t0 + 1.5, route_table[("W1_to_J1", "J3_to_E3")], "0"))
            vehs.append((f"ambfree_{seed}_{wave_i}", "ambulance", t0 + 3.0, route_table[("N2_to_J2", "J5_to_S5")], "best"))

    elif scenario == "amb_multi_junction":
        # Simultaneous ambulances crossing J1, J2, J4, J5, J6 on distinct corridors
        vehs.extend(_add_bg_traffic(rng, route_table, 2000, duration_sec, f"{scenario}_s{seed}"))
        corridors = [
            ("W1_to_J1", "J3_to_E3"),
            ("E6_to_J6", "J4_to_W4"),
            ("N1_to_J1", "J4_to_S4"),
            ("S5_to_J5", "J2_to_N2"),
            ("N3_to_J3", "J6_to_S6"),
        ]
        for wave_i, t0 in enumerate((35.0, 115.0, 195.0)):
            for c_i, (src, dst) in enumerate(corridors):
                vehs.append(
                    (f"ambmj_{seed}_{wave_i}_{c_i}", "ambulance", t0 + c_i * 0.6, route_table[(src, dst)], "best")
                )
    else:
        raise ValueError(f"Unknown multi-amb scenario: {scenario}")

    out_path = OUT_DIR / f"{scenario}_seed{seed}.rou.xml"
    _write_route_xml(out_path, vehs)
    return out_path


def generate_all() -> Path:
    net = sumolib.net.readNet(str(NET_PATH))
    route_table = _build_route_table(net)
    manifest: dict = {
        "network": "sumo_net/grid_2x3.net.xml",
        "duration_sec": 300,
        "scenarios": list(MULTI_AMB_SCENARIOS),
        "seeds": list(MULTI_AMB_SEEDS),
        "files": {},
    }
    for sc in MULTI_AMB_SCENARIOS:
        manifest["files"][sc] = {}
        for sd in MULTI_AMB_SEEDS:
            p = generate_multi_amb_scenario(sc, sd, route_table)
            manifest["files"][sc][str(sd)] = p.relative_to(ROOT).as_posix()
    manifest_path = OUT_DIR / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Generated {len(MULTI_AMB_SCENARIOS) * len(MULTI_AMB_SEEDS)} multi-ambulance demand files -> {manifest_path}")
    return manifest_path


if __name__ == "__main__":
    generate_all()
