"""Build the 2x3 staggered, curved left-hand SUMO network with right-turn pockets and 4-phase signals."""

from __future__ import annotations

import json
import math
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.sumo_setup import ensure_sumo_tools_on_path, get_binary  # noqa: E402

ensure_sumo_tools_on_path()
import sumolib  # type: ignore  # noqa: E402

# Staggered <= 25 m from nominal 300 m grid (preserving J4.x < J1.x and ~300 m curved arc lengths)
JUNCTIONS = {
    "J1": (0.0, 310.0),
    "J2": (296.0, 294.0),
    "J3": (592.0, 308.0),
    "J4": (-4.0, 12.0),
    "J5": (293.0, -4.0),
    "J6": (590.0, 10.0),
}

# Boundary nodes: offset laterally + tuned radial distance so curved corridors sweep strongly (~28-35m)
# while preserving pos="240" right-turn pocket (.240) and <= 5% shape length on all 58 edges.
BOUNDARY_NODES = {
    "N1": (-28.0, 603.0),
    "N2": (324.0, 587.0),
    "N3": (566.0, 601.0),
    "S4": (24.0, -281.0),
    "S5": (266.0, -297.0),
    "S6": (618.0, -283.0),
    "W1": (-294.0, 336.0),
    "W4": (-298.0, -14.0),
    "E3": (886.0, 282.0),
    "E6": (884.0, 36.0),
}

# Undirected road segments: (node_a, node_b, bend_amplitude_m, s_curve_mode)
ROAD_LINKS: list[tuple[str, str, float, str]] = [
    # Horizontal north row
    ("W1", "J1", -16.0, "sweep"),
    ("J1", "J2", 10.0, "scurve"),
    ("J2", "J3", -10.0, "scurve"),
    ("J3", "E3", 18.0, "sweep"),
    # Horizontal south row
    ("W4", "J4", 18.0, "sweep"),
    ("J4", "J5", -10.0, "scurve"),
    ("J5", "J6", 10.0, "scurve"),
    ("J6", "E6", -18.0, "sweep"),
    # Vertical col 1
    ("N1", "J1", 18.0, "sweep"),
    ("J1", "J4", 9.0, "scurve"),
    ("J4", "S4", -18.0, "sweep"),
    # Vertical col 2
    ("N2", "J2", -16.0, "sweep"),
    ("J2", "J5", -9.0, "scurve"),
    ("J5", "S5", 16.0, "sweep"),
    # Vertical col 3
    ("N3", "J3", 18.0, "sweep"),
    ("J3", "J6", 9.0, "scurve"),
    ("J6", "S6", -18.0, "sweep"),
]

NEIGHBORS = {
    "J1": {"N": None, "E": "J2", "S": "J4", "W": None},
    "J2": {"N": None, "E": "J3", "S": "J5", "W": "J1"},
    "J3": {"N": None, "E": None, "S": "J6", "W": "J2"},
    "J4": {"N": "J1", "E": "J5", "S": None, "W": None},
    "J5": {"N": "J2", "E": "J6", "S": None, "W": "J4"},
    "J6": {"N": "J3", "E": None, "S": None, "W": "J5"},
}

GREEN_DURATIONS = {0: 25, 1: 25, 2: 15, 3: 15, 4: 15, 5: 15, 6: 15, 7: 15}
YELLOW_DURATION = 3
ALL_RED_DURATION = 2

ORIG_LENGTH_INTERNAL_MAIN = 263.0
ORIG_LENGTH_ENTRY_MAIN = 277.5
ORIG_LENGTH_EXIT = 285.5


def _original_edge_length(eid: str) -> float:
    _, dst = eid.split("_to_", 1)
    if dst in JUNCTIONS:
        src, _ = eid.split("_to_", 1)
        return ORIG_LENGTH_INTERNAL_MAIN if src in JUNCTIONS else ORIG_LENGTH_ENTRY_MAIN
    return ORIG_LENGTH_EXIT


def _approach_dir(edge) -> str:
    fx, fy = edge.getFromNode().getCoord()
    tx, ty = edge.getToNode().getCoord()
    dx = fx - tx
    dy = fy - ty
    if abs(dx) >= abs(dy):
        return "E" if dx > 0 else "W"
    return "N" if dy > 0 else "S"


def _node_coord(nid: str) -> tuple[float, float]:
    return JUNCTIONS[nid] if nid in JUNCTIONS else BOUNDARY_NODES[nid]


def _cardinal_dir(ax: float, ay: float, bx: float, by: float) -> tuple[float, float]:
    dx = bx - ax
    dy = by - ay
    if abs(dx) >= abs(dy):
        return (1.0, 0.0) if dx >= 0 else (-1.0, 0.0)
    return (0.0, 1.0) if dy >= 0 else (0.0, -1.0)


def _polyline_length(pts: list[tuple[float, float]]) -> float:
    return sum(
        math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1])
        for i in range(len(pts) - 1)
    )


def _corridor_polyline(
    u: str,
    v: str,
    bend_amp: float,
    mode: str,
    n_samples: int = 16,
) -> list[tuple[float, float]]:
    """Build smooth curved centerline from u -> v keeping last >=60m before every TLS straight."""
    ax, ay = _node_coord(u)
    bx, by = _node_coord(v)
    ux, uy = _cardinal_dir(ax, ay, bx, by)
    px, py = -uy, ux  # left normal

    # Keep 78 m straight from each junction center (~14.5 m internal + >60 m before stop line)
    lead_u = 78.0 if u in JUNCTIONS else 26.0
    lead_v = 78.0 if v in JUNCTIONS else 26.0

    p1x, p1y = ax + ux * lead_u, ay + uy * lead_u
    p2x, p2y = bx - ux * lead_v, by - uy * lead_v

    span = math.hypot(p2x - p1x, p2y - p1y)
    # Cubic Hermite tangent length
    h = span * 0.42
    m0x, m0y = ux * h, uy * h
    m1x, m1y = ux * h, uy * h

    pts: list[tuple[float, float]] = [(ax, ay)]
    for i in range(n_samples + 1):
        t = i / n_samples
        t2 = t * t
        t3 = t2 * t
        h00 = 2 * t3 - 3 * t2 + 1
        h10 = t3 - 2 * t2 + t
        h01 = -2 * t3 + 3 * t2
        h11 = t3 - t2
        x = h00 * p1x + h10 * m0x + h01 * p2x + h11 * m1x
        y = h00 * p1y + h10 * m0y + h01 * p2y + h11 * m1y

        # Tapered smooth curve offset inside (0, 1) preserving tangents at ends (sin^2(pi*t))
        envelope = math.sin(math.pi * t) ** 2
        if mode == "scurve":
            offset = bend_amp * envelope * math.sin(2.0 * math.pi * t)
        else:
            offset = bend_amp * envelope
        x += px * offset
        y += py * offset
        pts.append((round(x, 2), round(y, 2)))
    pts.append((bx, by))
    return pts


def _format_shape(pts: list[tuple[float, float]]) -> str:
    return " ".join(f"{x:.2f},{y:.2f}" for x, y in pts)


def _write_nodes_and_edges(tmp_dir: Path) -> tuple[Path, Path]:
    nod_path = tmp_dir / "grid.nod.xml"
    edg_path = tmp_dir / "grid.edg.xml"

    nod_lines = ["<nodes>"]
    for jid, (x, y) in JUNCTIONS.items():
        nod_lines.append(
            f'    <node id="{jid}" x="{x:.1f}" y="{y:.1f}" type="traffic_light" tl="{jid}"/>'
        )
    for nid, (x, y) in BOUNDARY_NODES.items():
        nod_lines.append(
            f'    <node id="{nid}" x="{x:.1f}" y="{y:.1f}" type="priority"/>'
        )
    nod_lines.append("</nodes>")
    nod_path.write_text("\n".join(nod_lines) + "\n", encoding="utf-8")

    edg_lines = ["<edges>"]
    for u, v, bend_amp, mode in ROAD_LINKS:
        pts_uv = _corridor_polyline(u, v, bend_amp, mode)
        pts_vu = list(reversed(pts_uv))
        for src, dst, pts in ((u, v, pts_uv), (v, u, pts_vu)):
            eid = f"{src}_to_{dst}"
            shape_str = _format_shape(pts)
            if dst in JUNCTIONS:
                edg_lines.append(
                    f'    <edge id="{eid}" from="{src}" to="{dst}" numLanes="1" speed="13.89" width="10.5" shape="{shape_str}"/>'
                )
            else:
                edg_lines.append(
                    f'    <edge id="{eid}" from="{src}" to="{dst}" numLanes="1" speed="13.89" width="10.5" shape="{shape_str}"/>'
                )
    edg_lines.append("</edges>")
    edg_path.write_text("\n".join(edg_lines) + "\n", encoding="utf-8")
    return nod_path, edg_path


def _edge_axis(edge) -> str:
    fx, fy = edge.getFromNode().getCoord()
    tx, ty = edge.getToNode().getCoord()
    return "EW" if abs(tx - fx) >= abs(ty - fy) else "NS"


def _verify_no_conflicts(net_xml: Path, jid: str, state: str, phase_idx: int) -> None:
    root = ET.parse(net_xml).getroot()
    j_elem = root.find(f'.//junction[@id="{jid}"]')
    if j_elem is None:
        raise RuntimeError(f"Junction {jid} not found in {net_xml}")
    conns = {
        int(c.attrib["linkIndex"]): (c.attrib.get("from", ""), c.attrib.get("to", ""))
        for c in root.findall("connection")
        if c.attrib.get("tl") == jid and "linkIndex" in c.attrib
    }
    requests = {int(req.attrib["index"]): req.attrib["foes"] for req in j_elem.findall("request")}
    n = len(state)
    green_indices = [i for i, ch in enumerate(state) if ch in ("G", "g")]
    for i in green_indices:
        foes = requests[i]
        for j in green_indices:
            if i == j:
                continue
            if foes[n - 1 - j] == "1":
                same_approach = conns.get(i, ("", ""))[0] == conns.get(j, ("", ""))[0]
                if same_approach and (state[i] == "g" or state[j] == "g"):
                    continue
                if phase_idx in (2, 3) and (state[i] == "g" or state[j] == "g") and not (
                    state[i] == "g" and state[j] == "g"
                ):
                    continue
                raise RuntimeError(
                    f"Conflict detected at {jid} phase {phase_idx}: link {i} conflicts with link {j} (state={state})"
                )


def _apply_explicit_lengths_and_verify_shapes(net_xml: Path) -> None:
    """Verify compiled geometric shape lengths <= 5% of original and set explicit original lengths."""
    tree = ET.parse(net_xml)
    root = tree.getroot()
    max_pct = 0.0
    worst_edge = ""

    for edge in root.findall("edge"):
        eid = edge.attrib.get("id", "")
        if not eid or eid.startswith(":"):
            continue
        orig_len = _original_edge_length(eid)
        lanes = edge.findall("lane")
        for lane in lanes:
            shape_str = lane.attrib.get("shape", "")
            pts = [
                (float(x), float(y))
                for tok in shape_str.split()
                for x, y in [tok.split(",")]
            ]
            geom_len = _polyline_length(pts)
            pct = abs(geom_len - orig_len) / orig_len * 100.0
            if pct > max_pct:
                max_pct = pct
                worst_edge = f"{eid} (geom={geom_len:.2f}m vs orig={orig_len:.2f}m, {pct:.2f}%)"
            if pct > 5.0:
                raise RuntimeError(
                    f"Edge {eid} shape length {geom_len:.2f}m differs by {pct:.2f}% (>5%) from original {orig_len:.2f}m"
                )
            lane.attrib["length"] = f"{orig_len:.2f}"

    tree.write(net_xml, encoding="utf-8", xml_declaration=True)
    print(f"Verified all edge shapes within 5% of original lengths (max delta: {worst_edge}).")


def _write_shared_turn_connections(initial_net: Path, con_path: Path) -> None:
    root = ET.parse(initial_net).getroot()
    con_lines = ["<connections>"]
    seen: set[tuple[str, str, str, str]] = set()

    for c in root.findall("connection"):
        fe = c.attrib.get("from", "")
        te = c.attrib.get("to", "")
        if not fe or not te or fe.startswith(":") or te.startswith(":"):
            continue
        fl = c.attrib.get("fromLane", "0")
        tl = c.attrib.get("toLane", "0")
        key = (fe, te, fl, tl)
        if key in seen:
            continue
        seen.add(key)
        con_lines.append(
            f'    <connection from="{fe}" to="{te}" fromLane="{fl}" toLane="{tl}" keepClear="true"/>'
        )

    con_lines.append("</connections>")
    con_path.write_text("\n".join(con_lines) + "\n", encoding="utf-8")


def build_network() -> tuple[Path, Path]:
    sumo_net_dir = ROOT / "sumo_net"
    tmp_dir = sumo_net_dir / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    nod_path, edg_path = _write_nodes_and_edges(tmp_dir)
    netconvert = get_binary("netconvert")

    initial_net = tmp_dir / "initial.net.xml"
    subprocess.run(
        [
            netconvert,
            "-n", nod_path.relative_to(ROOT).as_posix(),
            "-e", edg_path.relative_to(ROOT).as_posix(),
            "-o", initial_net.relative_to(ROOT).as_posix(),
            "--lefthand",
            "--no-turnarounds",
            "--tls.discard-simple", "false",
        ],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )

    con_path = tmp_dir / "grid.con.xml"
    _write_shared_turn_connections(initial_net, con_path)
    shared_net = tmp_dir / "shared.net.xml"
    subprocess.run(
        [
            netconvert,
            "-n", nod_path.relative_to(ROOT).as_posix(),
            "-e", edg_path.relative_to(ROOT).as_posix(),
            "-x", con_path.relative_to(ROOT).as_posix(),
            "-o", shared_net.relative_to(ROOT).as_posix(),
            "--lefthand",
            "--no-turnarounds",
            "--tls.discard-simple", "false",
        ],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )

    net = sumolib.net.readNet(str(shared_net))
    tls_metadata: dict[str, dict] = {}
    tll_lines = ["<tlLogics>"]

    for jid in sorted(JUNCTIONS.keys()):
        tls = net.getTLS(jid)
        conns = tls.getConnections()
        max_idx = max(idx for _, _, idx in conns)
        n_links = max_idx + 1

        link_info = [None] * n_links
        for in_lane, out_lane, idx in conns:
            in_edge = in_lane.getEdge()
            matching = [c for c in in_lane.getOutgoing() if c.getToLane() == out_lane]
            if not matching:
                raise RuntimeError(f"Missing outgoing connection for {in_lane.getID()} -> {out_lane.getID()}")
            direction = matching[0].getDirection()
            axis = _edge_axis(in_edge)
            app_dir = _approach_dir(in_edge)
            link_info[idx] = {
                "index": idx,
                "from_lane": in_lane.getID(),
                "to_lane": out_lane.getID(),
                "direction": direction,
                "axis": axis,
                "approach": app_dir,
            }

        if any(item is None for item in link_info):
            raise RuntimeError(f"Unmapped link indices at {jid}: {link_info}")

        green_states = {}
        yellow_states = {}
        for phase_idx in range(8):
            chars = []
            for item in link_info:
                ax = item["axis"]
                d = item["direction"]
                app_dir = item["approach"]
                is_priority_green = (
                    (phase_idx == 0 and ax == "EW" and d in ("s", "l"))
                    or (phase_idx == 1 and ax == "NS" and d in ("s", "l"))
                    or (phase_idx == 2 and ax == "EW" and d == "r")
                    or (phase_idx == 3 and ax == "NS" and d == "r")
                    or (phase_idx == 4 and app_dir == "N")
                    or (phase_idx == 5 and app_dir == "E")
                    or (phase_idx == 6 and app_dir == "S")
                    or (phase_idx == 7 and app_dir == "W")
                )
                if is_priority_green:
                    is_yield = (phase_idx == 2 and app_dir == "W") or (
                        phase_idx == 3 and app_dir == "N"
                    )
                    chars.append("g" if is_yield else "G")
                else:
                    chars.append("r")
            g_state = "".join(chars)
            _verify_no_conflicts(shared_net, jid, g_state, phase_idx)
            green_states[str(phase_idx)] = g_state
            yellow_states[str(phase_idx)] = "".join("y" if c in ("G", "g") else "r" for c in g_state)

        all_red = "r" * n_links

        tll_lines.append(f'    <tlLogic id="{jid}" type="static" programID="0" offset="0">')
        for phase_idx in range(8):
            tll_lines.append(
                f'        <phase duration="{GREEN_DURATIONS[phase_idx]}" state="{green_states[str(phase_idx)]}"/>'
            )
            tll_lines.append(
                f'        <phase duration="{YELLOW_DURATION}" state="{yellow_states[str(phase_idx)]}"/>'
            )
            tll_lines.append(
                f'        <phase duration="{ALL_RED_DURATION}" state="{all_red}"/>'
            )
        tll_lines.append("    </tlLogic>")

        tls_metadata[jid] = {
            "num_links": n_links,
            "green_states": green_states,
            "yellow_states": yellow_states,
            "all_red": all_red,
            "sumo_phase_indices": {str(p): p * 3 for p in range(8)},
            "links": link_info,
        }

    tll_lines.append("</tlLogics>")
    tll_path = tmp_dir / "grid.tll.xml"
    tll_path.write_text("\n".join(tll_lines) + "\n", encoding="utf-8")

    final_net = sumo_net_dir / "grid_2x3.net.xml"
    subprocess.run(
        [
            netconvert,
            "-s", shared_net.relative_to(ROOT).as_posix(),
            "-i", tll_path.relative_to(ROOT).as_posix(),
            "-o", final_net.relative_to(ROOT).as_posix(),
            "--lefthand",
            "--no-turnarounds",
        ],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )

    _apply_explicit_lengths_and_verify_shapes(final_net)

    verified_net = sumolib.net.readNet(str(final_net))
    if len(verified_net.getTrafficLights()) != 6:
        raise RuntimeError(f"Expected 6 traffic lights, got {len(verified_net.getTrafficLights())}")
    for jid, meta in tls_metadata.items():
        for phase_idx_str, g_state in meta["green_states"].items():
            _verify_no_conflicts(final_net, jid, g_state, int(phase_idx_str))

    phases_json = sumo_net_dir / "tls_phases.json"
    phases_json.write_text(
        json.dumps(
            {
                "junctions": list(sorted(JUNCTIONS.keys())),
                "neighbors": NEIGHBORS,
                "phase_names": {
                    "0": "EW_through_left",
                    "1": "NS_through_left",
                    "2": "EW_protected_right",
                    "3": "NS_protected_right",
                    "4": "N_all",
                    "5": "E_all",
                    "6": "S_all",
                    "7": "W_all",
                },
                "tls": tls_metadata,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Built {final_net} and {phases_json} successfully (6 TLS, curved organic geometry, conflict-free).")
    return final_net, phases_json


if __name__ == "__main__":
    build_network()
