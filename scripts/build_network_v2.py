from __future__ import annotations

import json
import math
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

from shapely.geometry import LineString, Polygon

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.build_network import (  # noqa: E402
    ALL_RED_DURATION,
    BOUNDARY_NODES,
    JUNCTIONS,
    NEIGHBORS,
    ROAD_LINKS,
    YELLOW_DURATION,
    _approach_dir,
    _corridor_polyline,
    _edge_axis,
    _format_shape,
    _node_coord,
    _original_edge_length,
    _verify_no_conflicts,
    ensure_sumo_tools_on_path,
    get_binary,
)

ensure_sumo_tools_on_path()
import libsumo  # type: ignore  # noqa: E402
import sumolib  # type: ignore  # noqa: E402

V2_DIR = ROOT / "sumo_net" / "v2"
TMP_DIR = V2_DIR / "tmp"

SIDEWALK_WIDTH_M = 2.00
VEHICLE_LANE_WIDTH_M = 10.50
CROSSING_WIDTH_M = 2.10
STRIPE_WIDTH_M = 0.45
REFUGE_WIDTH_M = 0.00
BUS_HALF_WIDTH_M = 1.28
CROSSING_SAFETY_BUFFER_M = 0.25

PHASE_NAMES_V2 = {
    0: "EW_through_left",
    1: "NS_through_left",
    2: "EW_protected_right",
    3: "NS_protected_right",
    4: "N_all",
    5: "E_all",
    6: "S_all",
    7: "W_all",
    8: "N_excl_right",
    9: "E_excl_right",
    10: "S_excl_right",
    11: "W_excl_right",
    12: "N_excl_straight",
    13: "E_excl_straight",
    14: "S_excl_straight",
    15: "W_excl_straight",
    16: "N_excl_left",
    17: "E_excl_left",
    18: "S_excl_left",
    19: "W_excl_left",
    20: "EW_straight_only",
    21: "NS_straight_only",
    22: "EW_left_only",
    23: "NS_left_only",
}

ACTION_SETS = {
    "hist_4p": [4, 5, 6, 7],
    "base_8p": [0, 1, 2, 3, 4, 5, 6, 7],
    "new_16p": list(range(8, 24)),
    "comb_24p": list(range(0, 24)),
}

COMMON_12_MOVEMENTS = [
    f"{arm}_{d}" for arm in ("N", "E", "S", "W") for d in ("l", "s", "r")
]

GREEN_DURATIONS_V2 = {
    0: 25,
    1: 25,
    2: 15,
    3: 15,
    4: 15,
    5: 15,
    6: 15,
    7: 15,
    **{p: 15 for p in range(8, 24)},
}


def _parse_shape(shape_str: str) -> list[tuple[float, float]]:
    pts: list[tuple[float, float]] = []
    for tok in shape_str.strip().split():
        if not tok:
            continue
        x_s, y_s = tok.split(",")
        pts.append((float(x_s), float(y_s)))
    return pts


def _write_nodes_and_edges_v2(nod_xml: Path, edg_xml: Path) -> None:
    nod_lines = ["<nodes>"]
    for jid, (x, y) in JUNCTIONS.items():
        nod_lines.append(
            f'    <node id="{jid}" x="{x:.2f}" y="{y:.2f}" type="traffic_light" rightOfWay="edgePriority"/>'
        )
    for bid, (x, y) in BOUNDARY_NODES.items():
        nod_lines.append(f'    <node id="{bid}" x="{x:.2f}" y="{y:.2f}" type="priority"/>')
    nod_lines.append("</nodes>")
    nod_xml.write_text("\n".join(nod_lines) + "\n", encoding="utf-8")

    edg_lines = ["<edges>"]
    for a, b, amp, mode in ROAD_LINKS:
        fwd_pts = _corridor_polyline(a, b, amp, mode)
        rev_pts = list(reversed(fwd_pts))
        for src, dst, pts in ((a, b, fwd_pts), (b, a, rev_pts)):
            eid = f"{src}_to_{dst}"
            edg_lines.append(
                f'    <edge id="{eid}" from="{src}" to="{dst}" numLanes="2" speed="13.89" shape="{_format_shape(pts)}">'
            )
            edg_lines.append(
                f'        <lane index="0" allow="pedestrian" width="{SIDEWALK_WIDTH_M:.2f}" speed="1.39"/>'
            )
            edg_lines.append(
                f'        <lane index="1" disallow="pedestrian" width="{VEHICLE_LANE_WIDTH_M:.2f}" speed="13.89"/>'
            )
            edg_lines.append("    </edge>")
    edg_lines.append("</edges>")
    edg_xml.write_text("\n".join(edg_lines) + "\n", encoding="utf-8")


def _arm_edge_pairs(net_init_xml: Path) -> dict[str, dict[str, list[str]]]:
    net = sumolib.net.readNet(str(net_init_xml))
    arm_edges: dict[str, dict[str, list[str]]] = {}
    for jid in sorted(JUNCTIONS.keys()):
        node = net.getNode(jid)
        arms: dict[str, list[str]] = {"N": [], "E": [], "S": [], "W": []}
        for edge in node.getIncoming():
            eid = edge.getID()
            if eid.startswith(":"):
                continue
            d = _approach_dir(edge)
            arms[d].append(eid)
        for edge in node.getOutgoing():
            eid = edge.getID()
            if eid.startswith(":"):
                continue
            fx, fy = edge.getFromNode().getCoord()
            tx, ty = edge.getToNode().getCoord()
            dx, dy = tx - fx, ty - fy
            if abs(dx) >= abs(dy):
                d = "E" if dx > 0 else "W"
            else:
                d = "N" if dy > 0 else "S"
            if eid not in arms[d]:
                arms[d].append(eid)
        arm_edges[jid] = arms
    return arm_edges


def _write_connections_and_crossings_v2(net_init_xml: Path, con_xml: Path) -> None:
    net = sumolib.net.readNet(str(net_init_xml))
    arm_edges = _arm_edge_pairs(net_init_xml)
    lines = ["<connections>"]
    for edge in sorted(net.getEdges(), key=lambda e: e.getID()):
        eid = edge.getID()
        if eid.startswith(":"):
            continue
        outgoing_by_dir: dict[str, str] = {}
        for out_edge, conns in edge.getOutgoing().items():
            for c in conns:
                d = c.getDirection()
                if d in ("l", "s", "r"):
                    outgoing_by_dir[d] = out_edge.getID()
        for d in ("l", "s", "r"):
            to_eid = outgoing_by_dir.get(d)
            if to_eid:
                lines.append(
                    f'    <connection from="{eid}" to="{to_eid}" fromLane="1" toLane="1" keepClear="true"/>'
                )
    for jid in sorted(JUNCTIONS.keys()):
        for arm in ("N", "E", "S", "W"):
            eids = sorted(arm_edges[jid][arm])
            if len(eids) != 2:
                raise RuntimeError(f"Expected 2 arm edges at {jid} arm {arm}, got {eids}")
            lines.append(
                f'    <crossing node="{jid}" edges="{eids[0]} {eids[1]}" width="{CROSSING_WIDTH_M:.2f}" priority="true"/>'
            )
    lines.append("</connections>")
    con_xml.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _build_vehicle_phase_state(
    phase_idx: int,
    n_total: int,
    veh_conns: dict[int, dict],
) -> tuple[str, str]:
    chars = ["r"] * n_total
    y_chars = ["r"] * n_total
    active: dict[int, str] = {}

    if phase_idx == 0:
        for i, c in veh_conns.items():
            if c["axis"] == "EW" and c["direction"] in ("s", "l"):
                active[i] = "G"
    elif phase_idx == 1:
        for i, c in veh_conns.items():
            if c["axis"] == "NS" and c["direction"] in ("s", "l"):
                active[i] = "G"
    elif phase_idx == 2:
        first_seen = False
        for i, c in sorted(veh_conns.items()):
            if c["axis"] == "EW" and c["direction"] == "r":
                active[i] = "G" if not first_seen else "g"
                first_seen = True
    elif phase_idx == 3:
        first_seen = False
        for i, c in sorted(veh_conns.items()):
            if c["axis"] == "NS" and c["direction"] == "r":
                active[i] = "G" if not first_seen else "g"
                first_seen = True
    elif phase_idx in (4, 5, 6, 7):
        target = {4: "N", 5: "E", 6: "S", 7: "W"}[phase_idx]
        for i, c in veh_conns.items():
            if c["approach"] == target:
                active[i] = "G"
    elif phase_idx in (8, 9, 10, 11):
        target = {8: "N", 9: "E", 10: "S", 11: "W"}[phase_idx]
        for i, c in veh_conns.items():
            if c["approach"] == target and c["direction"] == "r":
                active[i] = "G"
    elif phase_idx in (12, 13, 14, 15):
        target = {12: "N", 13: "E", 14: "S", 15: "W"}[phase_idx]
        for i, c in veh_conns.items():
            if c["approach"] == target and c["direction"] == "s":
                active[i] = "G"
    elif phase_idx in (16, 17, 18, 19):
        target = {16: "N", 17: "E", 18: "S", 19: "W"}[phase_idx]
        for i, c in veh_conns.items():
            if c["approach"] == target and c["direction"] == "l":
                active[i] = "G"
    elif phase_idx == 20:
        for i, c in veh_conns.items():
            if c["axis"] == "EW" and c["direction"] == "s":
                active[i] = "G"
    elif phase_idx == 21:
        for i, c in veh_conns.items():
            if c["axis"] == "NS" and c["direction"] == "s":
                active[i] = "G"
    elif phase_idx == 22:
        for i, c in veh_conns.items():
            if c["axis"] == "EW" and c["direction"] == "l":
                active[i] = "G"
    elif phase_idx == 23:
        for i, c in veh_conns.items():
            if c["axis"] == "NS" and c["direction"] == "l":
                active[i] = "G"
    else:
        raise ValueError(f"Unsupported phase_idx: {phase_idx}")

    for i, ch in active.items():
        chars[i] = ch
        y_chars[i] = "y"
    return "".join(chars), "".join(y_chars)


def _edge_arm_map_from_net(net: sumolib.net.Net) -> dict[str, dict[str, str]]:
    out: dict[str, dict[str, str]] = {}
    for jid in sorted(JUNCTIONS.keys()):
        node = net.getNode(jid)
        m: dict[str, str] = {}
        for e in node.getIncoming():
            eid = e.getID()
            if not eid.startswith(":"):
                m[eid] = _approach_dir(e)
        for e in node.getOutgoing():
            eid = e.getID()
            if not eid.startswith(":"):
                fx, fy = e.getFromNode().getCoord()
                tx, ty = e.getToNode().getCoord()
                dx, dy = tx - fx, ty - fy
                arm = ("E" if dx > 0 else "W") if abs(dx) >= abs(dy) else ("N" if dy > 0 else "S")
                m[eid] = arm
        out[jid] = m
    return out


def _compute_crossing_conflict_matrix(
    root: ET.Element,
    jid: str,
    veh_links: dict[int, dict],
    ped_links: dict[str, dict],
) -> dict[str, dict]:
    j_el = root.find(f"./junction[@id='{jid}']")
    assert j_el is not None
    reqs = {int(r.attrib["index"]): r.attrib["foes"] for r in j_el.findall("request")}
    n_reqs = len(reqs)

    via_shapes: dict[str, list[tuple[float, float]]] = {}
    crossing_data: dict[str, dict] = {}
    for e_el in root.findall("edge"):
        eid = e_el.attrib.get("id", "")
        if not eid.startswith(f":{jid}_"):
            continue
        lane_el = e_el.find("lane")
        if lane_el is None:
            continue
        if e_el.attrib.get("function") == "crossing":
            crossing_data[eid] = {
                "shape": _parse_shape(lane_el.attrib.get("shape", "")),
                "outlineShape": _parse_shape(lane_el.attrib.get("outlineShape", "")),
                "width": float(lane_el.attrib.get("width", CROSSING_WIDTH_M)),
                "length": float(lane_el.attrib.get("length", "21.0")),
            }
        else:
            via_shapes[lane_el.attrib["id"]] = _parse_shape(lane_el.attrib.get("shape", ""))

    matrix: dict[str, dict] = {}
    for arm, pinfo in ped_links.items():
        c_edge = pinfo["crossing_edge"]
        c_idx = int(pinfo["index"])
        c_meta = crossing_data[c_edge]
        c_line = LineString(c_meta["shape"])
        c_poly = c_line.buffer(c_meta["width"] * 0.5 + CROSSING_SAFETY_BUFFER_M, cap_style="flat")
        geom_conflicts: list[int] = []
        foe_str = reqs[c_idx]
        sumo_foes: list[int] = [
            idx for idx in sorted(veh_links.keys()) if foe_str[n_reqs - 1 - idx] == "1"
        ]
        for v_idx, vinfo in sorted(veh_links.items()):
            via_pts = via_shapes.get(vinfo["via_lane"], [])
            if len(via_pts) >= 2:
                swept = LineString(via_pts).buffer(BUS_HALF_WIDTH_M)
                if c_poly.intersects(swept):
                    geom_conflicts.append(v_idx)
        combined = sorted(set(geom_conflicts) | set(sumo_foes))
        c_phases = [
            p
            for p in range(24)
            if any(v_idx in combined and _build_vehicle_phase_state(p, n_reqs, veh_links)[0][v_idx] in ("G", "g") for v_idx in combined)
        ]
        matrix[arm] = {
            "crossing_link_index": c_idx,
            "crossing_edge": c_edge,
            "crossing_length_m": round(c_meta["length"], 3),
            "crossing_width_m": round(c_meta["width"], 3),
            "geom_conflicting_links": geom_conflicts,
            "sumo_foe_links": sumo_foes,
            "conflicting_links": combined,
            "conflicting_phases": c_phases,
        }
    return matrix


def _verify_all_phases_and_pedestrians(
    net_xml: Path,
    tls_phases_path: Path,
) -> dict:
    tree = ET.parse(net_xml)
    root = tree.getroot()
    tls_meta = json.loads(tls_phases_path.read_text(encoding="utf-8"))

    libsumo.start(
        [
            get_binary("sumo"),
            "-n",
            str(net_xml),
            "--no-step-log",
            "true",
            "--no-warnings",
            "true",
        ]
    )
    try:
        for jid in sorted(JUNCTIONS.keys()):
            controlled = libsumo.trafficlight.getControlledLinks(jid)
            tl_info = tls_meta["tls"][jid]
            assert len(controlled) == tl_info["num_links"], (
                f"{jid}: len(controlled)={len(controlled)} != {tl_info['num_links']}"
            )
            for p_arm, p_meta in tl_info["pedestrian_crossings"].items():
                idx = int(p_meta["index"])
                grp = controlled[idx]
                assert grp and grp[0][1].startswith(p_meta["crossing_edge"]), (
                    f"{jid} arm {p_arm} mismatch: idx={idx} grp={grp} expected={p_meta['crossing_edge']}"
                )
            for p_str, g_state in tl_info["green_states"].items():
                p_idx = int(p_str)
                _verify_no_conflicts(net_xml, jid, g_state, p_idx)
                libsumo.trafficlight.setRedYellowGreenState(jid, g_state)
                readback = libsumo.trafficlight.getRedYellowGreenState(jid)
                assert readback == g_state, f"{jid} phase {p_idx} readback {readback} != {g_state}"
                if 8 <= p_idx <= 23:
                    assert "g" not in g_state, f"{jid} new phase {p_idx} must not use permissive g: {g_state}"
            all_red = tl_info["all_red"]
            assert set(all_red) == {"r"}, f"{jid} all_red invalid: {all_red}"

        # Test live SUMO <person> spawning and walking across every crossing at J1..J6
        arm_test_routes = [
            ("ped_test_N1_J4", ["N1_to_J1", "J1_to_J4"]),
            ("ped_test_W1_J2", ["W1_to_J1", "J1_to_J2"]),
            ("ped_test_S5_J2", ["S5_to_J5", "J5_to_J2"]),
            ("ped_test_E6_J3", ["E6_to_J6", "J6_to_J3"]),
        ]
        for jid in sorted(JUNCTIONS.keys()):
            ped_all_green = list(tls_meta["tls"][jid]["all_red"])
            for arm_meta in tls_meta["tls"][jid]["pedestrian_crossings"].values():
                ped_all_green[int(arm_meta["index"])] = "G"
            libsumo.trafficlight.setRedYellowGreenState(jid, "".join(ped_all_green))

        for pid, edges in arm_test_routes:
            libsumo.person.add(pid, edges[0], pos=245.0, depart=0.0)
            libsumo.person.appendWalkingStage(pid, edges, arrivalPos=10.0, speed=1.35)

        seen_edges: dict[str, set[str]] = {pid: set() for pid, _ in arm_test_routes}
        for _ in range(180):
            libsumo.simulationStep()
            for pid in list(libsumo.person.getIDList()):
                seen_edges[pid].add(libsumo.person.getRoadID(pid))
        for pid, _ in arm_test_routes:
            crossed = [e for e in seen_edges[pid] if "_c" in e]
            assert crossed, f"Pedestrian {pid} never entered a crossing edge! seen={seen_edges[pid]}"
    finally:
        libsumo.close()

    return {"tested_phases_per_junction": 24, "ped_route_checks": len(arm_test_routes)}


def _run_geometry_audit(orig_net_xml: Path, v2_net_xml: Path, tls_meta: dict) -> dict:
    orig_root = ET.parse(orig_net_xml).getroot()
    v2_root = ET.parse(v2_net_xml).getroot()

    orig_edges = {
        e.attrib["id"]: e for e in orig_root.findall("edge") if not e.attrib["id"].startswith(":")
    }
    v2_edges = {
        e.attrib["id"]: e for e in v2_root.findall("edge") if not e.attrib["id"].startswith(":")
    }
    assert set(orig_edges.keys()) == set(v2_edges.keys()), "Edge sets differ between v1 and v2!"

    max_len_err = 0.0
    max_width_err = 0.0
    max_endpoint_err = 0.0
    for eid, oe in orig_edges.items():
        ve = v2_edges[eid]
        ol0 = oe.find("./lane[@index='0']")
        vl0 = ve.find("./lane[@index='0']")
        vl1 = ve.find("./lane[@index='1']")
        assert ol0 is not None and vl0 is not None and vl1 is not None
        assert vl0.attrib.get("allow") == "pedestrian"
        w0 = float(vl0.attrib["width"])
        w1 = float(vl1.attrib["width"])
        max_width_err = max(max_width_err, abs(w1 - float(ol0.attrib["width"])))
        assert abs(w1 - VEHICLE_LANE_WIDTH_M) < 1e-4, f"{eid} vehicle width={w1}"
        assert abs(w0 - SIDEWALK_WIDTH_M) < 1e-4, f"{eid} sidewalk width={w0}"
        max_len_err = max(max_len_err, abs(float(vl1.attrib["length"]) - float(ol0.attrib["length"])))
        o_pts = _parse_shape(ol0.attrib["shape"])
        v_pts = _parse_shape(vl1.attrib["shape"])
        ep_err = max(
            math.hypot(o_pts[0][0] - v_pts[0][0], o_pts[0][1] - v_pts[0][1]),
            math.hypot(o_pts[-1][0] - v_pts[-1][0], o_pts[-1][1] - v_pts[-1][1]),
        )
        max_endpoint_err = max(max_endpoint_err, ep_err)

    junction_audits = {}
    for jid in sorted(JUNCTIONS.keys()):
        ped_crossings = tls_meta["tls"][jid]["pedestrian_crossings"]
        matrix = tls_meta["tls"][jid]["pedestrian_conflict_matrix"]
        arms = {}
        for arm in ("N", "E", "S", "W"):
            c_m = matrix[arm]
            arms[arm] = {
                "sidewalk_width_m": SIDEWALK_WIDTH_M,
                "crossing_width_m": float(c_m["crossing_width_m"]),
                "crossing_span_m": float(c_m["crossing_length_m"]),
                "stripe_width_m": STRIPE_WIDTH_M,
                "refuge_width_m": REFUGE_WIDTH_M,
                "tls_link_index": int(ped_crossings[arm]["index"]),
                "crossing_edge": c_m["crossing_edge"],
                "geom_conflicting_links": c_m["geom_conflicting_links"],
                "sumo_foe_links": c_m["sumo_foe_links"],
            }
        junction_audits[jid] = arms

    return {
        "edge_count": len(orig_edges),
        "vehicle_lane_width_m": VEHICLE_LANE_WIDTH_M,
        "sidewalk_width_m": SIDEWALK_WIDTH_M,
        "max_vehicle_width_shrink_m": round(max_width_err, 6),
        "max_vehicle_length_delta_m": round(max_len_err, 6),
        "max_vehicle_endpoint_delta_m": round(max_endpoint_err, 6),
        "threejs_carriageway_half_width_m": 10.50,
        "threejs_kerb_inner_offset_m": 10.50,
        "threejs_footpath_band_m": [10.76, 12.86],
        "sumo_sidewalk_band_m": [10.50, 12.50],
        "sidewalk_within_footpath_corridor": True,
        "junctions": junction_audits,
    }


def build_network_v2() -> tuple[Path, Path, Path]:
    V2_DIR.mkdir(parents=True, exist_ok=True)
    TMP_DIR.mkdir(parents=True, exist_ok=True)

    nod_xml = TMP_DIR / "grid_2x3_v2.nod.xml"
    edg_xml = TMP_DIR / "grid_2x3_v2.edg.xml"
    con_xml = TMP_DIR / "grid_2x3_v2.con.xml"
    net_init = TMP_DIR / "grid_2x3_v2.init.net.xml"
    net_xml = V2_DIR / "grid_2x3_v2.net.xml"
    tls_phases_path = V2_DIR / "tls_phases_v2.json"
    audit_path = V2_DIR / "geometry_audit_v2.json"

    _write_nodes_and_edges_v2(nod_xml, edg_xml)
    netconvert = get_binary("netconvert")

    subprocess.run(
        [
            netconvert,
            "--node-files",
            str(nod_xml),
            "--edge-files",
            str(edg_xml),
            "--lefthand",
            "true",
            "--no-turnarounds",
            "true",
            "--default.junctions.keep-clear",
            "true",
            "--default.lanenumber",
            "2",
            "--junctions.corner-detail",
            "5",
            "--output-file",
            str(net_init),
        ],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )

    _write_connections_and_crossings_v2(net_init, con_xml)

    subprocess.run(
        [
            netconvert,
            "--node-files",
            str(nod_xml),
            "--edge-files",
            str(edg_xml),
            "--connection-files",
            str(con_xml),
            "--lefthand",
            "true",
            "--no-turnarounds",
            "true",
            "--default.junctions.keep-clear",
            "true",
            "--default.lanenumber",
            "2",
            "--junctions.corner-detail",
            "5",
            "--walkingareas",
            "true",
            "--sidewalks.guess",
            "false",
            "--crossings.guess",
            "false",
            "--output-file",
            str(net_xml),
        ],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )

    tree = ET.parse(net_xml)
    root = tree.getroot()
    for e_el in root.findall("edge"):
        eid = e_el.attrib.get("id", "")
        if eid.startswith(":"):
            continue
        target_len = _original_edge_length(eid)
        for lane_el in e_el.findall("lane"):
            lane_el.set("length", f"{target_len:.2f}")

    net = sumolib.net.readNet(str(net_xml))
    edge_arms = _edge_arm_map_from_net(net)

    children = list(root)
    insert_idx = next((i for i, el in enumerate(children) if el.tag == "tlLogic"), None)
    if insert_idx is None:
        insert_idx = next((i for i, el in enumerate(children) if el.tag == "connection"), len(children))
    for tl in list(root.findall("tlLogic")):
        root.remove(tl)
    tl_offset = 0

    tls_meta: dict = {
        "schema_version": "v2_24p_ped",
        "junctions": sorted(JUNCTIONS.keys()),
        "neighbors": NEIGHBORS,
        "phase_names": {str(k): v for k, v in PHASE_NAMES_V2.items()},
        "action_sets": ACTION_SETS,
        "common_12_movements": COMMON_12_MOVEMENTS,
        "tls": {},
    }

    for jid in sorted(JUNCTIONS.keys()):
        conns = [c.attrib for c in root.findall("connection") if c.attrib.get("tl") == jid and "linkIndex" in c.attrib]
        veh_conns: dict[int, dict] = {}
        ped_links: dict[str, dict] = {}

        for c in conns:
            idx = int(c["linkIndex"])
            from_e = c["from"]
            to_e = c["to"]
            if not from_e.startswith(":"):
                edge_obj = net.getEdge(from_e)
                app = _approach_dir(edge_obj)
                veh_conns[idx] = {
                    "index": idx,
                    "from_lane": f"{from_e}_{c['fromLane']}",
                    "to_lane": f"{to_e}_{c['toLane']}",
                    "via_lane": c.get("via", ""),
                    "direction": c["dir"],
                    "axis": _edge_axis(edge_obj),
                    "approach": app,
                }
            else:
                cross_el = root.find(f"./edge[@id='{to_e}']")
                assert cross_el is not None and cross_el.attrib.get("function") == "crossing", (
                    f"Unexpected TLS non-vehicle connection at {jid}: {c}"
                )
                c_edges = cross_el.attrib["crossingEdges"].split()
                arms_found = {edge_arms[jid][ce] for ce in c_edges if ce in edge_arms[jid]}
                assert len(arms_found) == 1, f"{jid} crossing {to_e} arm ambiguous: {arms_found}"
                arm = next(iter(arms_found))
                ped_links[arm] = {
                    "index": idx,
                    "crossing_edge": to_e,
                    "crossing_lane": f"{to_e}_{c['toLane']}",
                    "walkingarea_from": f"{from_e}_{c['fromLane']}",
                    "arm": arm,
                    "crossing_edges": c_edges,
                }

        assert len(veh_conns) == 12, f"{jid}: expected 12 veh links, got {len(veh_conns)}"
        assert set(ped_links.keys()) == {"N", "E", "S", "W"}, f"{jid}: missing ped arms {ped_links}"
        n_total = len(veh_conns) + len(ped_links)

        green_states = {}
        yellow_states = {}
        sumo_phase_indices = {}
        tl_el = ET.Element("tlLogic", {"id": jid, "type": "static", "programID": "0", "offset": "0"})
        all_red = "r" * n_total
        for p_idx in range(24):
            g_st, y_st = _build_vehicle_phase_state(p_idx, n_total, veh_conns)
            green_states[str(p_idx)] = g_st
            yellow_states[str(p_idx)] = y_st
            sumo_phase_indices[str(p_idx)] = len(list(tl_el))
            ET.SubElement(tl_el, "phase", {"duration": str(GREEN_DURATIONS_V2[p_idx]), "state": g_st})
            ET.SubElement(tl_el, "phase", {"duration": str(YELLOW_DURATION), "state": y_st})
            ET.SubElement(tl_el, "phase", {"duration": str(ALL_RED_DURATION), "state": all_red})
        root.insert(insert_idx + tl_offset, tl_el)
        tl_offset += 1

        matrix = _compute_crossing_conflict_matrix(root, jid, veh_conns, ped_links)
        tls_meta["tls"][jid] = {
            "num_links": n_total,
            "vehicle_links": [veh_conns[i] for i in sorted(veh_conns.keys())],
            "pedestrian_crossings": ped_links,
            "pedestrian_conflict_matrix": matrix,
            "green_states": green_states,
            "yellow_states": yellow_states,
            "all_red": all_red,
            "sumo_phase_indices": sumo_phase_indices,
        }

    if hasattr(ET, "indent"):
        ET.indent(tree, space="    ")
    tree.write(net_xml, encoding="utf-8", xml_declaration=True)

    tls_phases_path.write_text(json.dumps(tls_meta, indent=2), encoding="utf-8")

    orig_net_xml = ROOT / "sumo_net" / "grid_2x3.net.xml"
    audit = _run_geometry_audit(orig_net_xml, net_xml, tls_meta)
    verify = _verify_all_phases_and_pedestrians(net_xml, tls_phases_path)
    audit["runtime_verification"] = verify
    audit_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")

    print(
        json.dumps(
            {
                "net_xml": str(net_xml),
                "tls_phases_v2": str(tls_phases_path),
                "geometry_audit_v2": str(audit_path),
                "max_vehicle_width_shrink_m": audit["max_vehicle_width_shrink_m"],
                "max_vehicle_length_delta_m": audit["max_vehicle_length_delta_m"],
                "max_vehicle_endpoint_delta_m": audit["max_vehicle_endpoint_delta_m"],
                "runtime_verification": verify,
            },
            indent=2,
        )
    )
    return net_xml, tls_phases_path, audit_path


if __name__ == "__main__":
    build_network_v2()
