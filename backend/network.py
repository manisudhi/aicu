"""SUMO network geometry extraction via sumolib for GET /network."""

from __future__ import annotations

import json
import math
import sys
from functools import lru_cache
from typing import Any

from env.config import JUNCTIONS, NET_PATH, ROOT, TLS_PHASES_PATH

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.sumo_setup import ensure_sumo_tools_on_path  # noqa: E402

ensure_sumo_tools_on_path()
import sumolib  # type: ignore  # noqa: E402


def _unit_dir(p0: list[float], p1: list[float]) -> list[float]:
    dx = p1[0] - p0[0]
    dy = p1[1] - p0[1]
    norm = math.hypot(dx, dy)
    if norm < 1e-6:
        return [0.0, 0.0]
    return [round(dx / norm, 4), round(dy / norm, 4)]


@lru_cache(maxsize=1)
def get_network_payload() -> dict[str, Any]:
    """Read lane polylines, widths, junction polygons, TLS link indices, and bounds."""
    net = sumolib.net.readNet(str(NET_PATH))
    tls_meta = json.loads(TLS_PHASES_PATH.read_text(encoding="utf-8"))
    (min_x, min_y), (max_x, max_y) = net.getBBoxXY()

    junction_set = set(JUNCTIONS)
    lanes_out: list[dict[str, Any]] = []
    lane_shapes: dict[str, list[list[float]]] = {}
    lane_widths: dict[str, float] = {}

    for edge in net.getEdges():
        if edge.isSpecial():
            continue
        eid = edge.getID()
        from_node = edge.getFromNode().getID()
        to_node = edge.getToNode().getID()
        is_pocket = eid.endswith(".240")
        is_incoming_to_tls = to_node in junction_set

        for lane in edge.getLanes():
            lid = lane.getID()
            shape = [[round(float(x), 3), round(float(y), 3)] for x, y in lane.getShape()]
            width = round(float(lane.getWidth()), 3)
            dirs = sorted({c.getDirection() for c in lane.getOutgoing()})
            lane_shapes[lid] = shape
            lane_widths[lid] = width
            lanes_out.append(
                {
                    "id": lid,
                    "edge_id": eid,
                    "index": int(lane.getIndex()),
                    "width": width,
                    "length": round(float(lane.getLength()), 3),
                    "shape": shape,
                    "from_node": from_node,
                    "to_node": to_node,
                    "is_pocket": is_pocket,
                    "is_incoming_to_tls": is_incoming_to_tls,
                    "dirs": dirs,
                }
            )

    junctions_out: list[dict[str, Any]] = []
    for node in net.getNodes():
        nid = node.getID()
        shape = [[round(float(x), 3), round(float(y), 3)] for x, y in node.getShape()]
        if len(shape) < 3:
            continue
        cx, cy = node.getCoord()
        junctions_out.append(
            {
                "id": nid,
                "type": str(node.getType()),
                "is_tls": nid in junction_set,
                "coord": [round(float(cx), 3), round(float(cy), 3)],
                "shape": shape,
            }
        )

    # TLS link index mapping per lane connection directly from sumolib + tls_phases.json
    tls_links_out: dict[str, list[dict[str, Any]]] = {}
    for jid in JUNCTIONS:
        tls = net.getTLS(jid)
        meta_links = {int(item["index"]): item for item in tls_meta["tls"][jid]["links"]}
        links_list: list[dict[str, Any]] = []
        for in_lane, out_lane, idx in sorted(tls.getConnections(), key=lambda x: x[2]):
            in_id = in_lane.getID()
            out_id = out_lane.getID()
            shape = lane_shapes.get(in_id) or [
                [round(float(x), 3), round(float(y), 3)] for x, y in in_lane.getShape()
            ]
            stop_pos = shape[-1]
            dir_vec = _unit_dir(shape[-2], shape[-1]) if len(shape) >= 2 else [0.0, 0.0]
            meta = meta_links.get(int(idx), {})
            links_list.append(
                {
                    "index": int(idx),
                    "from_lane": in_id,
                    "to_lane": out_id,
                    "direction": meta.get("direction", "s"),
                    "axis": meta.get("axis", "EW"),
                    "stop_pos": stop_pos,
                    "dir_vec": dir_vec,
                    "lane_width": lane_widths.get(in_id, 3.5),
                }
            )
        tls_links_out[jid] = links_list

    return {
        "bounds": {
            "min_x": round(float(min_x), 3),
            "min_y": round(float(min_y), 3),
            "max_x": round(float(max_x), 3),
            "max_y": round(float(max_y), 3),
            "center": [
                round(float(min_x + max_x) / 2.0, 3),
                round(float(min_y + max_y) / 2.0, 3),
            ],
        },
        "junctions_order": list(JUNCTIONS),
        "lanes": lanes_out,
        "junctions": junctions_out,
        "tls_links": tls_links_out,
        "phase_names": tls_meta.get("phase_names", {}),
    }
