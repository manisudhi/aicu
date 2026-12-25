from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from shapely.geometry import LineString, Point, Polygon

from scripts.sumo_setup import ensure_sumo_tools_on_path

ensure_sumo_tools_on_path()
import sumolib  # type: ignore  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
V2_NET_XML = ROOT / "sumo_net" / "v2" / "grid_2x3_v2.net.xml"
V2_TLS_PHASES_JSON = ROOT / "sumo_net" / "v2" / "tls_phases_v2.json"
V2_GEOMETRY_AUDIT_JSON = ROOT / "sumo_net" / "v2" / "geometry_audit_v2.json"
VTYPES_ADD_XML = ROOT / "sumo_net" / "vtypes.add.xml"

JUNCTION_IDS = ("J1", "J2", "J3", "J4", "J5", "J6")
ARMS = ("N", "E", "S", "W")
DIRECTIONS = ("l", "s", "r")

ACTION_MODES: dict[str, list[int]] = {
    "hist_4p": [4, 5, 6, 7],
    "base_8p": [0, 1, 2, 3, 4, 5, 6, 7],
    "new_16p": list(range(8, 24)),
    "comb_24p": list(range(0, 24)),
}

COMMON_12_MOVEMENTS = tuple(f"{arm}_{d}" for arm in ARMS for d in DIRECTIONS)

PCU_MAP = {
    "two_wheeler": 0.5,
    "auto_rickshaw": 1.0,
    "car": 1.0,
    "bus": 3.0,
    "truck": 3.0,
    "ambulance": 1.5,
}
PCU_REF = 1.0

SATURATION_FLOW_VPH = {
    "l": 1650.0,
    "s": 1900.0,
    "r": 1500.0,
}

VEH_FOOTPRINT = {
    "two_wheeler": (2.00, 0.75, 1.32),
    "auto_rickshaw": (2.70, 1.35, 1.72),
    "car": (4.20, 1.75, 1.48),
    "bus": (10.50, 2.45, 3.25),
    "ambulance": (5.00, 1.95, 2.60),
}


def parse_shape(shape_str: str) -> list[tuple[float, float]]:
    pts: list[tuple[float, float]] = []
    for tok in shape_str.strip().split():
        if not tok:
            continue
        x_s, y_s = tok.split(",")
        pts.append((float(x_s), float(y_s)))
    return pts


@dataclass(frozen=True)
class VehicleLinkMeta:
    index: int
    from_edge: str
    to_edge: str
    from_lane: str
    to_lane: str
    via_lane: str
    direction: str
    axis: str
    approach: str
    movement_id: str
    stop_pos: tuple[float, float]
    dir_vec: tuple[float, float]
    via_line: LineString | None


@dataclass(frozen=True)
class PedCrossingMeta:
    junction_id: str
    arm: str
    index: int
    crossing_edge: str
    crossing_lane: str
    walkingarea_from: str
    length_m: float
    width_m: float
    shape: tuple[tuple[float, float], ...]
    polygon: Polygon
    conflicting_links: tuple[int, ...]
    conflicting_phases: tuple[int, ...]


class V2NetworkRegistry:
    """Loaded geometry, TLS state catalog, crossing conflict matrices, and link mappings."""

    def __init__(
        self,
        net_xml: Path = V2_NET_XML,
        tls_phases_json: Path = V2_TLS_PHASES_JSON,
    ) -> None:
        self.net_xml = Path(net_xml)
        self.tls_phases_json = Path(tls_phases_json)
        self.meta: dict[str, Any] = json.loads(self.tls_phases_json.read_text(encoding="utf-8"))
        self.net: sumolib.net.Net = sumolib.net.readNet(str(self.net_xml))
        self.xml_root: ET.Element = ET.parse(self.net_xml).getroot()

        self.junctions: tuple[str, ...] = tuple(self.meta["junctions"])
        self.neighbors: dict[str, dict[str, str | None]] = self.meta["neighbors"]
        self.phase_names: dict[int, str] = {int(k): v for k, v in self.meta["phase_names"].items()}

        self.vehicle_links: dict[str, list[VehicleLinkMeta]] = {}
        self.pedestrian_crossings: dict[str, dict[str, PedCrossingMeta]] = {}
        self.junction_box_polygons: dict[str, Polygon] = {}
        self.junction_centers: dict[str, tuple[float, float]] = {}
        self.incoming_edges: dict[str, dict[str, str]] = {}
        self.outgoing_edges: dict[str, dict[str, str]] = {}
        self.edge_lengths: dict[str, float] = {}
        self.edge_vehicle_lanes: dict[str, str] = {}
        self.edge_sidewalk_lanes: dict[str, str] = {}
        self.all_walk_edges: list[str] = []

        self._load_edges()
        self._load_junctions_and_crossings()

    def _load_edges(self) -> None:
        for e in self.net.getEdges():
            eid = e.getID()
            if eid.startswith(":"):
                continue
            self.all_walk_edges.append(eid)
            lanes = e.getLanes()
            if len(lanes) >= 2:
                self.edge_sidewalk_lanes[eid] = lanes[0].getID()
                self.edge_vehicle_lanes[eid] = lanes[1].getID()
                self.edge_lengths[eid] = float(lanes[1].getLength())
            elif lanes:
                self.edge_vehicle_lanes[eid] = lanes[0].getID()
                self.edge_lengths[eid] = float(lanes[0].getLength())

    def _load_junctions_and_crossings(self) -> None:
        edge_shapes: dict[str, list[tuple[float, float]]] = {}
        crossing_lanes: dict[str, dict[str, Any]] = {}
        for e_el in self.xml_root.findall("edge"):
            eid = e_el.attrib.get("id", "")
            if not eid.startswith(":"):
                continue
            l_el = e_el.find("lane")
            if l_el is None:
                continue
            pts = parse_shape(l_el.attrib.get("shape", ""))
            if e_el.attrib.get("function") == "crossing":
                crossing_lanes[eid] = {
                    "shape": tuple(pts),
                    "width": float(l_el.attrib.get("width", "2.1")),
                    "length": float(l_el.attrib.get("length", "21.0")),
                }
            else:
                edge_shapes[l_el.attrib["id"]] = pts

        for jid in self.junctions:
            j_node = self.net.getNode(jid)
            coord = j_node.getCoord()
            self.junction_centers[jid] = (float(coord[0]), float(coord[1]))
            j_shape = j_node.getShape()
            if len(j_shape) >= 3:
                self.junction_box_polygons[jid] = Polygon(j_shape).buffer(-1.8)
            else:
                self.junction_box_polygons[jid] = Point(coord[0], coord[1]).buffer(11.0)

            self.incoming_edges[jid] = {}
            self.outgoing_edges[jid] = {}

            tl_data = self.meta["tls"][jid]
            v_list: list[VehicleLinkMeta] = []
            for v in tl_data["vehicle_links"]:
                from_lane_id = v["from_lane"]
                to_lane_id = v["to_lane"]
                from_edge = from_lane_id.rsplit("_", 1)[0]
                to_edge = to_lane_id.rsplit("_", 1)[0]
                self.incoming_edges[jid][v["approach"]] = from_edge

                lane_obj = self.net.getLane(from_lane_id)
                l_shape = lane_obj.getShape()
                stop_pos = (float(l_shape[-1][0]), float(l_shape[-1][1]))
                if len(l_shape) >= 2:
                    dx = float(l_shape[-1][0] - l_shape[-2][0])
                    dy = float(l_shape[-1][1] - l_shape[-2][1])
                    norm = max(1e-6, math.hypot(dx, dy))
                    dir_vec = (dx / norm, dy / norm)
                else:
                    dir_vec = (1.0, 0.0)

                via_pts = edge_shapes.get(v.get("via_lane", ""), [])
                via_line = LineString(via_pts) if len(via_pts) >= 2 else None
                v_list.append(
                    VehicleLinkMeta(
                        index=int(v["index"]),
                        from_edge=from_edge,
                        to_edge=to_edge,
                        from_lane=from_lane_id,
                        to_lane=to_lane_id,
                        via_lane=v.get("via_lane", ""),
                        direction=v["direction"],
                        axis=v["axis"],
                        approach=v["approach"],
                        movement_id=f"{v['approach']}_{v['direction']}",
                        stop_pos=stop_pos,
                        dir_vec=dir_vec,
                        via_line=via_line,
                    )
                )
            self.vehicle_links[jid] = v_list

            # Map outgoing cardinal directions from node perspective
            for out_e in j_node.getOutgoing():
                eid = out_e.getID()
                if eid.startswith(":"):
                    continue
                fx, fy = out_e.getFromNode().getCoord()
                tx, ty = out_e.getToNode().getCoord()
                dx, dy = tx - fx, ty - fy
                arm = ("E" if dx > 0 else "W") if abs(dx) >= abs(dy) else ("N" if dy > 0 else "S")
                self.outgoing_edges[jid][arm] = eid

            c_map: dict[str, PedCrossingMeta] = {}
            pcm = tl_data["pedestrian_conflict_matrix"]
            for arm, pm in tl_data["pedestrian_crossings"].items():
                c_edge = pm["crossing_edge"]
                cm = crossing_lanes[c_edge]
                c_poly = LineString(cm["shape"]).buffer(cm["width"] * 0.5 + 0.25, cap_style="flat")
                c_mat = pcm[arm]
                c_map[arm] = PedCrossingMeta(
                    junction_id=jid,
                    arm=arm,
                    index=int(pm["index"]),
                    crossing_edge=c_edge,
                    crossing_lane=pm["crossing_lane"],
                    walkingarea_from=pm["walkingarea_from"],
                    length_m=float(cm["length"]),
                    width_m=float(cm["width"]),
                    shape=cm["shape"],
                    polygon=c_poly,
                    conflicting_links=tuple(int(x) for x in c_mat["conflicting_links"]),
                    conflicting_phases=tuple(int(x) for x in c_mat["conflicting_phases"]),
                )
            self.pedestrian_crossings[jid] = c_map

    def green_state(self, jid: str, phase_idx: int) -> str:
        return self.meta["tls"][jid]["green_states"][str(phase_idx)]

    def yellow_state(self, jid: str, phase_idx: int) -> str:
        return self.meta["tls"][jid]["yellow_states"][str(phase_idx)]

    def all_red_state(self, jid: str) -> str:
        return self.meta["tls"][jid]["all_red"]

    def green_vehicle_links(self, jid: str, phase_idx: int) -> list[VehicleLinkMeta]:
        g_st = self.green_state(jid, phase_idx)
        return [vl for vl in self.vehicle_links[jid] if g_st[vl.index] in ("G", "g")]

    def phase_for_movement(self, jid: str, movement_id: str, allowed_phases: list[int]) -> int | None:
        app, d = movement_id.split("_", 1)
        # Prefer exclusive exact-movement or single-approach phases first when available
        candidates: list[tuple[int, int]] = []
        for p in allowed_phases:
            links = self.green_vehicle_links(jid, p)
            if any(vl.approach == app and vl.direction == d for vl in links):
                candidates.append((len(links), p))
        if not candidates:
            return None
        candidates.sort()
        return candidates[0][1]

    def export_viewer_network_payload(self, include_sidewalks: bool = False) -> dict[str, Any]:
        lanes = []
        xs: list[float] = []
        ys: list[float] = []
        for e in self.net.getEdges():
            eid = e.getID()
            if eid.startswith(":"):
                continue
            from_node = e.getFromNode().getID()
            to_node = e.getToNode().getID()
            is_incoming_to_tls = to_node in self.junctions
            for lane in e.getLanes():
                is_sidewalk = "pedestrian" in (lane.getPermissions() or set()) and lane.getWidth() <= 2.5
                if is_sidewalk and not include_sidewalks:
                    continue
                shape = [[round(float(px), 3), round(float(py), 3)] for px, py in lane.getShape()]
                for px, py in shape:
                    xs.append(px)
                    ys.append(py)
                dirs: list[str] = []
                if not is_sidewalk:
                    for _, conns in e.getOutgoing().items():
                        for c in conns:
                            d = c.getDirection()
                            if d in ("l", "s", "r") and d not in dirs:
                                dirs.append(d)
                lanes.append(
                    {
                        "id": lane.getID(),
                        "edge_id": eid,
                        "index": int(lane.getIndex()),
                        "width": float(lane.getWidth()),
                        "length": float(lane.getLength()),
                        "shape": shape,
                        "from_node": from_node,
                        "to_node": to_node,
                        "is_pocket": False,
                        "is_sidewalk": bool(is_sidewalk),
                        "is_incoming_to_tls": bool(is_incoming_to_tls),
                        "dirs": dirs,
                    }
                )

        junctions = []
        for jn in self.net.getNodes():
            shape = [[round(float(px), 3), round(float(py), 3)] for px, py in jn.getShape()]
            coord = jn.getCoord()
            junctions.append(
                {
                    "id": jn.getID(),
                    "type": jn.getType(),
                    "is_tls": jn.getID() in self.junctions,
                    "coord": [round(float(coord[0]), 3), round(float(coord[1]), 3)],
                    "shape": shape,
                }
            )

        tls_links: dict[str, list[dict[str, Any]]] = {}
        ped_crossings: dict[str, list[dict[str, Any]]] = {}
        for jid in self.junctions:
            tls_links[jid] = [
                {
                    "index": vl.index,
                    "from_lane": vl.from_lane,
                    "to_lane": vl.to_lane,
                    "direction": vl.direction,
                    "axis": vl.axis,
                    "stop_pos": [round(vl.stop_pos[0], 3), round(vl.stop_pos[1], 3)],
                    "dir_vec": [round(vl.dir_vec[0], 4), round(vl.dir_vec[1], 4)],
                    "lane_width": 10.5,
                }
                for vl in self.vehicle_links[jid]
            ]
            ped_crossings[jid] = [
                {
                    "arm": cm.arm,
                    "index": cm.index,
                    "crossing_edge": cm.crossing_edge,
                    "width_m": cm.width_m,
                    "length_m": cm.length_m,
                    "shape": [[round(p[0], 3), round(p[1], 3)] for p in cm.shape],
                }
                for cm in self.pedestrian_crossings[jid].values()
            ]

        return {
            "bounds": {
                "min_x": round(min(xs), 3),
                "min_y": round(min(ys), 3),
                "max_x": round(max(xs), 3),
                "max_y": round(max(ys), 3),
                "center": [
                    round(0.5 * (min(xs) + max(xs)), 3),
                    round(0.5 * (min(ys) + max(ys)), 3),
                ],
            },
            "junctions_order": list(self.junctions),
            "lanes": lanes,
            "junctions": junctions,
            "tls_links": tls_links,
            "pedestrian_crossings": ped_crossings,
            "phase_names": {str(k): v for k, v in self.phase_names.items()},
        }
