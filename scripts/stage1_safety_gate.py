from __future__ import annotations

import json
import math
import sys
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.sumo_setup import ensure_sumo_tools_on_path, get_binary, import_traci  # noqa: E402

ensure_sumo_tools_on_path()
import sumolib  # type: ignore  # noqa: E402

NET_PATH = ROOT / "sumo_net" / "grid_2x3.net.xml"
TLS_PHASES_PATH = ROOT / "sumo_net" / "tls_phases.json"
PEAK_ROUTE = ROOT / "sumo_net" / "demand" / "peak" / "peak_seed200.rou.xml"
JUNCTIONS = ("J1", "J2", "J3", "J4", "J5", "J6")


def _oriented_box_corners(cx: float, cy: float, angle_deg: float, length: float, width: float) -> list[tuple[float, float]]:
    theta = math.radians(angle_deg)
    fx, fy = math.sin(theta), math.cos(theta)
    rx, ry = fy, -fx
    hx, hy = width * 0.45, length * 0.45
    fcx, fcy = cx - fx * (length * 0.5), cy - fy * (length * 0.5)
    return [
        (fcx + fx * hy + rx * hx, fcy + fy * hy + ry * hx),
        (fcx + fx * hy - rx * hx, fcy + fy * hy - ry * hx),
        (fcx - fx * hy - rx * hx, fcy - fy * hy - ry * hx),
        (fcx - fx * hy + rx * hx, fcy - fy * hy + ry * hx),
    ]


def _polys_overlap(p1: list[tuple[float, float]], p2: list[tuple[float, float]]) -> bool:
    for poly in (p1, p2):
        for i in range(4):
            x1, y1 = poly[i]
            x2, y2 = poly[(i + 1) % 4]
            ax, ay = -(y2 - y1), (x2 - x1)
            min1 = min(px * ax + py * ay for px, py in p1)
            max1 = max(px * ax + py * ay for px, py in p1)
            min2 = min(px * ax + py * ay for px, py in p2)
            max2 = max(px * ax + py * ay for px, py in p2)
            if max1 <= min2 or max2 <= min1:
                return False
    return True


def run_safety_gate() -> None:
    net = sumolib.net.readNet(str(NET_PATH))
    tls_meta = json.loads(TLS_PHASES_PATH.read_text(encoding="utf-8"))
    assert len(tls_meta["phase_names"]) == 8, f"Expected 8 phases, got {tls_meta['phase_names']}"

    for jid in JUNCTIONS:
        node = net.getNode(jid)
        in_edges = [e for e in node.getIncoming() if not e.isSpecial()]
        assert len(in_edges) == 4
        for e in in_edges:
            assert e.getLaneNumber() == 1
            assert abs(e.getLanes()[0].getWidth() - 10.5) < 1e-3
            outs = [out_e.getID() for out_e in e.getOutgoing().keys()]
            assert len(outs) == 3, f"{e.getID()} outgoing count={len(outs)}"

    root_xml = ET.parse(NET_PATH).getroot()
    for jid in JUNCTIONS:
        reqs = {int(r.attrib["index"]): r.attrib["foes"] for r in root_xml.findall(f'.//junction[@id="{jid}"]/request')}
        for p_idx in range(8):
            st = tls_meta["tls"][jid]["green_states"][str(p_idx)]
            greens = [i for i, ch in enumerate(st) if ch in ("G", "g")]
            assert greens, f"No green links in {jid} phase {p_idx}"
            for i in greens:
                for j in greens:
                    if i != j and reqs[i][len(st) - 1 - j] == "1":
                        same_app = (i // 3) == (j // 3)
                        assert (same_app and (st[i] == "g" or st[j] == "g")) or (
                            p_idx in (2, 3) and (st[i] == "g" or st[j] == "g") and not (
                                st[i] == "g" and st[j] == "g"
                            )
                        ), f"Conflict at {jid} phase {p_idx}: {i},{j}"

    traci, backend = import_traci()
    sumo_bin = get_binary("sumo")
    cmd = [
        sumo_bin,
        "-n", str(NET_PATH),
        "-r", str(PEAK_ROUTE),
        "--begin", "0",
        "--step-length", "1.0",
        "--lateral-resolution", "0.5",
        "--time-to-teleport", "-1",
        "--collision.action", "warn",
        "--collision.check-junctions", "true",
        "--collision.mingap-factor", "0.0",
        "--no-step-log", "true",
        "--no-warnings", "true",
        "--seed", "200",
    ]
    traci.start(cmd)

    collisions = 0
    teleports = 0
    geo_overlaps = 0
    arrived = 0
    lateral_by_move = defaultdict(lambda: [0, 0, 0])
    lateral_by_type = defaultdict(lambda: [0, 0, 0])
    sumo_phase_cycle = [0, 1, 2, 3, 4, 5, 6, 7]
    turn_map: dict[tuple[str, str], str] = {}
    for jid in JUNCTIONS:
        for item in tls_meta["tls"][jid]["links"]:
            in_e = item["from_lane"].rsplit("_", 1)[0]
            out_e = item["to_lane"].rsplit("_", 1)[0]
            turn_map[(in_e, out_e)] = item["direction"]

    try:
        for step_sec in range(1800):
            if step_sec % 20 == 0:
                p_idx = sumo_phase_cycle[(step_sec // 20) % len(sumo_phase_cycle)]
                for jid in JUNCTIONS:
                    traci.trafficlight.setRedYellowGreenState(
                        jid, tls_meta["tls"][jid]["green_states"][str(p_idx)]
                    )
            elif step_sec % 20 == 15:
                p_idx = sumo_phase_cycle[(step_sec // 20) % len(sumo_phase_cycle)]
                for jid in JUNCTIONS:
                    traci.trafficlight.setRedYellowGreenState(
                        jid, tls_meta["tls"][jid]["yellow_states"][str(p_idx)]
                    )
            elif step_sec % 20 == 18:
                for jid in JUNCTIONS:
                    traci.trafficlight.setRedYellowGreenState(jid, tls_meta["tls"][jid]["all_red"])

            traci.simulationStep()
            collisions += int(traci.simulation.getCollidingVehiclesNumber())
            teleports += int(traci.simulation.getStartingTeleportNumber())
            arrived += len(traci.simulation.getArrivedIDList())

            box_polys: list[tuple[str, list[tuple[float, float]]]] = []
            for vid in traci.vehicle.getIDList():
                road = traci.vehicle.getRoadID(vid)
                spd = float(traci.vehicle.getSpeed(vid))
                if road.startswith(":"):
                    x, y = traci.vehicle.getPosition(vid)
                    ang = float(traci.vehicle.getAngle(vid))
                    length = float(traci.vehicle.getLength(vid))
                    width = float(traci.vehicle.getWidth(vid))
                    box_polys.append((vid, _oriented_box_corners(x, y, ang, length, width)))
                elif spd <= 0.5 and "_to_J" in road and step_sec % 10 == 0:
                    lat_pos = float(traci.vehicle.getLateralLanePosition(vid)) + 5.25
                    bucket = 0 if lat_pos < 3.5 else 1 if lat_pos < 7.0 else 2
                    vtype = traci.vehicle.getTypeID(vid)
                    lateral_by_type[vtype][bucket] += 1
                    route = traci.vehicle.getRoute(vid)
                    r_idx = traci.vehicle.getRouteIndex(vid)
                    if 0 <= r_idx < len(route) - 1:
                        mv = turn_map.get((road, route[r_idx + 1]), "s")
                        lateral_by_move[mv][bucket] += 1

            for i in range(len(box_polys)):
                v1, p1 = box_polys[i]
                for j in range(i + 1, len(box_polys)):
                    v2, p2 = box_polys[j]
                    if _polys_overlap(p1, p2):
                        geo_overlaps += 1

        pending = int(traci.simulation.getMinExpectedNumber())
    finally:
        traci.close()

    print(f"SAFETY GATE COMPLETE ({backend})")
    print(f"Collisions={collisions} | GeometricOverlaps={geo_overlaps} | Teleports={teleports} | Arrived={arrived} | PendingRemaining={pending}")
    print("Lateral bucket counts [Left(0-3.5m), Middle(3.5-7.0m), Right(7.0-10.5m)] by movement:")
    for k in ("l", "s", "r"):
        print(f"  turn={k}: {lateral_by_move[k]}")
    print("Lateral bucket counts by vehicle type:")
    for vt in sorted(lateral_by_type.keys()):
        print(f"  type={vt}: {lateral_by_type[vt]}")

    assert collisions == 0, f"Detected {collisions} collisions"
    assert geo_overlaps == 0, f"Detected {geo_overlaps} geometric overlaps"
    assert teleports == 0, f"Detected {teleports} teleports"


if __name__ == "__main__":
    run_safety_gate()
