from __future__ import annotations

import ast
import math
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from env.v2_network import ARMS, DIRECTIONS, JUNCTION_IDS, PCU_MAP, V2NetworkRegistry
from scripts.sumo_setup import ensure_sumo_tools_on_path

ensure_sumo_tools_on_path()
import libsumo  # type: ignore  # noqa: E402

INDICATOR_ZONE_M = 40.0
DETECTION_HORIZON_M = 150.0
STALE_BLINKER_PROB = 0.04
MISSING_BLINKER_PROB = 0.10


@dataclass
class ApproachSenseReading:
    approach_edge: str
    # <= 40m zone: directly observed individual blinkers (never route peeking)
    observed_counts_40m: dict[str, int] = field(default_factory=lambda: {"l": 0, "s": 0, "r": 0, "unknown": 0})
    observed_pcu_40m: dict[str, float] = field(default_factory=lambda: {"l": 0.0, "s": 0.0, "r": 0.0, "unknown": 0.0})
    blinker_known_fraction_40m: float | None = None
    # 40m..150m zone: strictly aggregate estimated turn proportions (zero individual route access)
    zone_40_150_pcu: float = 0.0
    zone_40_150_veh_count: int = 0
    estimated_turn_splits_40_150: dict[str, float] = field(default_factory=lambda: {"l": 0.25, "s": 0.50, "r": 0.25})
    estimated_pcu_40_150: dict[str, float] = field(default_factory=lambda: {"l": 0.0, "s": 0.0, "r": 0.0})
    estimate_confidence: float = 0.40
    # Aggregate lane metrics
    queue_pcu: float = 0.0
    total_pcu_150m: float = 0.0
    total_veh_150m: int = 0
    halted_veh: int = 0
    packet_age_s: float = 0.0
    sensor_confidence: float = 0.95
    occluded_fraction: float = 0.0


class ZeroLeakageSensorEngine:
    """Strictly causal 40 m individual blinker vs 40-150 m estimated split observer.
    Never accesses getRoute() or getRouteIndex() anywhere during live sensing.
    """

    def __init__(self, net: V2NetworkRegistry, seed: int = 0) -> None:
        self.net = net
        self.rng = random.Random(seed + 4242)
        self._ema_splits: dict[str, dict[str, float]] = {}
        self._veh_blinker_cache: dict[str, tuple[str, str, float]] = {}
        self._prev_edge_of_veh: dict[str, str] = {}
        self.reset(seed)

    def reset(self, seed: int = 0) -> None:
        self.rng = random.Random(seed + 4242)
        self._ema_splits = {
            eid: {"l": 0.25, "s": 0.50, "r": 0.25}
            for jid in JUNCTION_IDS
            for eid in self.net.incoming_edges[jid].values()
        }
        self._veh_blinker_cache = {}
        self._prev_edge_of_veh = {}

    def _observe_causal_turn_discharge(self, veh_list: list[dict[str, Any]]) -> None:
        # Update empirical turning split ONLY AFTER a vehicle leaves an incoming edge onto a known outgoing edge!
        current_edges = {vs["id"]: vs["road_id"] for vs in veh_list}
        for vid, new_edge in current_edges.items():
            old_edge = self._prev_edge_of_veh.get(vid)
            if old_edge and old_edge != new_edge and not old_edge.startswith(":") and not new_edge.startswith(":"):
                for jid in JUNCTION_IDS:
                    if old_edge in self.net.incoming_edges[jid].values():
                        matched_dir = next(
                            (vl.direction for vl in self.net.vehicle_links[jid] if vl.from_edge == old_edge and vl.to_edge == new_edge),
                            None,
                        )
                        if matched_dir in DIRECTIONS:
                            ema = self._ema_splits[old_edge]
                            alpha = 0.08
                            for d in DIRECTIONS:
                                ema[d] = (1.0 - alpha) * ema[d] + alpha * (1.0 if d == matched_dir else 0.0)
                        break
        for vid, eid in current_edges.items():
            if not eid.startswith(":"):
                self._prev_edge_of_veh[vid] = eid
        for gone in set(self._prev_edge_of_veh.keys()) - set(current_edges.keys()):
            self._prev_edge_of_veh.pop(gone, None)

    def _read_blinker_with_uncertainty(self, vid: str, raw_ind: str, vtype: str, dist_to_stop: float) -> str:
        # Outside 40 m, individual blinkers are not observed as turn labels
        if dist_to_stop > INDICATOR_ZONE_M:
            return "out_of_range"
        # Use SUMO's vehicle blinker bitmask (from libsumo.vehicle.getSignals) without route peeking
        if raw_ind in ("l", "r"):
            # Realistic Indian mixed-traffic slight missing/stale rate for non-ambulance traffic
            if vtype != "ambulance":
                cached = self._veh_blinker_cache.get(vid)
                if cached is None:
                    r = self.rng.random()
                    if r < MISSING_BLINKER_PROB:
                        obs = "unknown"
                    elif r < MISSING_BLINKER_PROB + STALE_BLINKER_PROB:
                        obs = "s"  # stale/unswitched indicator ambiguity
                    else:
                        obs = raw_ind
                    self._veh_blinker_cache[vid] = (raw_ind, obs, 0.0)
                else:
                    obs = cached[1]
                return obs
            return raw_ind
        # No blinker bit set inside 40 m -> could be straight OR missing indicator!
        if self.rng.random() < MISSING_BLINKER_PROB * 0.5:
            return "unknown"
        return "s"

    def observe_all_approaches(
        self,
        vehicles: list[dict[str, Any]],
        sim_time: float,
    ) -> dict[str, dict[str, ApproachSenseReading]]:
        self._observe_causal_turn_discharge(vehicles)

        readings: dict[str, dict[str, ApproachSenseReading]] = {
            jid: {arm: ApproachSenseReading(approach_edge=self.net.incoming_edges[jid][arm]) for arm in ARMS}
            for jid in JUNCTION_IDS
        }
        by_edge: dict[str, list[dict[str, Any]]] = {}
        for vs in vehicles:
            rid = vs["road_id"]
            if not rid.startswith(":"):
                by_edge.setdefault(rid, []).append(vs)

        live_ids = {vs["id"] for vs in vehicles}
        for gone in set(self._veh_blinker_cache.keys()) - live_ids:
            self._veh_blinker_cache.pop(gone, None)

        for jid in JUNCTION_IDS:
            for arm in ARMS:
                eid = self.net.incoming_edges[jid][arm]
                rd = readings[jid][arm]
                edge_len = self.net.edge_lengths.get(eid, 263.0)
                vehs = by_edge.get(eid, [])
                if not vehs:
                    # Keep explicit prior splits + zero counts (mark fraction None so unknown isn't hidden)
                    ema = self._ema_splits[eid]
                    total_w = max(1e-6, sum(ema.values()))
                    rd.estimated_turn_splits_40_150 = {d: round(ema[d] / total_w, 4) for d in DIRECTIONS}
                    continue

                bus_blocker_present = False
                for vs in vehs:
                    dist_stop = max(0.0, edge_len - float(vs["lane_pos"]))
                    if dist_stop > DETECTION_HORIZON_M:
                        continue
                    pcu = PCU_MAP.get(vs["type"], 1.0)
                    rd.total_veh_150m += 1
                    rd.total_pcu_150m += pcu
                    if float(vs["speed"]) < 1.0:
                        rd.queue_pcu += pcu
                        rd.halted_veh += 1
                    if vs["type"] == "bus" and dist_stop <= INDICATOR_ZONE_M:
                        bus_blocker_present = True

                    if dist_stop <= INDICATOR_ZONE_M:
                        obs_ind = self._read_blinker_with_uncertainty(
                            vs["id"], str(vs.get("ind", "")), str(vs["type"]), dist_stop
                        )
                        if obs_ind in ("l", "s", "r"):
                            rd.observed_counts_40m[obs_ind] += 1
                            rd.observed_pcu_40m[obs_ind] += pcu
                        else:
                            rd.observed_counts_40m["unknown"] += 1
                            rd.observed_pcu_40m["unknown"] += pcu
                    else:
                        rd.zone_40_150_veh_count += 1
                        rd.zone_40_150_pcu += pcu

                n40 = sum(rd.observed_counts_40m.values())
                if n40 > 0:
                    known40 = n40 - rd.observed_counts_40m["unknown"]
                    rd.blinker_known_fraction_40m = round(known40 / n40, 3)
                ema = self._ema_splits[eid]
                # Blend recent known 40 m observations into empirical split estimate for 40..150 m
                known_l = rd.observed_pcu_40m["l"]
                known_s = rd.observed_pcu_40m["s"]
                known_r = rd.observed_pcu_40m["r"]
                known_sum = known_l + known_s + known_r
                blended = {}
                for d, k_val in (("l", known_l), ("s", known_s), ("r", known_r)):
                    if known_sum > 0:
                        blended[d] = 0.65 * ema[d] + 0.35 * (k_val / known_sum)
                    else:
                        blended[d] = ema[d]
                norm = max(1e-6, sum(blended.values()))
                rd.estimated_turn_splits_40_150 = {d: round(blended[d] / norm, 4) for d in DIRECTIONS}
                rd.estimated_pcu_40_150 = {
                    d: round(rd.zone_40_150_pcu * rd.estimated_turn_splits_40_150[d], 3)
                    for d in DIRECTIONS
                }
                rd.occluded_fraction = 0.18 if bus_blocker_present else 0.03
                rd.sensor_confidence = round(max(0.55, 0.96 - rd.occluded_fraction), 3)
                rd.estimate_confidence = round(min(0.9, 0.45 + 0.04 * min(10, known_sum)), 3)
        return readings


def verify_zero_route_leakage_ast(module_paths: list[Path]) -> list[str]:
    """Static AST check guaranteeing zero getRoute / getRouteIndex calls in live modules."""
    violations: list[str] = []
    forbidden = {"getRoute", "getRouteIndex"}
    for p in module_paths:
        tree = ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr in forbidden:
                violations.append(f"{p.name}:{node.lineno} calls {node.attr}")
    return violations
