"""Centralized multi-ambulance registry, conflict matrix, blockage engine, FSM, and scheduler."""

from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

from env.config import (
    ALL_RED_DURATION,
    EMERGENCY_CONFIG,
    JUNCTIONS,
    MAX_GREEN,
    MIN_GREEN,
    NET_PATH,
    NUM_PHASES,
    TLS_PHASES_PATH,
    YELLOW_DURATION,
)


def movement_to_phase(approach: str, movement: str) -> int:
    """Map cardinal approach ('N','E','S','W') and movement ('left','through','right') to phase."""
    if approach in ("E", "W"):
        return 2 if movement == "right" else 0
    if approach in ("N", "S"):
        return 3 if movement == "right" else 1
    raise ValueError(f"Unknown approach '{approach}'.")


class BlockageReason(str, Enum):
    NONE = "none"
    NORMAL_WAITING = "normal_waiting"
    SIGNAL_WAITING = "signal_waiting"
    QUEUE_OBSTRUCTION = "queue_obstruction"
    BUS_OBSTRUCTION = "bus_obstruction"
    DOWNSTREAM_SPILLBACK = "downstream_spillback"
    INVALID_ROUTE = "invalid_route"
    STATE_ERROR = "state_error"


class PreemptionState(str, Enum):
    IDLE = "IDLE"
    REQUESTED = "REQUESTED"
    CLEARANCE = "CLEARANCE"
    EMERGENCY_GREEN = "EMERGENCY_GREEN"
    AMBULANCE_PASSING = "AMBULANCE_PASSING"
    RELEASE = "RELEASE"
    NORMAL_CONTROL = "NORMAL_CONTROL"


@dataclass(frozen=True)
class EmergencyConfig:
    eta_threshold_sec: float = float(EMERGENCY_CONFIG["eta_threshold_sec"])
    max_hold_sec: float = float(EMERGENCY_CONFIG["max_hold_sec"])
    max_hold_cooldown_sec: float = float(EMERGENCY_CONFIG["max_hold_cooldown_sec"])
    cleared_cooldown_sec: float = float(EMERGENCY_CONFIG["cleared_cooldown_sec"])
    blocked_amb_cooldown_sec: float = float(EMERGENCY_CONFIG["blocked_amb_cooldown_sec"])
    stall_speed_threshold: float = float(EMERGENCY_CONFIG["stall_speed_threshold"])
    min_progress_m: float = float(EMERGENCY_CONFIG["min_progress_m"])
    stall_timeout_sec: float = float(EMERGENCY_CONFIG["stall_timeout_sec"])
    spillback_occ_threshold: float = float(EMERGENCY_CONFIG["spillback_occ_threshold"])
    spillback_dist_guard_m: float = float(EMERGENCY_CONFIG["spillback_dist_guard_m"])
    large_vehicle_len_m: float = float(EMERGENCY_CONFIG["large_vehicle_len_m"])
    leader_lookahead_m: float = float(EMERGENCY_CONFIG["leader_lookahead_m"])
    starvation_wait_sec: float = float(EMERGENCY_CONFIG["starvation_wait_sec"])
    reroute_enabled: bool = bool(EMERGENCY_CONFIG["reroute_enabled"])
    max_reroute_attempts: int = int(EMERGENCY_CONFIG["max_reroute_attempts"])
    w_urgency: float = float(EMERGENCY_CONFIG["w_urgency"])
    w_inv_eta: float = float(EMERGENCY_CONFIG["w_inv_eta"])
    w_wait: float = float(EMERGENCY_CONFIG["w_wait"])
    w_wait_cap_sec: float = float(EMERGENCY_CONFIG["w_wait_cap_sec"])
    w_dist: float = float(EMERGENCY_CONFIG["w_dist"])
    w_sticky: float = float(EMERGENCY_CONFIG["w_sticky"])
    w_starvation_boost: float = float(EMERGENCY_CONFIG["w_starvation_boost"])
    w_blocked_penalty: float = float(EMERGENCY_CONFIG["w_blocked_penalty"])
    w_compatible_bonus: float = float(EMERGENCY_CONFIG["w_compatible_bonus"])


@dataclass(frozen=True)
class MovementSpec:
    junction_id: str
    in_edge: str
    out_edge: str
    direction: str  # 'l', 's', 'r'
    axis: str       # 'EW', 'NS'
    link_indices: tuple[int, ...]
    phase_idx: int


class MovementCompatibilityMatrix:
    """Built directly from SUMO grid_2x3.net.xml <request foes> and tls_phases.json."""

    def __init__(self, net_path: Path = NET_PATH, tls_phases_path: Path = TLS_PHASES_PATH) -> None:
        self.net_path = Path(net_path)
        self.tls_phases_path = Path(tls_phases_path)
        self._tls_meta = json.loads(self.tls_phases_path.read_text(encoding="utf-8"))
        self.foes_matrix: dict[str, list[str]] = {}
        self.green_states: dict[str, dict[int, str]] = {}
        self.movements: dict[tuple[str, str, str], MovementSpec] = {}
        self._load()

    def _load(self) -> None:
        root = ET.parse(self.net_path).getroot()
        for jid in JUNCTIONS:
            j_elem = root.find(f'.//junction[@id="{jid}"]')
            if j_elem is None:
                raise RuntimeError(f"Junction {jid} missing in {self.net_path}")
            reqs = sorted(j_elem.findall("request"), key=lambda r: int(r.attrib["index"]))
            self.foes_matrix[jid] = [r.attrib["foes"] for r in reqs]

            tls = self._tls_meta["tls"][jid]
            self.green_states[jid] = {
                int(k): str(v) for k, v in tls["green_states"].items()
            }
            grouped: dict[tuple[str, str], dict[str, Any]] = {}
            for link in tls["links"]:
                in_edge_raw = link["from_lane"].rsplit("_", 1)[0]
                out_edge_raw = link["to_lane"].rsplit("_", 1)[0]
                in_base = in_edge_raw[:-4] if in_edge_raw.endswith(".240") else in_edge_raw
                out_base = out_edge_raw[:-4] if out_edge_raw.endswith(".240") else out_edge_raw
                idx = int(link["index"])
                d = str(link["direction"])
                ax = str(link["axis"])
                phase = 2 if (ax == "EW" and d == "r") else 3 if (ax == "NS" and d == "r") else 0 if ax == "EW" else 1
                key = (in_base, out_base)
                if key not in grouped:
                    grouped[key] = {"direction": d, "axis": ax, "phase": phase, "indices": []}
                grouped[key]["indices"].append(idx)

            for (in_base, out_base), info in grouped.items():
                self.movements[(jid, in_base, out_base)] = MovementSpec(
                    junction_id=jid,
                    in_edge=in_base,
                    out_edge=out_base,
                    direction=info["direction"],
                    axis=info["axis"],
                    link_indices=tuple(sorted(info["indices"])),
                    phase_idx=int(info["phase"]),
                )

    def get_movement(self, jid: str, in_edge: str, out_edge: str) -> MovementSpec | None:
        in_base = in_edge[:-4] if in_edge.endswith(".240") else in_edge
        out_base = out_edge[:-4] if out_edge.endswith(".240") else out_edge
        return self.movements.get((jid, in_base, out_base))

    def links_conflict(self, jid: str, idx_a: int, idx_b: int) -> bool:
        if idx_a == idx_b:
            return False
        foes = self.foes_matrix[jid][idx_a]
        n = len(foes)
        return foes[n - 1 - idx_b] == "1"

    def state_has_conflicts(self, jid: str, ryg_state: str) -> bool:
        foes_list = self.foes_matrix[jid]
        n = len(ryg_state)
        green_idx = [i for i, ch in enumerate(ryg_state) if ch in ("G", "g")]
        for i in green_idx:
            foes = foes_list[i]
            for j in green_idx:
                if i != j and foes[n - 1 - j] == "1":
                    return True
        return False

    def are_movements_compatible(self, jid: str, m_a: MovementSpec, m_b: MovementSpec) -> bool:
        """True iff SUMO <request foes> allows both movements AND a single contract phase serves both."""
        if m_a.junction_id != jid or m_b.junction_id != jid:
            return False
        for i in m_a.link_indices:
            for j in m_b.link_indices:
                if self.links_conflict(jid, i, j):
                    return False
        # Require that an existing safe contract phase serves BOTH movements simultaneously
        return any(
            all(g_state[idx] in ("G", "g") for idx in m_a.link_indices)
            and all(g_state[idx] in ("G", "g") for idx in m_b.link_indices)
            for g_state in self.green_states[jid].values()
        )

    def resolve_phase_from_sumo(
        self,
        traci: Any,
        jid: str,
        current_edge: str,
        next_edge: str,
    ) -> tuple[int | None, tuple[int, ...]]:
        """Derive phase and link indices directly from SUMO getControlledLinks + green_states."""
        in_base = current_edge[:-4] if current_edge.endswith(".240") else current_edge
        out_base = next_edge[:-4] if next_edge.endswith(".240") else next_edge
        clinks = traci.trafficlight.getControlledLinks(jid)
        matched: list[int] = []
        for idx, conns in enumerate(clinks):
            for fl, tl, _ in conns:
                fe = fl.rsplit("_", 1)[0]
                te = tl.rsplit("_", 1)[0]
                fe_b = fe[:-4] if fe.endswith(".240") else fe
                te_b = te[:-4] if te.endswith(".240") else te
                if fe_b == in_base and te_b == out_base:
                    matched.append(idx)
        if not matched:
            return None, ()
        matched_t = tuple(sorted(set(matched)))
        for p_idx, g_state in sorted(self.green_states[jid].items()):
            if all(0 <= i < len(g_state) and g_state[i] in ("G", "g") for i in matched_t):
                return int(p_idx), matched_t
        return None, matched_t

    def link_is_green(self, jid: str, ryg_state: str, link_indices: tuple[int, ...]) -> bool:
        if not link_indices or not ryg_state:
            return False
        return any(0 <= i < len(ryg_state) and ryg_state[i] in ("G", "g") for i in link_indices)


class AntiStarvationGuard:
    """Lightweight live-mode guard against empty-road holds and mid-bus green cutoffs."""

    def __init__(
        self,
        inner: Any,
        env: Any | None = None,
        empty_occ_eps: float = 0.02,
        demand_occ_eps: float = 0.05,
        bus_platoon_min_green: float = 15.0,
        name: str | None = None,
    ) -> None:
        self.inner = inner
        self.env = env
        self.empty_occ_eps = float(empty_occ_eps)
        self.demand_occ_eps = float(demand_occ_eps)
        self.bus_platoon_min_green = float(bus_platoon_min_green)
        self.name = name or getattr(inner, "name", "policy")
        self.uses_sumo_actuated = bool(getattr(inner, "uses_sumo_actuated", False))

    def bind_env(self, env: Any | None) -> None:
        self.env = env

    def reset(self) -> None:
        self.inner.reset()

    def _phase_demand_from_obs(self, obs_vec: Any) -> tuple[list[float], list[float]]:
        # Approach order N=0, E=1, S=2, W=3; each 14 floats:
        # zone 0-25 occ at +1, 25-75 at +4, 75-150 at +7, right-turn occ at +10.
        tl_occ = []
        r_occ = []
        for i in range(4):
            b = i * 14
            total = float(obs_vec[b + 1] + obs_vec[b + 4] + obs_vec[b + 7])
            rt = float(obs_vec[b + 10])
            r_occ.append(rt)
            tl_occ.append(max(0.0, total - rt))
        # [P0: EW tl, P1: NS tl, P2: EW r, P3: NS r]
        return (
            [tl_occ[1] + tl_occ[3], tl_occ[0] + tl_occ[2], r_occ[1] + r_occ[3], r_occ[0] + r_occ[2]],
            tl_occ,
        )

    def _has_bus_on_phase(self, jid: str, phase_idx: int) -> bool:
        if self.env is None:
            return False
        vehicles = getattr(self.env, "_last_vehicles", ())
        edge_to_app = getattr(self.env, "_edge_to_approach", {})
        for v in vehicles:
            if not getattr(v, "vtype", "") == "bus":
                continue
            mapped = edge_to_app.get(v.edge_id)
            if mapped is None:
                continue
            vj, app_dir, _, p_len, m_len = mapped
            if vj != jid:
                continue
            dist = (p_len - v.lane_pos) if v.edge_id.endswith(".240") else (p_len + m_len - v.lane_pos)
            if dist > 60.0:
                continue
            is_right = v.edge_id.endswith(".240") and v.lane_idx == 2
            p_bus = (2 if is_right else 0) if app_dir in ("E", "W") else (3 if is_right else 1)
            if p_bus == phase_idx:
                return True
        return False

    def act(self, obs: dict[str, Any], info: dict[str, Any]) -> dict[str, int]:
        actions = dict(self.inner.act(obs, info))
        masks = info.get("action_mask", {})
        cur_phases = info.get("current_phase", {})
        time_in_phase = info.get("time_in_phase", {})

        for jid in JUNCTIONS:
            mask = masks.get(jid, [True] * NUM_PHASES)
            cur = int(cur_phases.get(jid, 0))
            t_in = float(time_in_phase.get(jid, 0.0))
            req = int(actions.get(jid, cur))
            demands, _ = self._phase_demand_from_obs(obs[jid])

            # Guard 1: never hold a completely empty green phase when another valid phase has demand.
            if req == cur and demands[cur] <= self.empty_occ_eps:
                best_p = None
                best_d = self.demand_occ_eps
                for p in range(NUM_PHASES):
                    if p != cur and mask[p] and demands[p] > best_d:
                        best_d = demands[p]
                        best_p = p
                if best_p is not None:
                    actions[jid] = best_p
                    continue

            # Guard 2: avoid cutting off a queued bus/platoon immediately at 10 s when no emergency requests switch.
            if (
                req != cur
                and mask[cur]
                and t_in < self.bus_platoon_min_green
                and demands[cur] > self.demand_occ_eps
                and self._has_bus_on_phase(jid, cur)
            ):
                actions[jid] = cur

        return actions


_SHARED_COMPAT_MATRIX: MovementCompatibilityMatrix | None = None


def get_compatibility_matrix() -> MovementCompatibilityMatrix:
    global _SHARED_COMPAT_MATRIX
    if _SHARED_COMPAT_MATRIX is None:
        _SHARED_COMPAT_MATRIX = MovementCompatibilityMatrix()
    return _SHARED_COMPAT_MATRIX


@dataclass
class AmbulanceRecord:
    id: str
    current_edge: str = ""
    position: tuple[float, float] = (0.0, 0.0)
    speed: float = 0.0
    current_junction: str = ""
    next_junction: str = ""
    approach: str = ""
    movement: str = ""
    in_edge: str = ""
    out_edge: str = ""
    link_indices: tuple[int, ...] = ()
    required_phase: int | None = None
    eta: float = 999.0
    dist_to_stop: float = 999.0
    route: tuple[str, ...] = ()
    route_index: int = -1
    waiting_time: float = 0.0
    travel_time: float = 0.0
    first_seen_time: float = 0.0
    last_position: tuple[float, float] = (0.0, 0.0)
    last_progress_timestamp: float = 0.0
    green_stall_elapsed: float = 0.0
    last_best_dist: float = float("inf")
    actual_signal_char: str = ""
    link_is_green: bool = False
    emergency_status: str = "moving"  # moving | queued | waiting_priority | preempted | passing | blocked | invalid_route | arrived
    received_priority: bool = False
    priority_granted_time: float | None = None
    detection_time: float | None = None
    crossed_junction: bool = False
    crossed_junctions: set[str] = field(default_factory=set)
    blocked: bool = False
    blockage_reason: BlockageReason = BlockageReason.NONE
    blockage_duration: float = 0.0
    blocking_vehicle_id: str = ""
    blocking_vehicle_type: str = ""
    reroute_attempts: int = 0
    urgency: float = 1.0
    last_score: float = 0.0
    last_seen_time: float = 0.0
    route_changed: bool = False
    _target_key: str = ""
    _pending_detection_recorded: bool = False

    def to_telemetry(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "edge_id": self.current_edge,
            "lane_id": "",
            "next_junction": self.next_junction,
            "approach": self.approach,
            "movement": self.movement,
            "required_phase": self.required_phase,
            "eta": round(float(self.eta), 2),
            "dist_to_stop": round(float(self.dist_to_stop), 2),
            "speed": round(float(self.speed), 2),
            "wait_sec": round(float(self.waiting_time), 1),
            "travel_sec": round(float(self.travel_time), 1),
            "is_preempted": bool(self.received_priority and not self.blocked),
            "waiting_for_priority": bool(
                self.next_junction
                and self.eta <= EMERGENCY_CONFIG["eta_threshold_sec"]
                and not self.received_priority
                and not self.blocked
            ),
            "is_stalled": bool(self.blocked),
            "blocked": bool(self.blocked),
            "blockage_reason": self.blockage_reason.value,
            "actual_signal_char": self.actual_signal_char,
            "link_is_green": bool(self.link_is_green),
            "blocking_vehicle_id": self.blocking_vehicle_id,
            "blocking_vehicle_type": self.blocking_vehicle_type,
            "crossed_junction": bool(self.crossed_junction),
            "emergency_status": self.emergency_status,
            "status": (
                "stalled"
                if self.blocked
                else "preempted"
                if self.received_priority
                else "queued"
                if self.speed < 0.5
                else "moving"
            ),
        }


def _euclidean_dist(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


class EmergencyRegistry:
    """Tracks every active ambulance deterministically with blockage & route-change detection."""

    def __init__(
        self,
        config: EmergencyConfig | None = None,
        compat: MovementCompatibilityMatrix | None = None,
    ) -> None:
        self.cfg = config or EmergencyConfig()
        self.compat = compat or get_compatibility_matrix()
        self.records: dict[str, AmbulanceRecord] = {}
        self.removed_ids: list[str] = []
        self.blockage_events: list[dict[str, Any]] = []
        self.reroute_events: list[dict[str, Any]] = []
        self.route_change_events: list[dict[str, Any]] = []
        self.invalid_route_events: int = 0
        self.detection_to_priority_samples: list[float] = []
        self.total_blockage_sec: float = 0.0
        self._last_sim_time: float | None = None

    def reset(self) -> None:
        self.records.clear()
        self.removed_ids.clear()
        self.blockage_events.clear()
        self.reroute_events.clear()
        self.route_change_events.clear()
        self.invalid_route_events = 0
        self.detection_to_priority_samples.clear()
        self.total_blockage_sec = 0.0
        self._last_sim_time = None

    def update(
        self,
        env: Any | None,
        sim_time: float,
        ambulances_info: list[dict[str, Any]],
        outgoing_occ: dict[str, float] | None = None,
    ) -> dict[str, AmbulanceRecord]:
        dt = 0.0 if self._last_sim_time is None else max(0.0, sim_time - self._last_sim_time)
        self._last_sim_time = sim_time
        occ_map = outgoing_occ or {}

        info_by_id: dict[str, dict[str, Any]] = {
            str(a["id"]): a for a in ambulances_info if a.get("id")
        }
        traci = getattr(env, "_traci", None) if env is not None else None
        edge_map = getattr(env, "_edge_to_approach", {}) if env is not None else {}
        internal_to_j = getattr(env, "_internal_edge_to_junction", {}) if env is not None else {}
        tls_states = getattr(env, "_tls_states", {}) if env is not None else {}

        live_data: dict[str, dict[str, Any]] = {}
        if traci is not None:
            try:
                for vid in sorted(traci.vehicle.getIDList()):
                    if traci.vehicle.getTypeID(vid) != "ambulance":
                        continue
                    edge_id = str(traci.vehicle.getRoadID(vid))
                    lane_pos = float(traci.vehicle.getLanePosition(vid))
                    speed = float(traci.vehicle.getSpeed(vid))
                    pos = traci.vehicle.getPosition(vid)
                    pos_t = (float(pos[0]), float(pos[1]))
                    wait_t = float(traci.vehicle.getWaitingTime(vid))
                    route = tuple(str(e) for e in traci.vehicle.getRoute(vid))
                    r_idx = int(traci.vehicle.getRouteIndex(vid))
                    leader_info = None
                    try:
                        leader_info = traci.vehicle.getLeader(vid, self.cfg.leader_lookahead_m)
                    except Exception:
                        leader_info = None
                    leader_id = ""
                    leader_type = ""
                    leader_len = 0.0
                    leader_dist = float("inf")
                    if leader_info is not None and leader_info[0]:
                        leader_id = str(leader_info[0])
                        leader_dist = float(leader_info[1])
                        try:
                            leader_type = str(traci.vehicle.getTypeID(leader_id))
                            leader_len = float(traci.vehicle.getLength(leader_id))
                        except Exception:
                            leader_type = "unknown"
                    live_data[vid] = {
                        "edge_id": edge_id,
                        "lane_pos": lane_pos,
                        "speed": speed,
                        "pos": pos_t,
                        "wait_t": wait_t,
                        "route": route,
                        "r_idx": r_idx,
                        "leader_id": leader_id,
                        "leader_type": leader_type,
                        "leader_len": leader_len,
                        "leader_dist": leader_dist,
                    }
            except Exception:
                live_data.clear()

        # Fallback / supplement for unit tests or info-only callers
        for vid, ainfo in info_by_id.items():
            if vid not in live_data:
                live_data[vid] = {
                    "edge_id": str(ainfo.get("edge_id", "")),
                    "lane_pos": 0.0,
                    "speed": float(ainfo.get("speed", 0.0)),
                    "pos": (0.0, 0.0),
                    "wait_t": float(ainfo.get("waiting_time", 0.0)),
                    "route": tuple(ainfo.get("route", ())),
                    "r_idx": 0,
                    "leader_id": "",
                    "leader_type": "",
                    "leader_len": 0.0,
                    "leader_dist": float("inf"),
                }

        active_ids = set(live_data.keys())
        for stale_vid in list(self.records.keys()):
            if stale_vid not in active_ids:
                self.removed_ids.append(stale_vid)
                self.records.pop(stale_vid, None)

        for vid in sorted(active_ids):
            d = live_data[vid]
            ainfo = info_by_id.get(vid)
            is_new = vid not in self.records
            if is_new:
                rec = AmbulanceRecord(
                    id=vid,
                    first_seen_time=sim_time,
                    last_progress_timestamp=sim_time,
                    last_position=d["pos"],
                )
                self.records[vid] = rec
            else:
                rec = self.records[vid]

            prev_edge = rec.current_edge
            prev_next_j = rec.next_junction
            prev_route = rec.route
            prev_pos = rec.position

            rec.current_edge = d["edge_id"]
            rec.position = d["pos"]
            rec.speed = float(d["speed"])
            rec.route = d["route"]
            rec.route_index = int(d["r_idx"])
            rec.last_seen_time = sim_time
            rec.travel_time = max(0.0, sim_time - rec.first_seen_time)
            rec.route_changed = False

            # Detect route changes while active
            if not is_new and prev_route and rec.route and rec.route != prev_route:
                rec.route_changed = True
                self.route_change_events.append(
                    {"t": sim_time, "amb_id": vid, "prev_len": len(prev_route), "new_len": len(rec.route)}
                )

            # Detect entering/crossing a junction box
            in_junction = internal_to_j.get(rec.current_edge, "")
            rec.current_junction = in_junction
            if prev_edge.startswith(":") and not rec.current_edge.startswith(":"):
                crossed_j = internal_to_j.get(prev_edge, "")
                if crossed_j:
                    rec.crossed_junctions.add(crossed_j)
                    rec.crossed_junction = True
            elif in_junction:
                rec.crossed_junction = False

            # Populate next junction, movement, edge, link indices, ETA, dist_to_stop
            next_j = ""
            approach = ""
            movement = ""
            in_base = ""
            out_base = ""
            link_indices: tuple[int, ...] = ()
            req_phase: int | None = None
            eta = 999.0
            dist_to_stop = 999.0
            route_invalid = False

            if ainfo is not None:
                next_j = str(ainfo.get("next_junction", ""))
                approach = str(ainfo.get("approach", ""))
                movement = str(ainfo.get("movement", "through"))
                eta = float(ainfo.get("eta", 999.0))

            mapped = edge_map.get(rec.current_edge)
            if mapped is not None:
                mj, mdir, is_pocket, p_len, m_len = mapped
                if not next_j:
                    next_j = mj
                if not approach:
                    approach = mdir
                dist_to_stop = (
                    max(0.0, p_len - d["lane_pos"])
                    if is_pocket
                    else max(0.0, p_len + (m_len - d["lane_pos"]))
                )
                in_base = rec.current_edge[:-4] if rec.current_edge.endswith(".240") else rec.current_edge
            elif ainfo is not None:
                dist_to_stop = max(0.0, eta * max(rec.speed, 5.0))

            # Derive exact outgoing edge & SUMO link indices from route (skipping .240 continuation of in_base)
            if next_j and rec.route and 0 <= rec.route_index < len(rec.route):
                out_base = ""
                for scan_idx in range(rec.route_index + 1, len(rec.route)):
                    cand_r = rec.route[scan_idx]
                    cand_base = cand_r[:-4] if cand_r.endswith(".240") else cand_r
                    if in_base and cand_base == in_base:
                        continue
                    out_base = cand_base
                    break

                if in_base and out_base:
                    if traci is not None:
                        p_live, l_live = self.compat.resolve_phase_from_sumo(
                            traci, next_j, in_base, out_base
                        )
                    else:
                        p_live, l_live = None, ()
                    mspec = self.compat.get_movement(next_j, in_base, out_base)
                    if p_live is not None and l_live:
                        link_indices = l_live
                        req_phase = p_live
                        if mspec is not None:
                            movement = {"l": "left", "s": "through", "r": "right"}.get(
                                mspec.direction, movement or "through"
                            )
                    elif mspec is not None:
                        link_indices = mspec.link_indices
                        req_phase = mspec.phase_idx
                        movement = {"l": "left", "s": "through", "r": "right"}.get(
                            mspec.direction, movement or "through"
                        )
                    else:
                        route_invalid = True
            elif next_j and approach:
                req_phase = movement_to_phase(approach, movement or "through")

            # Reset per-target-junction tracking on transition to a new junction or route change
            target_key = f"{next_j}:{in_base}->{out_base}" if next_j else ""
            if target_key != rec._target_key or rec.route_changed:
                if prev_next_j and prev_next_j != next_j:
                    rec.crossed_junctions.add(prev_next_j)
                    rec.crossed_junction = True
                rec._target_key = target_key
                rec.received_priority = False
                rec.priority_granted_time = None
                rec.detection_time = sim_time if (next_j and eta <= self.cfg.eta_threshold_sec) else None
                rec._pending_detection_recorded = False
                rec.last_best_dist = dist_to_stop
                rec.last_progress_timestamp = sim_time
                rec.green_stall_elapsed = 0.0
                rec.blockage_duration = 0.0
                rec.blocked = False
                rec.blockage_reason = BlockageReason.NONE
                rec.blocking_vehicle_id = ""
                rec.blocking_vehicle_type = ""
            elif next_j and eta <= self.cfg.eta_threshold_sec and rec.detection_time is None:
                rec.detection_time = sim_time

            rec.next_junction = next_j
            rec.approach = approach
            rec.movement = movement
            rec.in_edge = in_base
            rec.out_edge = out_base
            rec.link_indices = link_indices
            rec.required_phase = req_phase
            rec.eta = eta
            rec.dist_to_stop = dist_to_stop

            # Check actual movement/progress over time
            moved_pos = _euclidean_dist(prev_pos, rec.position) if not is_new else 0.0
            if (
                rec.speed >= self.cfg.stall_speed_threshold
                or moved_pos >= self.cfg.min_progress_m
                or dist_to_stop <= rec.last_best_dist - self.cfg.min_progress_m
            ):
                rec.last_progress_timestamp = sim_time
                rec.last_best_dist = min(rec.last_best_dist, dist_to_stop)
                rec.last_position = rec.position
                rec.green_stall_elapsed = 0.0
                rec.blockage_duration = 0.0

            if dt > 0.0:
                if rec.speed < self.cfg.stall_speed_threshold:
                    rec.waiting_time += dt
                # Wait time decays gently? No — cumulative wait at episode level for accurate reporting.

            # Classify blockage state (7 categories)
            self._classify_blockage(
                rec=rec,
                sim_time=sim_time,
                dt=dt,
                route_invalid=route_invalid,
                d=d,
                tls_state=tls_states.get(next_j, ""),
                occ_map=occ_map,
                traci=traci,
            )

        return self.records

    def _classify_blockage(
        self,
        rec: AmbulanceRecord,
        sim_time: float,
        dt: float,
        route_invalid: bool,
        d: dict[str, Any],
        tls_state: str,
        occ_map: dict[str, float],
        traci: Any | None,
    ) -> None:
        if math.isnan(rec.speed) or math.isnan(rec.position[0]) or math.isnan(rec.position[1]):
            rec.blocked = True
            rec.blockage_reason = BlockageReason.STATE_ERROR
            rec.emergency_status = "blocked"
            rec.blockage_duration += dt
            self.total_blockage_sec += dt
            return

        if route_invalid:
            if rec.blockage_reason != BlockageReason.INVALID_ROUTE:
                self.invalid_route_events += 1
                self.blockage_events.append(
                    {"t": sim_time, "amb_id": rec.id, "junction": rec.next_junction, "reason": "invalid_route"}
                )
            rec.blocked = True
            rec.blockage_reason = BlockageReason.INVALID_ROUTE
            rec.emergency_status = "invalid_route"
            rec.blockage_duration += dt
            self.total_blockage_sec += dt
            if (
                self.cfg.reroute_enabled
                and traci is not None
                and rec.reroute_attempts < self.cfg.max_reroute_attempts
            ):
                try:
                    traci.vehicle.rerouteTraveltime(rec.id)
                    rec.reroute_attempts += 1
                    self.reroute_events.append(
                        {"t": sim_time, "amb_id": rec.id, "reason": "invalid_route"}
                    )
                except Exception:
                    pass
            return

        if rec.current_junction:
            # Inside junction box: passing!
            rec.blocked = False
            rec.blockage_reason = BlockageReason.NONE
            rec.emergency_status = "passing"
            rec.blocking_vehicle_id = ""
            rec.blocking_vehicle_type = ""
            return

        is_stationary = rec.speed < self.cfg.stall_speed_threshold
        sig_chars = [
            tls_state[i] for i in rec.link_indices if 0 <= i < len(tls_state)
        ] if (tls_state and rec.link_indices) else []
        rec.actual_signal_char = "".join(sig_chars)
        is_green = any(ch in ("G", "g") for ch in sig_chars)
        rec.link_is_green = is_green

        if is_stationary and is_green:
            rec.green_stall_elapsed += dt
        elif not is_stationary or not is_green:
            rec.green_stall_elapsed = 0.0

        out_occ = float(occ_map.get(rec.out_edge, 0.0)) if rec.out_edge else 0.0
        leader_id = str(d.get("leader_id", ""))
        leader_type = str(d.get("leader_type", ""))
        leader_len = float(d.get("leader_len", 0.0))
        leader_dist = float(d.get("leader_dist", float("inf")))
        is_large_leader = (
            bool(leader_id)
            and leader_dist < 25.0
            and (leader_type == "bus" or leader_len >= self.cfg.large_vehicle_len_m)
        )

        # NEVER mark an ambulance as blocked/stalled while waiting at a RED/yellow signal.
        if not is_green:
            rec.blocked = False
            rec.blocking_vehicle_id = ""
            rec.blocking_vehicle_type = ""
            if is_stationary:
                rec.blockage_reason = (
                    BlockageReason.SIGNAL_WAITING
                    if (rec.next_junction and rec.eta <= self.cfg.eta_threshold_sec)
                    else BlockageReason.NORMAL_WAITING
                )
                rec.emergency_status = "waiting_priority" if rec.eta <= self.cfg.eta_threshold_sec else "queued"
            else:
                rec.blockage_reason = BlockageReason.NONE
                rec.emergency_status = "preempted" if rec.received_priority else "moving"
            return

        if (
            out_occ >= self.cfg.spillback_occ_threshold
            and rec.dist_to_stop > self.cfg.spillback_dist_guard_m
            and is_stationary
            and rec.green_stall_elapsed >= self.cfg.stall_timeout_sec * 0.5
        ):
            rec.blocked = True
            rec.blockage_reason = BlockageReason.DOWNSTREAM_SPILLBACK
            rec.emergency_status = "blocked"
            rec.blockage_duration += dt
            self.total_blockage_sec += dt
            self.blockage_events.append(
                {
                    "t": sim_time,
                    "amb_id": rec.id,
                    "junction": rec.next_junction,
                    "reason": "downstream_spillback",
                    "out_occ": round(out_occ, 3),
                }
            )
            return

        if is_stationary and rec.green_stall_elapsed >= self.cfg.stall_timeout_sec:
            if is_large_leader:
                rec.blocked = True
                rec.blockage_reason = BlockageReason.BUS_OBSTRUCTION
                rec.blocking_vehicle_id = leader_id
                rec.blocking_vehicle_type = leader_type
                rec.emergency_status = "blocked"
                rec.blockage_duration += dt
                self.total_blockage_sec += dt
                self.blockage_events.append(
                    {
                        "t": sim_time,
                        "amb_id": rec.id,
                        "junction": rec.next_junction,
                        "reason": "bus_obstruction",
                        "leader_id": leader_id,
                    }
                )
                return
            rec.blocked = True
            rec.blockage_reason = BlockageReason.QUEUE_OBSTRUCTION
            rec.blocking_vehicle_id = leader_id
            rec.blocking_vehicle_type = leader_type
            rec.emergency_status = "blocked"
            rec.blockage_duration += dt
            self.total_blockage_sec += dt
            self.blockage_events.append(
                {
                    "t": sim_time,
                    "amb_id": rec.id,
                    "junction": rec.next_junction,
                    "reason": "queue_obstruction",
                    "leader_id": leader_id,
                }
            )
            return

        rec.blocked = False
        rec.blocking_vehicle_id = ""
        rec.blocking_vehicle_type = ""
        if is_stationary:
            rec.blockage_reason = BlockageReason.NORMAL_WAITING
            rec.emergency_status = "preempted" if rec.received_priority else "queued"
        else:
            rec.blockage_reason = BlockageReason.NONE
            rec.emergency_status = "preempted" if rec.received_priority else "moving"

    def record_priority_granted(self, vid: str, sim_time: float) -> None:
        rec = self.records.get(vid)
        if rec is None:
            return
        if not rec.received_priority:
            rec.received_priority = True
            rec.priority_granted_time = sim_time
            if rec.detection_time is not None and not rec._pending_detection_recorded:
                self.detection_to_priority_samples.append(max(0.0, sim_time - rec.detection_time))
                rec._pending_detection_recorded = True

    def telemetry(self) -> list[dict[str, Any]]:
        return [self.records[vid].to_telemetry() for vid in sorted(self.records.keys())]


@dataclass
class JunctionPreemptionFSM:
    """Explicit safety state machine for one signalized intersection."""

    junction_id: str
    state: PreemptionState = PreemptionState.IDLE
    target_phase: int | None = None
    active_amb_ids: list[str] = field(default_factory=list)
    waiting_amb_ids: list[str] = field(default_factory=list)
    start_time: float = 0.0
    state_entered_time: float = 0.0
    release_reason: str = ""
    cooldown_until: float = -1.0
    per_amb_cooldown: dict[str, float] = field(default_factory=dict)
    transition_log: list[tuple[float, str, str, str]] = field(default_factory=list)

    def reset(self) -> None:
        self.state = PreemptionState.IDLE
        self.target_phase = None
        self.active_amb_ids.clear()
        self.waiting_amb_ids.clear()
        self.start_time = 0.0
        self.state_entered_time = 0.0
        self.release_reason = ""
        self.cooldown_until = -1.0
        self.per_amb_cooldown.clear()
        self.transition_log.clear()

    def transition(self, new_state: PreemptionState, sim_time: float, reason: str = "") -> None:
        if new_state != self.state:
            self.transition_log.append((sim_time, self.state.value, new_state.value, reason))
            if len(self.transition_log) > 200:
                self.transition_log = self.transition_log[-100:]
            self.state = new_state
            self.state_entered_time = sim_time
            if reason:
                self.release_reason = reason


class EmergencyScheduler:
    """Multi-ambulance compatibility-aware priority scheduler with safety FSM."""

    def __init__(
        self,
        config: EmergencyConfig | None = None,
        compat: MovementCompatibilityMatrix | None = None,
    ) -> None:
        self.cfg = config or EmergencyConfig()
        self.compat = compat or get_compatibility_matrix()
        self.registry = EmergencyRegistry(config=self.cfg, compat=self.compat)
        self.fsms: dict[str, JunctionPreemptionFSM] = {
            j: JunctionPreemptionFSM(junction_id=j) for j in JUNCTIONS
        }
        # Counters for evaluation / diagnostics
        self.stall_releases: int = 0
        self.max_hold_releases: int = 0
        self.spillback_releases: int = 0
        self.cleared_releases: int = 0
        self.compatible_group_events: int = 0
        self.conflict_sequence_events: int = 0
        self.timeout_events: int = 0
        self.total_junction_steps: int = 0
        self.preempted_junction_steps: int = 0

    def reset(self) -> None:
        self.registry.reset()
        for fsm in self.fsms.values():
            fsm.reset()
        self.stall_releases = 0
        self.max_hold_releases = 0
        self.spillback_releases = 0
        self.cleared_releases = 0
        self.compatible_group_events = 0
        self.conflict_sequence_events = 0
        self.timeout_events = 0
        self.total_junction_steps = 0
        self.preempted_junction_steps = 0

    def _score_candidate(
        self, rec: AmbulanceRecord, is_active: bool
    ) -> float:
        inv_eta = 1.0 / max(rec.eta, 1.0)
        wait_c = min(rec.waiting_time, self.cfg.w_wait_cap_sec)
        dist_term = max(0.0, 1.0 - rec.dist_to_stop / 250.0)
        starv = self.cfg.w_starvation_boost if rec.waiting_time >= self.cfg.starvation_wait_sec else 0.0
        sticky = self.cfg.w_sticky if is_active else 0.0
        blocked_pen = self.cfg.w_blocked_penalty if rec.blocked else 0.0
        score = (
            self.cfg.w_urgency * rec.urgency
            + self.cfg.w_inv_eta * inv_eta
            + self.cfg.w_wait * wait_c
            + self.cfg.w_dist * dist_term
            + starv
            + sticky
            - blocked_pen
        )
        rec.last_score = score
        return score

    def _group_compatible(
        self, jid: str, winner: AmbulanceRecord, pool: list[AmbulanceRecord]
    ) -> list[AmbulanceRecord]:
        """Group winner with every other eligible ambulance compatible in SUMO's signal phase."""
        group = [winner]
        if winner.required_phase is None:
            return group
        win_spec = (
            self.compat.get_movement(jid, winner.in_edge, winner.out_edge)
            if (winner.in_edge and winner.out_edge)
            else None
        )
        for other in pool:
            if other.id == winner.id:
                continue
            if other.required_phase != winner.required_phase:
                continue
            oth_spec = (
                self.compat.get_movement(jid, other.in_edge, other.out_edge)
                if (other.in_edge and other.out_edge)
                else None
            )
            if win_spec is not None and oth_spec is not None:
                if self.compat.are_movements_compatible(jid, win_spec, oth_spec):
                    group.append(other)
            else:
                # Same safe contract phase (e.g., unit test without route edges)
                group.append(other)
        return group

    def schedule_step(
        self,
        env: Any | None,
        sim_time: float,
        info: dict[str, Any],
    ) -> dict[str, dict[str, Any]]:
        """Update registry, run per-junction safety FSM & scheduler, return active overrides."""
        ambulances_info = info.get("ambulances", [])
        cur_phases = info.get("current_phase", {})
        outgoing_occ = info.get("outgoing_occ", {})
        records = self.registry.update(env, sim_time, ambulances_info, outgoing_occ)

        # Group eligible requests per junction
        requests_by_j: dict[str, list[AmbulanceRecord]] = {j: [] for j in JUNCTIONS}
        for rec in records.values():
            if rec.next_junction not in requests_by_j:
                continue
            if rec.eta <= self.cfg.eta_threshold_sec or rec.current_junction == rec.next_junction:
                requests_by_j[rec.next_junction].append(rec)

        overrides: dict[str, dict[str, Any]] = {}
        for jid in JUNCTIONS:
            fsm = self.fsms[jid]
            cur_phase = int(cur_phases.get(jid, 0))
            cands = requests_by_j[jid]
            cand_by_id = {r.id: r for r in cands}

            # Prune expired per-ambulance cooldowns
            for aid in list(fsm.per_amb_cooldown.keys()):
                if sim_time >= fsm.per_amb_cooldown[aid]:
                    fsm.per_amb_cooldown.pop(aid, None)

            # Check release conditions for active FSM
            if fsm.state in (
                PreemptionState.REQUESTED,
                PreemptionState.CLEARANCE,
                PreemptionState.EMERGENCY_GREEN,
                PreemptionState.AMBULANCE_PASSING,
            ):
                hold_elapsed = sim_time - fsm.start_time
                still_active = [cand_by_id[aid] for aid in fsm.active_amb_ids if aid in cand_by_id]
                healthy_active = [
                    r for r in still_active if not r.blocked and sim_time >= fsm.per_amb_cooldown.get(r.id, -1.0)
                ]
                blocked_active = [r for r in still_active if r.blocked]

                # Mark newly blocked ambulances with per-ambulance cooldown (never block the whole junction!)
                for br in blocked_active:
                    fsm.per_amb_cooldown[br.id] = sim_time + self.cfg.blocked_amb_cooldown_sec
                    if br.blockage_reason == BlockageReason.DOWNSTREAM_SPILLBACK:
                        self.spillback_releases += 1
                    else:
                        self.stall_releases += 1

                if hold_elapsed >= self.cfg.max_hold_sec:
                    self.max_hold_releases += 1
                    self.timeout_events += 1
                    fsm.cooldown_until = sim_time + self.cfg.max_hold_cooldown_sec
                    fsm.transition(PreemptionState.RELEASE, sim_time, "max_hold")
                    fsm.transition(PreemptionState.NORMAL_CONTROL, sim_time, "max_hold_cooldown")
                    fsm.active_amb_ids.clear()
                    fsm.target_phase = None
                elif not healthy_active:
                    if not still_active:
                        self.cleared_releases += 1
                        reason = "cleared"
                        if self.cfg.cleared_cooldown_sec > 0.0:
                            fsm.cooldown_until = sim_time + self.cfg.cleared_cooldown_sec
                    else:
                        reason = (
                            "spillback"
                            if all(r.blockage_reason == BlockageReason.DOWNSTREAM_SPILLBACK for r in blocked_active)
                            else "stall_escape"
                        )
                    fsm.transition(PreemptionState.RELEASE, sim_time, reason)
                    fsm.transition(PreemptionState.IDLE, sim_time, "ready")
                    fsm.active_amb_ids.clear()
                    fsm.target_phase = None

            # If in max-hold fairness cooldown, wait until cooldown expires
            if fsm.state == PreemptionState.NORMAL_CONTROL:
                if sim_time >= fsm.cooldown_until:
                    fsm.transition(PreemptionState.IDLE, sim_time, "cooldown_expired")
                else:
                    fsm.waiting_amb_ids = sorted(cand_by_id.keys())
                    continue

            # Build eligible unblocked pool not on per-ambulance cooldown.
            # If ALL approaching ambulances are on cooldown/blocked, do not drop to STANDBY while waiting requests exist.
            eligible = [
                r
                for r in cands
                if not r.blocked
                and r.required_phase is not None
                and sim_time >= fsm.per_amb_cooldown.get(r.id, -1.0)
            ]
            if not eligible:
                fallback = [r for r in cands if r.required_phase is not None and r.blockage_reason != BlockageReason.INVALID_ROUTE]
                if fallback:
                    eligible = fallback

            if not eligible:
                if fsm.state != PreemptionState.IDLE:
                    fsm.transition(PreemptionState.RELEASE, sim_time, "no_eligible")
                    fsm.transition(PreemptionState.IDLE, sim_time, "no_eligible")
                fsm.active_amb_ids.clear()
                fsm.waiting_amb_ids = sorted(r.id for r in cands if r.blocked)
                fsm.target_phase = None
                continue

            # Evaluate candidate compatible groups and pick highest-priority group
            active_set = set(fsm.active_amb_ids)
            best_group: list[AmbulanceRecord] = []
            best_group_score = float("-inf")
            for cand in eligible:
                grp = self._group_compatible(jid, cand, eligible)
                # Score = best member + bonus for compatible simultaneous service
                member_scores = [self._score_candidate(m, m.id in active_set) for m in grp]
                grp_score = max(member_scores) + self.cfg.w_compatible_bonus * (len(grp) - 1)
                if grp_score > best_group_score:
                    best_group_score = grp_score
                    best_group = grp

            if not best_group:
                continue

            winner = best_group[0]
            target_phase = int(winner.required_phase)  # type: ignore[arg-type]
            group_ids = sorted(r.id for r in best_group)
            waiting_ids = sorted(r.id for r in cands if r.id not in group_ids)

            if len(group_ids) >= 2:
                self.compatible_group_events += 1
            if waiting_ids and any(r.required_phase != target_phase for r in eligible if r.id in waiting_ids):
                self.conflict_sequence_events += 1

            # Advance FSM state accurately based on actual SUMO phase and vehicle crossing state
            is_new_lock = not bool(active_set.intersection(group_ids)) or fsm.target_phase != target_phase
            if is_new_lock:
                fsm.start_time = sim_time
                fsm.transition(PreemptionState.REQUESTED, sim_time, "new_request")

            fsm.target_phase = target_phase
            fsm.active_amb_ids = group_ids
            fsm.waiting_amb_ids = waiting_ids

            if cur_phase != target_phase:
                fsm.transition(PreemptionState.CLEARANCE, sim_time, f"switch_to_p{target_phase}")
            elif any(r.current_junction == jid or r.dist_to_stop < 12.0 for r in best_group):
                fsm.transition(PreemptionState.AMBULANCE_PASSING, sim_time, "passing_stop_line")
            else:
                fsm.transition(PreemptionState.EMERGENCY_GREEN, sim_time, "holding_green")

            for aid in group_ids:
                self.registry.record_priority_granted(aid, sim_time)

            overrides[jid] = {
                "junction_id": jid,
                "phase_id": target_phase,
                "desired_phase": target_phase,
                "target_amb_id": group_ids[0],
                "ambulance_id": group_ids[0],
                "compatible_amb_ids": group_ids,
                "waiting_amb_ids": waiting_ids,
                "fsm_state": fsm.state.value,
                "hold_elapsed_sec": round(max(0.0, sim_time - fsm.start_time), 1),
                "eta": round(min(r.eta for r in best_group), 2),
                "reason": (
                    "compatible_group"
                    if len(group_ids) >= 2
                    else "held_priority"
                    if waiting_ids
                    else "approaching"
                ),
            }

        self.total_junction_steps += len(JUNCTIONS)
        self.preempted_junction_steps += len(overrides)
        return overrides

    def preempted_junctions_details(self, sim_time: float) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for jid in JUNCTIONS:
            fsm = self.fsms[jid]
            if fsm.state in (
                PreemptionState.REQUESTED,
                PreemptionState.CLEARANCE,
                PreemptionState.EMERGENCY_GREEN,
                PreemptionState.AMBULANCE_PASSING,
            ) and fsm.target_phase is not None:
                out.append(
                    {
                        "junction_id": jid,
                        "phase_id": int(fsm.target_phase),
                        "target_amb_id": fsm.active_amb_ids[0] if fsm.active_amb_ids else "",
                        "compatible_amb_ids": list(fsm.active_amb_ids),
                        "waiting_amb_ids": list(fsm.waiting_amb_ids),
                        "fsm_state": fsm.state.value,
                        "hold_elapsed_sec": round(max(0.0, sim_time - fsm.start_time), 1),
                        "reason": fsm.release_reason or "approaching",
                    }
                )
        return out

    def diagnostics(self) -> dict[str, Any]:
        d2p = self.registry.detection_to_priority_samples
        return {
            "stall_releases": int(self.stall_releases),
            "max_hold_releases": int(self.max_hold_releases),
            "spillback_releases": int(self.spillback_releases),
            "cleared_releases": int(self.cleared_releases),
            "compatible_group_events": int(self.compatible_group_events),
            "conflict_sequence_events": int(self.conflict_sequence_events),
            "timeout_events": int(self.timeout_events),
            "invalid_route_events": int(self.registry.invalid_route_events),
            "blockage_events": len(self.registry.blockage_events),
            "total_blockage_sec": round(float(self.registry.total_blockage_sec), 2),
            "route_change_events": len(self.registry.route_change_events),
            "reroute_events": len(self.registry.reroute_events),
            "detection_to_priority_sec": round(sum(d2p) / len(d2p), 3) if d2p else 0.0,
            "preempted_junction_frac": round(
                self.preempted_junction_steps / max(1, self.total_junction_steps), 4
            ),
        }
