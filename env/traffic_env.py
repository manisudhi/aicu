"""Core 6-junction SUMO multi-agent RL traffic environment (AICUXORA PS-03)."""

from __future__ import annotations

import json
import random
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Callable

import numpy as np

from env.config import (
    ACTUATED_DETECTOR_GAP,
    ACTUATED_FREQ,
    ACTUATED_MAX_GAP,
    ACTUATED_PASSING_TIME,
    ALL_RED_DURATION,
    APPROACH_ORDER,
    DEFAULT_HORIZON,
    DEFAULT_PASSENGERS,
    DEMAND_MANIFEST_PATH,
    FREE_SPEED_DEFAULT,
    INDICATOR_ZONE_M,
    JUNCTIONS,
    LATERAL_RESOLUTION,
    MAX_GREEN,
    MIN_GREEN,
    MIN_PREEMPT_GREEN,
    NET_PATH,
    NUM_PHASES,
    OBS_DIM,
    PCU_PER_METER_PER_LANE,
    PCU_VALUES,
    ROOT,
    STATE_DIM,
    STEP_DURATION,
    SUMO_STEP_LENGTH,
    TIME_TO_TELEPORT,
    TLS_PHASES_PATH,
    VEHICLE_LENGTH_DEFAULT,
    YELLOW_DURATION,
)
from env.metrics import MetricsTracker
from env.observation import VehicleSample, build_observations_and_state
from env.reward import (
    accumulate_second_rewards,
    finalize_step_rewards,
    init_reward_accumulators,
)

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.make_demand import (  # noqa: E402
    _build_route_table,
    generate_route_file,
)
from scripts.sumo_setup import (  # noqa: E402
    ensure_sumo_tools_on_path,
    get_binary,
    import_traci,
)

ensure_sumo_tools_on_path()
import sumolib  # type: ignore  # noqa: E402

__all__ = ["TrafficEnv", "OBS_DIM", "STATE_DIM"]

_DIR_MAP = {"l": "left", "s": "through", "r": "right", "L": "left", "R": "right"}


def _direction_from_delta(dx: float, dy: float) -> str:
    """Return cardinal approach direction (N/E/S/W) from junction toward upstream node."""
    if abs(dx) >= abs(dy):
        return "E" if dx > 0 else "W"
    return "N" if dy > 0 else "S"


def _parse_route_metadata(route_path: Path) -> dict[str, tuple[float, str, str]]:
    """Parse (depart_t, vtype_id, first_edge_id) for all vehicles in a .rou.xml file."""
    meta: dict[str, tuple[float, str, str]] = {}
    tree = ET.parse(route_path)
    root = tree.getroot()
    for veh in root.findall("vehicle"):
        vid = veh.attrib["id"]
        depart_t = float(veh.attrib.get("depart", "0.0"))
        vtype = veh.attrib.get("type", "car")
        route_el = veh.find("route")
        first_edge = ""
        if route_el is not None:
            edges = route_el.attrib.get("edges", "").split()
            if edges:
                first_edge = edges[0]
        meta[vid] = (depart_t, vtype, first_edge)
    return meta


class TrafficEnv:
    """Synchronized 6-agent SUMO environment with fixed 5 s decision steps.

    Fixed Contract #3:
        env = TrafficEnv(scenario, seed, gui=False)
        obs, info = env.reset()
        obs, rewards, done, info = env.step(actions)
        state = env.global_state()
    """

    OBS_DIM = OBS_DIM
    STATE_DIM = STATE_DIM

    def __init__(
        self,
        scenario: str = "mixed",
        seed: int = 0,
        gui: bool = False,
        horizon: int | None = DEFAULT_HORIZON,
        split: str = "train",
        reward_mode: str = "mixed",
        beta: float = 0.8,
        sumo_warnings: bool = False,
        sublane: bool | str = False,
    ) -> None:
        self.scenario = scenario
        self.seed = int(seed)
        self.gui = bool(gui)
        self.horizon = horizon
        self.split = split
        self.reward_mode = reward_mode
        self.beta = float(beta)
        self.sumo_warnings = bool(sumo_warnings)

        self._traci = None
        self._backend: str = ""
        self._started: bool = False
        self._actuated_mode: bool = False
        self._manual_priority: set[str] = set()
        self._tick_callback: Callable[[TrafficEnv], Any] | None = None

        self._sim_time: float = 0.0
        self._current_phase: dict[str, int] = {j: 0 for j in JUNCTIONS}
        self._time_in_phase: dict[str, float] = {j: 0.0 for j in JUNCTIONS}
        self._preemption: dict[str, bool] = {j: False for j in JUNCTIONS}
        self._tls_states: dict[str, str] = {}
        self._prev_amb_eta: dict[str, tuple[str, float]] = {}
        self._spawn_rng = random.Random(f"spawn:{scenario}:{seed}")
        self._dyn_amb_counter: int = 0
        self._pending_spawns: list[dict[str, Any]] = []
        self._base_vtype_dynamics: dict[str, tuple[float, float]] = {}
        self.collision_total: int = 0

        self._pax_by_vtype: dict[str, float] = dict(DEFAULT_PASSENGERS)
        self._veh_meta: dict[str, tuple[float, str, str]] = {}
        self._last_obs: dict[str, np.ndarray] = {}
        self._last_state: np.ndarray = np.zeros(STATE_DIM, dtype=np.float32)
        self._last_outgoing_occ: dict[str, float] = {}
        self._last_link_pax: dict[str, float] = {}
        self._last_vehicles: list[VehicleSample] = []
        self._last_right_turn_vids: set[str] = set()
        self._last_indicators: dict[str, str] = {}
        self._last_left_turn_vids: set[str] = set()
        self._last_straight_vids: set[str] = set()
        self._amb_handoffs: dict[str, tuple[str, str, float]] = {}
        self._metrics = MetricsTracker()

        self.mode = sublane
        self.corridor = None
        self.clearance = None
        if sublane:
            from env.sublane import MODEL
            self.clearance = np.asarray(json.loads(MODEL.read_text())["weights"])
        self.horizon_hold: bool = False
        self._spawns_frozen: bool = False
        self._static_spawns_frozen: bool = False
        self._cross_section = {}
        self._load_network_metadata()

    def _load_network_metadata(self) -> None:
        self._tls_meta = json.loads(TLS_PHASES_PATH.read_text(encoding="utf-8"))
        self._neighbors: dict[str, dict[str, str | None]] = self._tls_meta["neighbors"]
        self._tls_data: dict[str, dict] = self._tls_meta["tls"]

        net = sumolib.net.readNet(str(NET_PATH))
        self._net = net
        self._route_table = _build_route_table(net)
        self._route_keys = sorted(self._route_table.keys())

        # Edge geometries and lookup maps
        self._junction_approaches: dict[str, dict[str, dict]] = {j: {} for j in JUNCTIONS}
        self._junction_out_edges: dict[str, dict[str, str]] = {j: {} for j in JUNCTIONS}
        self._edge_to_approach: dict[str, tuple[str, str, bool, float, float]] = {}
        self._entry_edge_to_junction: dict[str, str] = {}
        self._out_edge_lengths: dict[str, float] = {}
        self._out_edge_lanes: dict[str, int] = {}
        self._internal_edge_to_junction: dict[str, str] = {}
        self._turn_dir_map: dict[tuple[str, str], str] = {}  # (in_base, out_base) -> left/through/right
        self._lane_free_speed: dict[str, float] = {}
        self._edge_free_speed: dict[str, float] = {}

        for edge in net.getEdges():
            eid = edge.getID()
            if edge.isSpecial():
                for jid in JUNCTIONS:
                    if eid.startswith(f":{jid}_"):
                        self._internal_edge_to_junction[eid] = jid
                        break
                continue
            spd = float(edge.getSpeed())
            self._edge_free_speed[eid] = spd
            width = sum(l.getWidth() for l in edge.getLanes())
            offset = 0.
            for lane in edge.getLanes():
                self._cross_section[lane.getID()] = (offset + lane.getWidth()/2, width)
                offset += lane.getWidth()
                self._lane_free_speed[lane.getID()] = float(lane.getSpeed())

        # Build incoming/outgoing mappings for each junction
        internal_links: list[str] = []
        link_capacities: dict[str, float] = {}
        for jid in JUNCTIONS:
            node = net.getNode(jid)
            jx, jy = node.getCoord()

            for in_edge in node.getIncoming():
                if in_edge.isSpecial():
                    continue
                eid = in_edge.getID()
                if eid.endswith(".240"):
                    pocket_edge = in_edge
                    main_id = eid[:-4]
                    main_edge = net.getEdge(main_id)
                else:
                    pocket_edge = in_edge
                    main_id = eid
                    main_edge = in_edge
                mx, my = main_edge.getFromNode().getCoord()
                app_dir = _direction_from_delta(mx - jx, my - jy)

                pocket_len = float(pocket_edge.getLength()) if pocket_edge != main_edge else 0.0
                main_len = float(main_edge.getLength())
                pocket_lanes = max(1, int(round(sum(l.getWidth() for l in pocket_edge.getLanes()) / 3.5))) if pocket_edge != main_edge else 0
                main_lanes = max(1, int(round(sum(l.getWidth() for l in main_edge.getLanes()) / 3.5)))

                self._junction_approaches[jid][app_dir] = {
                    "pocket_edge": pocket_edge.getID(),
                    "main_edge": main_id,
                    "pocket_len": pocket_len,
                    "main_len": main_len,
                    "total_len": main_len + pocket_len,
                    "pocket_lanes": pocket_lanes,
                    "main_lanes": main_lanes,
                }
                if pocket_edge != main_edge:
                    self._edge_to_approach[pocket_edge.getID()] = (
                        jid,
                        app_dir,
                        True,
                        pocket_len,
                        main_len,
                    )
                self._edge_to_approach[main_id] = (
                    jid,
                    app_dir,
                    False,
                    pocket_len,
                    main_len,
                )

                from_node_id = main_edge.getFromNode().getID()
                if from_node_id not in JUNCTIONS:
                    self._entry_edge_to_junction[main_id] = jid
                else:
                    if main_id not in internal_links:
                        internal_links.append(main_id)
                    cap = (
                        main_len * main_lanes + pocket_len * pocket_lanes
                    ) * PCU_PER_METER_PER_LANE
                    link_capacities[main_id] = max(1.0, cap)

            for out_edge in node.getOutgoing():
                if out_edge.isSpecial():
                    continue
                oid = out_edge.getID()
                tx, ty = out_edge.getToNode().getCoord()
                app_dir = _direction_from_delta(tx - jx, ty - jy)
                self._junction_out_edges[jid][app_dir] = oid
                self._out_edge_lengths[oid] = float(out_edge.getLength())
                out_eff_lanes = max(1, int(round(sum(l.getWidth() for l in out_edge.getLanes()) / 3.5)))
                self._out_edge_lanes[oid] = out_eff_lanes
                if oid not in link_capacities:
                    link_capacities[oid] = max(
                        1.0,
                        float(out_edge.getLength())
                        * out_eff_lanes
                        * PCU_PER_METER_PER_LANE,
                    )

        internal_links.sort()
        self._internal_links: tuple[str, ...] = tuple(internal_links)
        self._link_capacities = link_capacities

        # Build TLS outgoing edge lists, turn direction lookup, and phase->movements map
        self._tls_link_out_edges: dict[str, list[str]] = {}
        self._phase_links: dict[str, dict[int, list[tuple[str, str, str]]]] = {
            j: {p: [] for p in range(NUM_PHASES)} for j in JUNCTIONS
        }
        for jid in JUNCTIONS:
            meta = self._tls_data[jid]
            links = meta["links"]
            outs: list[str] = []
            seen_pair_per_phase: dict[int, set[tuple[str, str]]] = {
                p: set() for p in range(NUM_PHASES)
            }
            for item in links:
                from_edge = item["from_lane"].rsplit("_", 1)[0]
                to_edge = item["to_lane"].rsplit("_", 1)[0]
                in_base = from_edge[:-4] if from_edge.endswith(".240") else from_edge
                out_base = to_edge[:-4] if to_edge.endswith(".240") else to_edge
                d = item["direction"]
                self._turn_dir_map[(in_base, out_base)] = _DIR_MAP.get(d, "through")
                outs.append(out_base)

                idx = int(item["index"])
                for p in (4, 5, 6, 7):
                    if meta["green_states"][str(p)][idx] in ("G", "g"):
                        pair = (from_edge, out_base)
                        if pair not in seen_pair_per_phase[p]:
                            seen_pair_per_phase[p].add(pair)
                            self._phase_links[jid][p].append((in_base, out_base, d))
            self._tls_link_out_edges[jid] = outs

        # Map green state string -> phase idx per junction for actuated mode sync
        self._state_to_phase: dict[str, dict[str, int]] = {}
        for jid in JUNCTIONS:
            self._state_to_phase[jid] = {
                self._tls_data[jid]["green_states"][str(p)]: p for p in range(NUM_PHASES)
            }

    @property
    def sim_time(self) -> float:
        return self._sim_time

    @property
    def neighbors(self) -> dict[str, dict[str, str | None]]:
        return self._neighbors

    @property
    def phase_links(self) -> dict[str, dict[int, list[tuple[str, str, str]]]]:
        return self._phase_links

    def set_tick_callback(self, fn: Callable[[TrafficEnv], Any] | None) -> None:
        """Register callback fn(env) invoked after EVERY SUMO simulation step."""
        self._tick_callback = fn

    def set_preemption(self, junction: str, active: bool) -> None:
        """Hold current phase valid past max_green when active (safety timers still apply)."""
        if junction not in self._preemption:
            raise KeyError(f"Unknown junction: {junction}")
        self._preemption[junction] = bool(active)

    def _resolve_route_file(self, scenario: str, seed: int, split: str) -> Path:
        if self.mode in ("randomized", "graph_randomized") and split == "train" and seed in range(4):
            return ROOT/"sumo_net/tmp/randomized"/f"{scenario}_{seed}.rou.xml"
        if split == "stress":
            return ROOT / "sumo_net/demand/stress" / f"{scenario}_{seed}.rou.xml"
        if scenario == "peak":
            peak_path = ROOT / "sumo_net" / "demand" / "peak" / f"peak_seed{seed}.rou.xml"
            if peak_path.exists():
                return peak_path
        if split == "multi_amb" or scenario.startswith("amb_"):
            ma_path = ROOT / "sumo_net" / "demand" / "multi_amb" / f"{scenario}_seed{seed}.rou.xml"
            if ma_path.exists():
                return ma_path
        manifest = json.loads(DEMAND_MANIFEST_PATH.read_text(encoding="utf-8"))
        split_files = manifest.get("files", {}).get(split, {})
        entry = split_files.get(scenario, {}).get(str(seed))
        if entry is not None:
            path = ROOT / entry["path"]
            if path.exists():
                return path
        # Fallback: generate deterministically into gitignored sumo_net/tmp/
        tmp_dir = ROOT / "sumo_net" / "tmp"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        out_path = tmp_dir / f"{split}_{scenario}_seed{seed}.rou.xml"
        dur = max(DEFAULT_HORIZON, int(self.horizon) if self.horizon else DEFAULT_HORIZON)
        generate_route_file(scenario, seed, out_path, self._route_table, duration_sec=dur)
        return out_path

    def _install_actuated_program(self) -> None:
        """Install an actuated TLS program (programID='actuated') with identical 4 phases."""
        tc = self._traci.constants
        for jid in JUNCTIONS:
            meta = self._tls_data[jid]
            phases = []
            for p in (4, 5, 6, 7):
                phases.append(
                    self._traci.trafficlight.Phase(
                        float(MIN_GREEN),
                        meta["green_states"][str(p)],
                        float(MIN_GREEN),
                        float(MAX_GREEN),
                    )
                )
                phases.append(
                    self._traci.trafficlight.Phase(
                        float(YELLOW_DURATION),
                        meta["yellow_states"][str(p)],
                        float(YELLOW_DURATION),
                        float(YELLOW_DURATION),
                    )
                )
                phases.append(
                    self._traci.trafficlight.Phase(
                        float(ALL_RED_DURATION),
                        meta["all_red"],
                        float(ALL_RED_DURATION),
                        float(ALL_RED_DURATION),
                    )
                )
            logic = self._traci.trafficlight.Logic(
                "actuated",
                tc.TRAFFICLIGHT_TYPE_ACTUATED,
                0,
                phases,
            )
            logic.subParameter = {
                "max-gap": str(ACTUATED_MAX_GAP),
                "detector-gap": str(ACTUATED_DETECTOR_GAP),
                "passing-time": str(ACTUATED_PASSING_TIME),
                "freq": str(ACTUATED_FREQ),
            }
            self._traci.trafficlight.setProgramLogic(jid, logic)

    def set_sumo_actuated(self, enabled: bool) -> None:
        """Hand TLS control to SUMO's actuated program or reclaim manual control."""
        if not self._started:
            self._actuated_mode = bool(enabled)
            return
        target = bool(enabled)
        if target == self._actuated_mode:
            return
        self._manual_priority.clear()
        self._actuated_mode = target
        if target:
            for jid in JUNCTIONS:
                self._traci.trafficlight.setProgram(jid, "actuated")
                # Start actuated at the junction's current green phase index
                sumo_idx = int(self._tls_data[jid]["sumo_phase_indices"][str(self._current_phase[jid])])
                self._traci.trafficlight.setPhase(jid, sumo_idx)
        else:
            for jid in JUNCTIONS:
                state = self._traci.trafficlight.getRedYellowGreenState(jid)
                matched = self._state_to_phase[jid].get(state)
                if matched is not None:
                    self._current_phase[jid] = matched
                # Re-assert manual control via static state override
                g_state = self._tls_data[jid]["green_states"][str(self._current_phase[jid])]
                self._traci.trafficlight.setProgram(jid, "0")
                self._traci.trafficlight.setRedYellowGreenState(jid, g_state)
                self._tls_states[jid] = g_state
                self._time_in_phase[jid] = 0.0

    def _compute_action_mask(self, jid: str) -> list[bool]:
        t_in = self._time_in_phase[jid]
        cur = self._current_phase[jid]
        min_g = float(MIN_PREEMPT_GREEN if self._preemption[jid] else MIN_GREEN)
        if t_in < min_g:
            return [i == cur for i in range(NUM_PHASES)]
        if t_in >= float(MAX_GREEN) and not self._preemption[jid]:
            return [i != cur for i in range(NUM_PHASES)]
        return [True] * NUM_PHASES

    def _collect_vehicles_and_rights(self) -> tuple[list[VehicleSample], set[str], list[dict[str, Any]]]:
        """Single TraCI pass per second to gather vehicle states, right-turners, and ambulances."""
        samples: list[VehicleSample] = []
        right_turn_vids: set[str] = set()
        ambulances: list[dict[str, Any]] = []

        for vid in self._traci.vehicle.getIDList():
            edge_id = self._traci.vehicle.getRoadID(vid)
            lane_id = self._traci.vehicle.getLaneID(vid)
            if not lane_id:
                continue
            lane_idx = int(self._traci.vehicle.getLaneIndex(vid))
            lane_pos = float(self._traci.vehicle.getLanePosition(vid))
            speed = float(self._traci.vehicle.getSpeed(vid))
            wait_t = float(self._traci.vehicle.getWaitingTime(vid))
            vtype = self._traci.vehicle.getTypeID(vid)
            fs = self._lane_free_speed.get(lane_id, self._edge_free_speed.get(edge_id, FREE_SPEED_DEFAULT))
            pax = self._pax_by_vtype.get(vtype, 1.0)
            pcu = PCU_VALUES.get(vtype, 1.0)
            is_amb = vtype == "ambulance"

            samples.append(
                VehicleSample(
                    vid=vid,
                    vtype=vtype,
                    edge_id=edge_id,
                    lane_id=lane_id,
                    lane_idx=lane_idx,
                    lane_pos=lane_pos,
                    speed=speed,
                    waiting_time=wait_t,
                    free_speed=fs,
                    passengers=pax,
                    pcu=pcu,
                    is_ambulance=is_amb,
                )
            )

            # Determine next turn movement for vehicles on incoming approaches or ambulances
            if is_amb or (edge_id in self._edge_to_approach):
                route = self._traci.vehicle.getRoute(vid)
                r_idx = int(self._traci.vehicle.getRouteIndex(vid))
                if 0 <= r_idx < len(route) - 1:
                    cur_r = route[r_idx]
                    cur_base = cur_r[:-4] if cur_r.endswith(".240") else cur_r
                    nxt_base = ""
                    for scan_idx in range(r_idx + 1, len(route)):
                        cand_r = route[scan_idx]
                        cand_base = cand_r[:-4] if cand_r.endswith(".240") else cand_r
                        if cand_base == cur_base:
                            continue
                        nxt_base = cand_base
                        break
                    movement = self._turn_dir_map.get((cur_base, nxt_base), "through") if nxt_base else "through"
                    mapped_ind = self._edge_to_approach.get(edge_id)
                    if mapped_ind is not None:
                        jid, app_dir, is_pocket, p_len, m_len = mapped_ind
                        dist_ind = (
                            max(0.0, p_len - lane_pos)
                            if is_pocket
                            else max(0.0, p_len + (m_len - lane_pos))
                        )
                        if dist_ind <= INDICATOR_ZONE_M:
                            if movement == "right":
                                right_turn_vids.add(vid)
                                self._last_indicators[vid] = "r"
                            elif movement == "left":
                                self._last_left_turn_vids.add(vid)
                                self._last_indicators[vid] = "l"
                            else:
                                self._last_straight_vids.add(vid)
                                self._last_indicators[vid] = ""
                        else:
                            self._last_indicators[vid] = ""
                            movement = "through"
                    if is_amb:
                        mapped = mapped_ind
                        if mapped is not None:
                            jid, app_dir, is_pocket, p_len, m_len = mapped
                            dist = (
                                max(0.0, p_len - lane_pos)
                                if is_pocket
                                else max(0.0, p_len + (m_len - lane_pos))
                            )
                            eta = dist / max(speed, fs * 0.5, 5.0)
                            self._amb_handoffs[vid] = (jid, app_dir, float(eta))
                            ambulances.append(
                                {
                                    "id": vid,
                                    "next_junction": jid,
                                    "approach": app_dir,
                                    "movement": movement if dist <= INDICATOR_ZONE_M else "through",
                                    "eta": round(float(eta), 3),
                                    "indicator": self._last_indicators.get(vid, ""),
                                    "in_indicator_zone": dist <= INDICATOR_ZONE_M,
                                }
                            )
                elif is_amb:
                    mapped = self._edge_to_approach.get(edge_id)
                    if mapped is not None:
                        jid, app_dir, is_pocket, p_len, m_len = mapped
                        dist = (
                            max(0.0, p_len - lane_pos)
                            if is_pocket
                            else max(0.0, p_len + (m_len - lane_pos))
                        )
                        eta = dist / max(speed, fs * 0.5, 5.0)
                        ambulances.append(
                            {
                                "id": vid,
                                "next_junction": jid,
                                "approach": app_dir,
                                "movement": "through",
                                "eta": round(float(eta), 3),
                            }
                        )
        return samples, right_turn_vids, ambulances

    def _pending_counts_by_junction(self, pending_ids: tuple[str, ...] | list[str]) -> dict[str, int]:
        counts: dict[str, int] = {}
        for vid in pending_ids:
            meta = self._veh_meta.get(vid)
            if meta is None:
                continue
            entry_edge = meta[2]
            jid = self._entry_edge_to_junction.get(entry_edge)
            if jid is not None:
                counts[jid] = counts.get(jid, 0) + 1
        return counts

    def _compute_phase_pressures(self) -> dict[str, list[float]]:
        """Compute Varaiya max-pressure (upstream - turn-weighted downstream PCU) per phase."""
        up_tl: dict[tuple[str, str], float] = {}
        up_r: dict[tuple[str, str], float] = {}
        link_pcu: dict[str, float] = {}

        for v in self._last_vehicles:
            if v.edge_id.startswith(":"):
                continue
            base_edge = v.edge_id[:-4] if v.edge_id.endswith(".240") else v.edge_id
            link_pcu[base_edge] = link_pcu.get(base_edge, 0.0) + v.pcu
            mapped = self._edge_to_approach.get(v.edge_id)
            if mapped is None:
                continue
            jid, _, _, _, _ = mapped
            is_right = v.vid in self._last_right_turn_vids
            key = (jid, base_edge)
            if is_right:
                up_r[key] = up_r.get(key, 0.0) + v.pcu
            else:
                up_tl[key] = up_tl.get(key, 0.0) + v.pcu

        pressures: dict[str, list[float]] = {}
        for jid in JUNCTIONS:
            scores = [0.0] * NUM_PHASES
            for p in (4, 5, 6, 7):
                by_in: dict[str, list[tuple[str, str]]] = {}
                for in_base, out_base, d in self._phase_links[jid][p]:
                    by_in.setdefault(in_base, []).append((out_base, d))
                total_p = 0.0
                for in_base, outs in by_in.items():
                    key = (jid, in_base)
                    if p in (0, 1):
                        up = up_tl.get(key, 0.0)
                        s_outs = [o for o, d in outs if d == "s"]
                        l_outs = [o for o, d in outs if d == "l"]
                        dn = 0.0
                        if s_outs and l_outs:
                            dn = 0.8 * (
                                sum(link_pcu.get(o, 0.0) for o in s_outs) / len(s_outs)
                            ) + 0.2 * (
                                sum(link_pcu.get(o, 0.0) for o in l_outs) / len(l_outs)
                            )
                        elif outs:
                            dn = sum(link_pcu.get(o, 0.0) for o, _ in outs) / len(outs)
                        total_p += up - dn
                    elif p in (2, 3):
                        up = up_r.get(key, 0.0)
                        dn = (
                            sum(link_pcu.get(o, 0.0) for o, _ in outs) / len(outs)
                            if outs
                            else 0.0
                        )
                        total_p += up - dn
                    else:
                        up = up_tl.get(key, 0.0) + up_r.get(key, 0.0)
                        dn = (
                            sum(link_pcu.get(o, 0.0) for o, _ in outs) / len(outs)
                            if outs
                            else 0.0
                        )
                        total_p += up - dn
                scores[p] = round(float(total_p), 4)
            pressures[jid] = scores
        return pressures

    def _build_info(
        self,
        ambulances: list[dict[str, Any]],
        invalid_actions: int = 0,
        reward_terms: dict[str, dict[str, float]] | None = None,
        local_rewards: dict[str, float] | None = None,
        effective_actions: dict[str, int] | None = None,
    ) -> dict[str, Any]:
        action_mask = {j: self._compute_action_mask(j) for j in JUNCTIONS}
        info: dict[str, Any] = {
            "t": self._sim_time,
            "action_mask": action_mask,
            "invalid_actions": int(invalid_actions),
            "ambulances": ambulances,
            "current_phase": dict(self._current_phase),
            "time_in_phase": dict(self._time_in_phase),
            "metrics": self.get_metrics(),
            "outgoing_occ": dict(self._last_outgoing_occ),
            "phase_pressure": self._compute_phase_pressures(),
            "actuated_mode": self._actuated_mode,
            "preemption": dict(self._preemption),
        }
        if reward_terms is not None:
            info["reward_terms"] = reward_terms
        if local_rewards is not None:
            info["local_rewards"] = local_rewards
        if effective_actions is not None:
            info["effective_actions"] = effective_actions
        return info

    def reset(
        self,
        scenario: str | None = None,
        seed: int | None = None,
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        if self._started:
            self.close()

        if scenario is not None:
            self.scenario = scenario
        if seed is not None:
            self.seed = int(seed)

        self._spawn_rng = random.Random(f"spawn:{self.scenario}:{self.seed}")
        self._dyn_amb_counter = 0
        self._spawns_frozen = False
        self._static_spawns_frozen = False
        self.horizon_hold = False
        self._pending_spawns = []
        self._base_vtype_dynamics = {}
        self.collision_total = 0
        self._sim_time = 0.0
        self._current_phase = {j: 0 for j in JUNCTIONS}
        self._time_in_phase = {j: 0.0 for j in JUNCTIONS}
        self._preemption = {j: False for j in JUNCTIONS}
        self._prev_amb_eta = {}
        self._actuated_mode = False
        self._manual_priority.clear()

        route_path = self._resolve_route_file(self.scenario, self.seed, self.split)
        self._veh_meta = _parse_route_metadata(route_path)

        self._traci, self._backend = import_traci()
        bin_name = "sumo-gui" if self.gui else "sumo"
        sumo_bin = get_binary(bin_name)

        cmd = [
            sumo_bin,
            "-n", str(NET_PATH),
            "-r", str(route_path),
            "--begin", "0",
            "--step-length", str(SUMO_STEP_LENGTH),
            "--lateral-resolution", str(LATERAL_RESOLUTION),
            "--time-to-teleport", str(TIME_TO_TELEPORT),
            "--collision.action", "warn",
            "--collision.check-junctions", "true",
            "--collision.mingap-factor", "0.5",
            "--no-step-log", "true",
            "--seed", str(self.seed),
        ]
        if not self.sumo_warnings:
            cmd.extend(["--no-warnings", "true"])

        self._traci.start(cmd)
        self._started = True

        self._pax_by_vtype = dict(DEFAULT_PASSENGERS)
        vtype_ids = set(self._traci.vehicletype.getIDList())
        for vtype_id in vtype_ids:
            raw = self._traci.vehicletype.getParameter(vtype_id, "passengers")
            if raw not in ("", None):
                try:
                    self._pax_by_vtype[vtype_id] = float(raw)
                except ValueError:
                    pass
        for vt_id in vtype_ids:
            self._traci.vehicletype.setTau(vt_id, 1.4 if vt_id == "bus" else 1.2)
            self._traci.vehicletype.setImperfection(vt_id, 0.15 if vt_id == "bus" else 0.2)
            self._traci.vehicletype.setLateralAlignment(vt_id, "compact" if vt_id == "bus" else "arbitrary")
            self._traci.vehicletype.setParameter(vt_id, "lcSigma", "0.0")
            self._traci.vehicletype.setParameter(vt_id, "lcAssertive", "1.0")
            self._traci.vehicletype.setParameter(vt_id, "lcPushy", "0.0")
            self._traci.vehicletype.setParameter(vt_id, "lcCooperative", "1.0")
            self._traci.vehicletype.setParameter(vt_id, "lcKeepRight", "0")
            self._traci.vehicletype.setParameter(vt_id, "lcImpatience", "0.0")
            self._traci.vehicletype.setMaxSpeedLat(
                vt_id, 0.8 if vt_id in ("two_wheeler", "ambulance") else 0.55
            )
            self._traci.vehicletype.setParameter(
                vt_id,
                "lcSublane",
                "0.3" if vt_id == "bus" else ("0.9" if vt_id == "car" else "1.1"),
            )
        if "bus" in vtype_ids:
            self._traci.vehicletype.setMinGap("bus", 2.6)
            self._traci.vehicletype.setMinGapLat("bus", 0.90)
        if "car" in vtype_ids:
            self._traci.vehicletype.setMinGap("car", 1.8)
            self._traci.vehicletype.setMinGapLat("car", 0.65)
        if "ambulance" in vtype_ids:
            self._traci.vehicletype.setMinGap("ambulance", 1.8)
            self._traci.vehicletype.setMinGapLat("ambulance", 0.60)
        if "two_wheeler" in vtype_ids:
            self._traci.vehicletype.setMinGap("two_wheeler", 1.1)
            self._traci.vehicletype.setMinGapLat("two_wheeler", 0.55)
        if "auto_rickshaw" in vtype_ids:
            self._traci.vehicletype.setMinGap("auto_rickshaw", 1.3)
            self._traci.vehicletype.setMinGapLat("auto_rickshaw", 0.60)

        for vtype_id in vtype_ids:
            try:
                self._base_vtype_dynamics[vtype_id] = (
                    float(self._traci.vehicletype.getMaxSpeed(vtype_id)),
                    float(self._traci.vehicletype.getAccel(vtype_id)),
                )
            except Exception:
                pass

        self._metrics.reset(pax_by_vtype=self._pax_by_vtype, veh_meta=self._veh_meta)
        self._install_actuated_program()

        # Set all 6 junctions explicitly to phase 0 green at t = 0
        for jid in JUNCTIONS:
            g_state = self._tls_data[jid]["green_states"]["0"]
            self._traci.trafficlight.setProgram(jid, "0")
            self._traci.trafficlight.setRedYellowGreenState(jid, g_state)
            self._tls_states[jid] = g_state

        vehicles, right_turn_vids, ambulances = self._collect_vehicles_and_rights()
        self._last_vehicles = vehicles
        self._last_right_turn_vids = right_turn_vids
        obs, state, out_occ, link_pax = build_observations_and_state(
            vehicles=vehicles,
            junction_approaches=self._junction_approaches,
            junction_out_edges=self._junction_out_edges,
            edge_to_approach=self._edge_to_approach,
            internal_links=self._internal_links,
            link_capacities=self._link_capacities,
            neighbors=self._neighbors,
            current_phase=self._current_phase,
            time_in_phase=self._time_in_phase,
            right_turn_vids=right_turn_vids,
            out_edge_lengths=self._out_edge_lengths,
            out_edge_lanes=self._out_edge_lanes,
            left_turn_vids=self._last_left_turn_vids,
            straight_vids=self._last_straight_vids,
        )
        if self.clearance is not None:
            from env.sublane import augment
            obs, state = augment(self, obs, state)
        self._last_obs = obs
        self._last_state = state
        self._last_outgoing_occ = out_occ
        self._last_link_pax = link_pax
        info = self._build_info(ambulances=ambulances)
        if self.mode in ("p3", "graph", "randomized", "graph_randomized"):
            from env.corridor import Corridor
            self.corridor = Corridor(self)
            self.corridor.plan(self,obs,info)
        return obs, info

    def step(
        self,
        actions: dict[str, int] | None = None,
    ) -> tuple[dict[str, np.ndarray], dict[str, float], bool, dict[str, Any]]:
        if not self._started:
            raise RuntimeError("Environment not started. Call reset() first.")

        invalid_actions = 0
        transitioning: dict[str, bool] = {j: False for j in JUNCTIONS}
        target_phase: dict[str, int] = dict(self._current_phase)
        switched: dict[str, bool] = {j: False for j in JUNCTIONS}
        old_phase: dict[str, int] = dict(self._current_phase)
        effective_actions: dict[str, int] = dict(self._current_phase)

        # Native actuated junctions finish any yellow/all-red before takeover.
        # Release back to the native program on the same green.
        manual = list(JUNCTIONS)
        if self._actuated_mode:
            manual = []
            for jid in JUNCTIONS:
                if self._preemption[jid]:
                    if self._tls_states[jid] in self._state_to_phase[jid]:
                        self._manual_priority.add(jid)
                        manual.append(jid)
                elif jid in self._manual_priority:
                    tls = self._traci.trafficlight
                    tls.setProgram(jid, "actuated")
                    tls.setPhase(
                        jid,
                        int(self._tls_data[jid]["sumo_phase_indices"][str(self._current_phase[jid])]),
                    )
                    self._manual_priority.remove(jid)

        if manual:
            actions = actions or {}
            for jid in manual:
                mask = self._compute_action_mask(jid)
                cur = self._current_phase[jid]
                req = actions.get(jid, cur)
                if not isinstance(req, (int, np.integer)) or req < 0 or req >= NUM_PHASES or not mask[int(req)]:
                    invalid_actions += 1
                    chosen = cur if mask[cur] else mask.index(True)
                else:
                    chosen = int(req)
                effective_actions[jid] = chosen
                target_phase[jid] = chosen
                if chosen != cur:
                    transitioning[jid] = True
                    switched[jid] = True

        acc = init_reward_accumulators()
        last_right_turn_vids: set[str] = set()
        last_ambulances: list[dict[str, Any]] = []
        last_vehicles: list[VehicleSample] = []
        last_out_occ: dict[str, float] = dict(self._last_outgoing_occ)
        last_link_pax: dict[str, float] = dict(self._last_link_pax)

        self.flush_pending_spawns()

        for substep in range(STEP_DURATION):
            if manual:
                for jid in manual:
                    if transitioning[jid]:
                        if substep < YELLOW_DURATION:
                            st = self._tls_data[jid]["yellow_states"][str(old_phase[jid])]
                        else:
                            st = self._tls_data[jid]["all_red"]
                    else:
                        st = self._tls_data[jid]["green_states"][str(old_phase[jid])]
                    self._traci.trafficlight.setRedYellowGreenState(jid, st)
                    self._tls_states[jid] = st

            self._traci.simulationStep()
            self._sim_time += SUMO_STEP_LENGTH
            if self._spawns_frozen or self._static_spawns_frozen:
                try:
                    for new_vid in list(self._traci.simulation.getDepartedIDList()):
                        if self._spawns_frozen or not new_vid.startswith(("dyn_", "amb_dyn_")):
                            try:
                                self._traci.vehicle.remove(new_vid)
                            except Exception:
                                pass
                except Exception:
                    pass
            self._last_indicators = {}
            self._last_left_turn_vids = set()
            self._last_straight_vids = set()
            self._amb_handoffs = {}

            # Sync observed TLS states (critical for actuated mode and tick callback)
            for jid in JUNCTIONS:
                st = self._traci.trafficlight.getRedYellowGreenState(jid)
                self._tls_states[jid] = st
                if jid not in manual:
                    matched = self._state_to_phase[jid].get(st)
                    if matched is not None:
                        if matched != self._current_phase[jid]:
                            self._current_phase[jid] = matched
                            self._time_in_phase[jid] = 0.0
                            switched[jid] = True
                        else:
                            self._time_in_phase[jid] += SUMO_STEP_LENGTH
                else:
                    if not transitioning[jid]:
                        self._time_in_phase[jid] += SUMO_STEP_LENGTH

            vehicles, right_turn_vids, ambulances = self._collect_vehicles_and_rights()
            pending_ids = self._traci.simulation.getPendingVehicles()
            arrived_ids = self._traci.simulation.getArrivedIDList()
            new_teleports = int(self._traci.simulation.getStartingTeleportNumber())
            self.collision_total = getattr(self, "collision_total", 0) + int(
                self._traci.simulation.getCollidingVehiclesNumber()
            )

            # Update unified metrics tracker
            active_for_metrics = {
                v.vid: (v.vtype, v.speed, v.free_speed) for v in vehicles
            }
            self._metrics.record_step(
                sim_time=self._sim_time,
                dt=SUMO_STEP_LENGTH,
                active_vehicles=active_for_metrics,
                pending_ids=pending_ids,
                arrived_ids=arrived_ids,
                new_teleports=new_teleports,
            )

            # Compute occupancy & link pax for reward terms
            obs_tmp, state_tmp, out_occ, link_pax = build_observations_and_state(
                vehicles=vehicles,
                junction_approaches=self._junction_approaches,
                junction_out_edges=self._junction_out_edges,
                edge_to_approach=self._edge_to_approach,
                internal_links=self._internal_links,
                link_capacities=self._link_capacities,
                neighbors=self._neighbors,
                current_phase=self._current_phase,
                time_in_phase=self._time_in_phase,
                right_turn_vids=right_turn_vids,
                out_edge_lengths=self._out_edge_lengths,
                out_edge_lanes=self._out_edge_lanes,
                left_turn_vids=self._last_left_turn_vids,
                straight_vids=self._last_straight_vids,
            )

            pending_by_j = self._pending_counts_by_junction(pending_ids)
            self._prev_amb_eta = accumulate_second_rewards(
                acc=acc,
                dt=SUMO_STEP_LENGTH,
                vehicles=vehicles,
                edge_to_approach=self._edge_to_approach,
                internal_edge_to_junction=self._internal_edge_to_junction,
                tls_states=self._tls_states,
                tls_link_out_edges=self._tls_link_out_edges,
                outgoing_occ=out_occ,
                pending_by_junction=pending_by_j,
                prev_amb_eta=self._prev_amb_eta,
            )

            last_vehicles = vehicles
            last_right_turn_vids = right_turn_vids
            last_ambulances = ambulances
            last_out_occ = out_occ
            last_link_pax = link_pax
            self._last_vehicles = vehicles
            self._last_right_turn_vids = right_turn_vids
            self._last_outgoing_occ = out_occ
            self._last_link_pax = link_pax
            self._last_obs = obs_tmp
            self._last_state = state_tmp

            if self._tick_callback is not None:
                self._tick_callback(self)

        # At the end of a change step, start the new green phase (min_green resets to 0)
        if manual:
            for jid in manual:
                if transitioning[jid]:
                    self._current_phase[jid] = target_phase[jid]
                    self._time_in_phase[jid] = 0.0
                    g_state = self._tls_data[jid]["green_states"][str(self._current_phase[jid])]
                    self._traci.trafficlight.setRedYellowGreenState(jid, g_state)
                    self._tls_states[jid] = g_state

        obs, state, out_occ, link_pax = build_observations_and_state(
            vehicles=last_vehicles,
            junction_approaches=self._junction_approaches,
            junction_out_edges=self._junction_out_edges,
            edge_to_approach=self._edge_to_approach,
            internal_links=self._internal_links,
            link_capacities=self._link_capacities,
            neighbors=self._neighbors,
            current_phase=self._current_phase,
            time_in_phase=self._time_in_phase,
            right_turn_vids=last_right_turn_vids,
            out_edge_lengths=self._out_edge_lengths,
            out_edge_lanes=self._out_edge_lanes,
            left_turn_vids=self._last_left_turn_vids,
            straight_vids=self._last_straight_vids,
        )
        if self.clearance is not None:
            from env.sublane import augment
            obs, state = augment(self, obs, state)
        self._last_obs = obs
        self._last_state = state
        self._last_outgoing_occ = out_occ
        self._last_link_pax = link_pax

        rewards, local_rewards, reward_terms = finalize_step_rewards(
            acc=acc,
            switched=switched,
            neighbors=self._neighbors,
            junction_approaches=self._junction_approaches,
            link_pax=link_pax,
            beta=self.beta,
            reward_mode=self.reward_mode,
        )

        done = (not self.horizon_hold) and self.horizon is not None and self._sim_time >= float(self.horizon)
        info = self._build_info(
            ambulances=last_ambulances,
            invalid_actions=invalid_actions,
            reward_terms=reward_terms,
            local_rewards=local_rewards,
            effective_actions=effective_actions,
        )
        if self.corridor:
            self.corridor.plan(self,obs,info)
        return obs, rewards, done, info

    def global_state(self) -> np.ndarray:
        """Return 1D float32 array of length STATE_DIM (656)."""
        return self._last_state.copy()

    def snapshot(self) -> dict[str, Any]:
        """Return live rendering snapshot (Fixed Contract #5 payload core)."""
        vehicles_out: list[dict[str, Any]] = []
        if self._started:
            for vid in self._traci.vehicle.getIDList():
                x, y = self._traci.vehicle.getPosition(vid)
                angle = float(self._traci.vehicle.getAngle(vid))
                vtype = self._traci.vehicle.getTypeID(vid)
                length = float(self._traci.vehicle.getLength(vid))
                vehicles_out.append(
                    {
                        "id": vid,
                        "type": vtype,
                        "x": round(float(x), 3),
                        "y": round(float(y), 3),
                        "angle": round(angle, 2),
                        "length": round(length, 3),
                        "ind": self._last_indicators.get(vid, ""),
                    }
                )
        signals_out = {
            jid: {
                "phase": int(self._current_phase[jid]),
                "state": str(self._tls_states.get(jid, "")),
            }
            for jid in JUNCTIONS
        }
        return {
            "t": float(self._sim_time),
            "vehicles": vehicles_out,
            "signals": signals_out,
        }

    def get_metrics(self) -> dict[str, float | int]:
        """Return canonical KPI metrics dict (shared by live demo and CSV)."""
        return self._metrics.get_metrics(self._sim_time)

    def spawn_ambulance(self, route: list[str] | None = None) -> str:
        """Spawn an ambulance immediately on the given or seeded entry-to-exit route."""
        if not self._started:
            raise RuntimeError("Environment not started. Call reset() first.")
        if route is None:
            key = self._spawn_rng.choice(self._route_keys)
            edges = list(self._route_table[key])
        else:
            edges = list(route)
            if not edges:
                raise ValueError("Route must contain at least one edge ID.")

        self._dyn_amb_counter += 1
        vid = f"amb_dyn_{self.seed}_{self._dyn_amb_counter}"
        rid = f"route_{vid}"
        self._traci.route.add(rid, edges)
        self._traci.vehicle.add(
            vehID=vid,
            routeID=rid,
            typeID="ambulance",
            depart="now",
            departLane="best",
            departPos="base",
            departSpeed="desired",
        )
        self._metrics.register_vehicle_meta(vid, self._sim_time, "ambulance", edges[0])
        self._veh_meta[vid] = (self._sim_time, "ambulance", edges[0])
        return vid

    def apply_spawn_batch(self, spawns: list[dict[str, Any]]) -> list[str]:
        if not self._started:
            raise RuntimeError("Environment not started. Call reset() first.")
        for spec in spawns:
            self._pending_spawns.append(dict(spec))
        return self.flush_pending_spawns()

    def cancel_scheduled_spawns(self) -> int:
        self._pending_spawns = []
        removed = 0
        if not self._started or self._traci is None:
            return 0
        try:
            pending_ids = list(self._traci.simulation.getPendingVehicles())
            for vid in pending_ids:
                try:
                    self._traci.vehicle.remove(vid)
                    removed += 1
                except Exception:
                    pass
        except Exception:
            pass
        return removed

    def stop_all_spawns(self) -> int:
        self._spawns_frozen = True
        return self.cancel_scheduled_spawns()

    def freeze_static_spawns(self) -> None:
        self._static_spawns_frozen = True
        if not self._started or self._traci is None:
            return
        try:
            for vid in list(self._traci.simulation.getPendingVehicles()):
                if not str(vid).startswith(("dyn_", "amb_dyn_")):
                    try:
                        self._traci.vehicle.remove(vid)
                    except Exception:
                        pass
        except Exception:
            pass

    def flush_pending_spawns(self, max_edge_occ: float = 0.88) -> list[str]:
        if self._spawns_frozen:
            return []
        pending = getattr(self, "_pending_spawns", None)
        if not self._started or self._traci is None or not pending:
            return []
        inserted: list[str] = []
        remaining: list[dict[str, Any]] = []
        existing_routes = set(self._traci.route.getIDList())
        existing_vids = set(self._traci.vehicle.getIDList()) | set(
            self._traci.simulation.getPendingVehicles()
        )
        edge_occ_cache: dict[str, float] = {}

        for spec in pending:
            vid = str(spec["id"])
            edges = list(spec.get("route", []))
            if not edges or vid in existing_vids:
                continue
            entry_edge = edges[0]
            if entry_edge not in edge_occ_cache:
                try:
                    edge_occ_cache[entry_edge] = float(
                        self._traci.edge.getLastStepOccupancy(entry_edge)
                    )
                except Exception:
                    edge_occ_cache[entry_edge] = 0.0
            if edge_occ_cache[entry_edge] >= max_edge_occ:
                remaining.append(spec)
                continue

            rid = f"route_{vid}"
            try:
                if rid not in existing_routes:
                    self._traci.route.add(rid, edges)
                    existing_routes.add(rid)
                vtype = str(spec.get("type", "car"))
                depart_lane = str(spec.get("depart_lane", "best"))
                depart_speed = str(spec.get("depart_speed", "desired"))
                self._traci.vehicle.add(
                    vehID=vid,
                    routeID=rid,
                    typeID=vtype,
                    depart="now",
                    departLane=depart_lane,
                    departPos="base",
                    departPosLat="random_free",
                    departSpeed=depart_speed,
                )
                stop = spec.get("stop")
                if isinstance(stop, dict):
                    stop_edge = str(stop.get("edge", entry_edge))
                    edge_len = float(self._net.getEdge(stop_edge).getLength())
                    end_pos = max(12.0, min(edge_len - 20.0, float(stop.get("end_pos", 140.0))))
                    duration = float(stop.get("duration", 35.0))
                    try:
                        self._traci.vehicle.setStop(
                            vid,
                            stop_edge,
                            pos=end_pos,
                            laneIndex=0,
                            duration=duration,
                        )
                    except Exception:
                        pass
                self._metrics.register_vehicle_meta(vid, self._sim_time, vtype, entry_edge)
                self._veh_meta[vid] = (self._sim_time, vtype, entry_edge)
                existing_vids.add(vid)
                edge_occ_cache[entry_edge] = min(1.0, edge_occ_cache[entry_edge] + 0.08)
                inserted.append(vid)
            except Exception:
                remaining.append(spec)

        self._pending_spawns = remaining[:600]
        return inserted

    def set_weather_profile(
        self,
        speed_factor: float = 1.0,
        accel_factor: float = 1.0,
    ) -> None:
        if not self._started or self._traci is None:
            return
        spd_f = max(0.35, min(1.25, float(speed_factor)))
        acc_f = max(0.35, min(1.25, float(accel_factor)))
        for vtype_id, (base_spd, base_acc) in self._base_vtype_dynamics.items():
            try:
                self._traci.vehicletype.setMaxSpeed(vtype_id, max(2.0, base_spd * spd_f))
                self._traci.vehicletype.setAccel(vtype_id, max(0.4, base_acc * acc_f))
            except Exception:
                pass

    def close(self) -> None:
        """Close the active SUMO simulation safely (idempotent)."""
        if self._started and self._traci is not None:
            try:
                self._traci.close()
            except Exception:
                pass
        self._started = False
        self._actuated_mode = False
        self._manual_priority.clear()
