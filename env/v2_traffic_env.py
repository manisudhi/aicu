from __future__ import annotations

import hashlib
import json
import math
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from shapely.geometry import Point, Polygon

from env.v2_network import (
    ACTION_MODES,
    ARMS,
    JUNCTION_IDS,
    VEH_FOOTPRINT,
    V2_NET_XML,
    V2_TLS_PHASES_JSON,
    VTYPES_ADD_XML,
    V2NetworkRegistry,
)
from env.v2_pedestrians import PedestrianCrossingManager
from scripts.sumo_setup import ensure_sumo_tools_on_path, get_binary

ensure_sumo_tools_on_path()
import libsumo  # type: ignore  # noqa: E402

YELLOW_DURATION_SEC = 3.0
MIN_ALL_RED_SEC = 2.0
MAX_ALL_RED_EXTENSION_SEC = 12.0
DECISION_INTERVAL_SEC = 5.0
MIN_GREEN_SEC = 10.0
MIN_PREEMPT_GREEN_SEC = 5.0
V2_VTYPES_PROFILES: dict[str, Path] = {
    "orig": VTYPES_ADD_XML,
    "bus_only": Path(__file__).resolve().parents[1] / "sumo_net" / "v2" / "vtypes_v2_bus_only.add.xml",
    "damped_balanced": Path(__file__).resolve().parents[1] / "sumo_net" / "v2" / "vtypes_v2_damped.add.xml",
}
QUARANTINED_FOES_PHASES = frozenset({2, 3})
OPPOSING_WEAVE_PHASES = frozenset({0, 1})
SINGLE_ARM_ALL_PHASES = {4: "N", 5: "E", 6: "S", 7: "W"}


REAR_CLEARANCE_BUFFER_SEC = 0.8


@dataclass
class JunctionSignalRuntime:
    junction_id: str
    current_phase: int = 0
    requested_phase: int = 0
    stage: str = "GREEN"  # GREEN | YELLOW | ALL_RED | ALL_RED_EXTENDED | ALL_RED_NO_FEASIBLE
    stage_elapsed_s: float = 0.0
    green_elapsed_s: float = 0.0
    target_after_transition: int | None = None
    last_lamp_state: str = ""
    remaining_transition_s: float = 0.0
    all_red_extension_s: float = 0.0
    no_feasible_safe_movement_count: int = 0
    box_occupied: bool = False
    estimated_rear_clear_s: float = 0.0


@dataclass
class TransitionSafetyAudit:
    yellow_or_allred_g_violations: list[dict[str, Any]] = field(default_factory=list)
    sumo_lane_gap_collisions: list[dict[str, Any]] = field(default_factory=list)
    sumo_junction_collisions: list[dict[str, Any]] = field(default_factory=list)
    explained_collisions: list[dict[str, Any]] = field(default_factory=list)
    unexplained_collisions: list[dict[str, Any]] = field(default_factory=list)
    teleports: list[dict[str, Any]] = field(default_factory=list)
    veh_pose_jumps: list[dict[str, Any]] = field(default_factory=list)
    no_feasible_safe_movement_events: list[dict[str, Any]] = field(default_factory=list)
    forced_all_red_holds: list[dict[str, Any]] = field(default_factory=list)
    action_exposure_counts: dict[int, int] = field(default_factory=lambda: {p: 0 for p in range(24)})
    action_denial_counts: dict[int, dict[str, int]] = field(default_factory=lambda: {p: {} for p in range(24)})
    transition_log: list[dict[str, Any]] = field(default_factory=list)
    cum_loaded: int = 0
    cum_departed: int = 0
    cum_arrived: int = 0
    departed_ids: set[str] = field(default_factory=set)
    arrived_ids: set[str] = field(default_factory=set)
    amb_departed_ids: set[str] = field(default_factory=set)
    amb_arrived_ids: set[str] = field(default_factory=set)


def resolve_vtypes_profile(
    vtypes_profile: str | None = None,
    vtypes_file: Path | None = None,
) -> tuple[str, Path, str]:
    """Resolve explicit SL2015 vtypes profile and reject unknown names (F06)."""
    if vtypes_profile is not None:
        if vtypes_profile not in V2_VTYPES_PROFILES:
            raise ValueError(
                f"Unknown vtypes_profile '{vtypes_profile}'; allowed: {sorted(V2_VTYPES_PROFILES)}"
            )
        fp = V2_VTYPES_PROFILES[vtypes_profile]
        sha = hashlib.sha256(fp.read_bytes()).hexdigest().upper()
        return vtypes_profile, fp, sha
    if vtypes_file is not None:
        fp = Path(vtypes_file)
        matched = next((k for k, p in V2_VTYPES_PROFILES.items() if p.resolve() == fp.resolve()), "custom_path")
        sha = hashlib.sha256(fp.read_bytes()).hexdigest().upper()
        return matched, fp, sha
    fp = V2_VTYPES_PROFILES["damped_balanced"]
    sha = hashlib.sha256(fp.read_bytes()).hexdigest().upper()
    return "damped_balanced", fp, sha


class IndianTrafficEnvV2:
    """v2 SUMO environment with strict sim-second timers, dynamic all-red, and separated pedestrian control."""

    def __init__(
        self,
        route_file: str | Path,
        action_mode: str = "comb_24p",
        dt: float = 1.0,
        seed: int = 0,
        scenario: str = "mixed",
        enable_pedestrians: bool = True,
        blue_light_mode: bool = False,
        vtypes_file: Path | None = None,
        vtypes_profile: str | None = None,
        protect_unsafe_legacy: bool = True,
        net_xml: Path = V2_NET_XML,
        tls_phases_json: Path = V2_TLS_PHASES_JSON,
    ) -> None:
        if action_mode not in ACTION_MODES:
            raise ValueError(f"Unknown action_mode {action_mode}; expected one of {list(ACTION_MODES)}")
        if dt <= 0 or abs(DECISION_INTERVAL_SEC / dt - round(DECISION_INTERVAL_SEC / dt)) > 1e-6:
            raise ValueError(f"dt={dt} must evenly divide DECISION_INTERVAL_SEC={DECISION_INTERVAL_SEC}")

        self.route_file = Path(route_file)
        self.action_mode = action_mode
        self.allowed_phases: list[int] = list(ACTION_MODES[action_mode])
        self.protect_unsafe_legacy = bool(protect_unsafe_legacy)
        self.dt = float(dt)
        self.seed = int(seed)
        self.scenario = scenario
        self.enable_pedestrians = enable_pedestrians
        self.blue_light_mode = blue_light_mode
        prof_name, vfile_path, vfile_sha = resolve_vtypes_profile(vtypes_profile, vtypes_file)
        self.vtypes_profile = prof_name
        self.vtypes_file = vfile_path
        self.vtypes_sha256 = vfile_sha

        self.net = V2NetworkRegistry(net_xml=net_xml, tls_phases_json=tls_phases_json)
        self.pedestrians = PedestrianCrossingManager(self.net, seed=seed)

        self.sim_time: float = 0.0
        self._running: bool = False
        self._signals: dict[str, JunctionSignalRuntime] = {}
        self.audit = TransitionSafetyAudit()
        self._prev_veh_pos: dict[str, tuple[float, float, float]] = {}
        self._latest_vehicles: list[dict[str, Any]] = []
        self._substep_history: list[dict[str, Any]] = []

    def set_action_mode(self, action_mode: str, protect_unsafe_legacy: bool | None = None) -> None:
        """Synchronize allowed_phases cleanly at runtime and transition any disallowed active phase safely (F01)."""
        if action_mode not in ACTION_MODES:
            raise ValueError(f"Unknown action_mode '{action_mode}'")
        self.action_mode = action_mode
        self.allowed_phases = list(ACTION_MODES[action_mode])
        if protect_unsafe_legacy is not None:
            self.protect_unsafe_legacy = bool(protect_unsafe_legacy)
        if not self._signals:
            return
        for jid, rt in self._signals.items():
            if rt.current_phase not in self.allowed_phases or (
                rt.target_after_transition is not None and rt.target_after_transition not in self.allowed_phases
            ):
                if rt.target_after_transition not in self.allowed_phases:
                    rt.target_after_transition = None
                if rt.stage == "GREEN":
                    rt.stage = "YELLOW"
                    rt.stage_elapsed_s = 0.0
                    rt.target_after_transition = None

    def close(self) -> None:
        if self._running:
            try:
                libsumo.close()
            except Exception:
                pass
            self._running = False

    def reset(self, route_file: str | Path | None = None, seed: int | None = None) -> dict[str, Any]:
        self.close()
        if route_file is not None:
            self.route_file = Path(route_file)
        if seed is not None:
            self.seed = int(seed)

        cmd = [
            get_binary("sumo"),
            "-n",
            str(self.net.net_xml),
            "-r",
            str(self.route_file),
            "-a",
            str(self.vtypes_file),
            "--step-length",
            f"{self.dt:.2f}",
            "--lateral-resolution",
            "0.5",
            "--collision.action",
            "warn",
            "--collision.check-junctions",
            "true",
            "--collision.stoptime",
            "0",
            "--time-to-teleport",
            "-1",
            "--pedestrian.model",
            "striping",
            "--pedestrian.striping.stripe-width",
            "0.45",
            "--pedestrian.striping.dawdling",
            "0.0",
            "--pedestrian.striping.jamtime",
            "-1",
            "--seed",
            str(self.seed),
            "--no-step-log",
            "true",
            "--no-warnings",
            "true",
        ]
        libsumo.start(cmd)
        self._running = True
        self.sim_time = 0.0
        self.audit = TransitionSafetyAudit()
        self._prev_veh_pos = {}
        self._latest_vehicles = []
        self._substep_history = []
        self.pedestrians.reset(self.seed)

        init_phase = (
            next((p for p in self.allowed_phases if p >= 8), self.allowed_phases[0])
            if self.protect_unsafe_legacy
            else self.allowed_phases[0]
        )
        self._signals = {}
        for jid in JUNCTION_IDS:
            init_state = self.net.green_state(jid, init_phase)
            libsumo.trafficlight.setRedYellowGreenState(jid, init_state)
            self._signals[jid] = JunctionSignalRuntime(
                junction_id=jid,
                current_phase=init_phase,
                requested_phase=init_phase,
                stage="GREEN",
                last_lamp_state=init_state,
            )
        return self.snapshot()

    def _apply_sublane_tuning(self, veh_ids: list[str]) -> None:
        # Enforce verified safe SL2015 behavior & keep blue_light off unless explicitly requested
        for vid in veh_ids:
            if vid in self._prev_veh_pos:
                continue
            try:
                vtype = libsumo.vehicle.getTypeID(vid)
                if vtype == "ambulance" and not self.blue_light_mode:
                    # Explicit safeguard: ensure blue-light speed/wrong-way overrides stay disabled
                    libsumo.vehicle.setParameter(vid, "has.bluelight.device", "false")
            except Exception:
                pass

    def _collect_vehicles(self) -> list[dict[str, Any]]:
        ids = libsumo.vehicle.getIDList()
        self._apply_sublane_tuning(list(ids))
        out: list[dict[str, Any]] = []
        for vid in ids:
            x, y = libsumo.vehicle.getPosition(vid)
            ang = float(libsumo.vehicle.getAngle(vid))
            spd = float(libsumo.vehicle.getSpeed(vid))
            vtype = libsumo.vehicle.getTypeID(vid)
            road_id = libsumo.vehicle.getRoadID(vid)
            lane_id = libsumo.vehicle.getLaneID(vid)
            lane_pos = float(libsumo.vehicle.getLanePosition(vid))
            try:
                length = float(libsumo.vehicle.getLength(vid))
            except Exception:
                length = VEH_FOOTPRINT.get(vtype, (4.2, 1.75, 1.48))[0]
            try:
                width = float(libsumo.vehicle.getWidth(vid))
            except Exception:
                width = VEH_FOOTPRINT.get(vtype, (4.2, 1.75, 1.48))[1]
            try:
                sig = int(libsumo.vehicle.getSignals(vid))
            except Exception:
                sig = 0
            ind = "r" if (sig & 1) else ("l" if (sig & 2) else "")
            try:
                lat_c = round(float(libsumo.vehicle.getLateralLanePosition(vid)) + 5.25, 3) if not road_id.startswith(":") else None
            except Exception:
                lat_c = None
            if vtype == "ambulance":
                self.audit.amb_departed_ids.add(vid)

            prev = self._prev_veh_pos.get(vid)
            if prev is not None:
                step_d = math.hypot(x - prev[0], y - prev[1])
                if step_d > max(8.0, spd * self.dt + 6.0):
                    self.audit.veh_pose_jumps.append(
                        {
                            "t": round(self.sim_time, 2),
                            "veh_id": vid,
                            "veh_type": vtype,
                            "jump_m": round(step_d, 3),
                        }
                    )
            self._prev_veh_pos[vid] = (float(x), float(y), self.sim_time)

            out.append(
                {
                    "id": vid,
                    "type": vtype,
                    "x": float(x),
                    "y": float(y),
                    "angle": ang,
                    "speed": spd,
                    "length": length,
                    "width": width,
                    "road_id": road_id,
                    "lane_id": lane_id,
                    "lane_pos": lane_pos,
                    "lat_center_m": lat_c,
                    "ind": ind,
                }
            )
        for gone in set(self._prev_veh_pos.keys()) - set(ids):
            self._prev_veh_pos.pop(gone, None)
        self._latest_vehicles = out
        return out

    @staticmethod
    def _veh_body_polygon(vs: dict[str, Any]) -> Polygon:
        """Oriented rectangle from front bumper (x, y) back by length with vehicle width."""
        x, y = float(vs["x"]), float(vs["y"])
        rad = math.radians(float(vs["angle"]))
        fx, fy = math.sin(rad), math.cos(rad)
        rx, ry = math.cos(rad), -math.sin(rad)
        hw = 0.5 * float(vs.get("width", VEH_FOOTPRINT.get(vs["type"], (4.2, 1.75, 1.48))[1]))
        length = float(vs["length"])
        fl = (x + rx * hw, y + ry * hw)
        fr = (x - rx * hw, y - ry * hw)
        rr = (fr[0] - fx * length, fr[1] - fy * length)
        rl = (fl[0] - fx * length, fl[1] - fy * length)
        return Polygon([fl, fr, rr, rl])

    def _update_box_occupancy_and_clear_time(self, jid: str) -> tuple[bool, float]:
        poly = self.net.junction_box_polygons[jid]
        b_minx, b_miny, b_maxx, b_maxy = poly.bounds
        max_clear_s = 0.0
        occupied = False
        for vs in self._latest_vehicles:
            rid = vs["road_id"]
            if rid.startswith(f":{jid}_") and "_c" not in rid and "_w" not in rid:
                occupied = True
                spd = max(1.8, float(vs["speed"]))
                rem = max(3.0, 22.0 - float(vs["lane_pos"])) + float(vs["length"])
                max_clear_s = max(max_clear_s, rem / spd + REAR_CLEARANCE_BUFFER_SEC)
                continue
            # Full-body + rear-overhang check (catches buses whose nose exited while rear stays in box)
            vx, vy, vlen = float(vs["x"]), float(vs["y"]), float(vs["length"]) + 1.5
            if vx + vlen < b_minx or vx - vlen > b_maxx or vy + vlen < b_miny or vy - vlen > b_maxy:
                continue
            if poly.intersects(self._veh_body_polygon(vs)):
                occupied = True
                spd = max(1.5, float(vs["speed"]))
                max_clear_s = max(max_clear_s, vlen / spd + REAR_CLEARANCE_BUFFER_SEC)
        return occupied, round(max_clear_s, 2)

    def _record_collisions_and_teleports(self) -> None:
        try:
            cols = libsumo.simulation.getCollisions()
        except Exception:
            cols = ()
        for col in cols:
            lane = getattr(col, "lane", "")
            collider = getattr(col, "collider", "")
            victim = getattr(col, "victim", "")
            ctype = getattr(col, "type", "")
            rec = {
                "t": round(self.sim_time, 2),
                "collider": collider,
                "victim": victim,
                "collider_type": getattr(col, "colliderType", ""),
                "victim_type": getattr(col, "victimType", ""),
                "lane": lane,
                "pos": round(float(getattr(col, "pos", 0.0)), 2),
                "type": ctype,
            }
            if lane.startswith(":"):
                self.audit.sumo_junction_collisions.append(rec)
            else:
                self.audit.sumo_lane_gap_collisions.append(rec)
            if ctype in ("collision", "junction"):
                self.audit.unexplained_collisions.append(rec)
            else:
                self.audit.explained_collisions.append(rec)

        try:
            tels = libsumo.simulation.getStartingTeleportIDList()
        except Exception:
            tels = ()
        for vid in tels:
            self.audit.teleports.append({"t": round(self.sim_time, 2), "veh_id": vid})

    def feasible_phases(
        self,
        jid: str,
        preempt_urgent: bool = False,
        check_exit_spillback: bool = True,
        ignore_min_green: bool = False,
    ) -> tuple[list[int], dict[str, Any]]:
        rt = self._signals[jid]
        min_hold = MIN_PREEMPT_GREEN_SEC if preempt_urgent else MIN_GREEN_SEC
        blocked_by_ped = self.pedestrians.conflicting_phases_for_occupied_crossings(jid)
        starved_ped = (
            self.pedestrians.starved_conflicting_phases(jid)
            if (self.enable_pedestrians and not preempt_urgent)
            else (
                self.pedestrians.starved_conflicting_phases(jid, max_wait_s=30.0, max_waiting_crowd=5)
                if self.enable_pedestrians
                else set()
            )
        )

        # Inspect near-zone vehicles on incoming arms to enforce F03 single-strip physical compatibility
        near_arm_dirs: dict[str, set[str]] = {arm: set() for arm in ARMS}
        arm_has_non_single_mix: dict[str, bool] = {arm: False for arm in ARMS}
        if self.protect_unsafe_legacy:
            inc_by_edge = {self.net.incoming_edges[jid][arm]: arm for arm in ARMS}
            for vs in self._latest_vehicles:
                arm = inc_by_edge.get(vs["road_id"])
                if arm is None:
                    continue
                elen = self.net.edge_lengths.get(vs["road_id"], 263.0)
                if elen - float(vs["lane_pos"]) <= 80.0:
                    ind = str(vs.get("ind", ""))
                    if ind in ("l", "r", "s"):
                        near_arm_dirs[arm].add(ind)
                    else:
                        arm_has_non_single_mix[arm] = True
            for arm in ARMS:
                if len(near_arm_dirs[arm]) > 1:
                    arm_has_non_single_mix[arm] = True

        if check_exit_spillback:
            occ_counts = {arm: 0.0 for arm in ARMS}
            total_occ = {arm: 0.0 for arm in ARMS}
            for vs in self._latest_vehicles:
                rid = vs["road_id"]
                if rid.startswith(":"):
                    continue
                for arm in ARMS:
                    if rid == self.net.outgoing_edges[jid].get(arm):
                        total_occ[arm] += vs["length"] + 1.5
                        if vs["lane_pos"] <= 30.0 and vs["speed"] < 1.0:
                            occ_counts[arm] += vs["length"] + 1.5
            blocked_out_arms = {
                arm
                for arm, used in occ_counts.items()
                if used >= 26.0 and total_occ[arm] >= 120.0
            }
        else:
            blocked_out_arms = set()

        # Unified F03 enforcement mask shared across selection, transitions, live inference, and fallbacks
        feasible: list[int] = []
        blocked_reasons: dict[int, list[str]] = {}
        for p in self.allowed_phases:
            reasons: list[str] = []
            if self.protect_unsafe_legacy:
                if p in QUARANTINED_FOES_PHASES:
                    reasons.append("quarantined_internal_foes_minor_g")
                elif p in OPPOSING_WEAVE_PHASES:
                    reasons.append("ineligible_opposing_mixed_weave")
                elif p in SINGLE_ARM_ALL_PHASES:
                    arm_p = SINGLE_ARM_ALL_PHASES[p]
                    if arm_has_non_single_mix[arm_p] or not near_arm_dirs[arm_p]:
                        reasons.append("quarantined_mixed_arm_cross_sweep")

            if (not ignore_min_green) and rt.stage == "GREEN" and p != rt.current_phase and rt.green_elapsed_s + 1e-6 < min_hold:
                reasons.append("min_green_hold")
            if p in blocked_by_ped:
                reasons.append("pedestrian_crossing_lock")
            elif p in starved_ped and (ignore_min_green or rt.stage != "GREEN" or rt.green_elapsed_s + 1e-6 >= min_hold):
                reasons.append("pedestrian_starvation_service")
            g_links = self.net.green_vehicle_links(jid, p)
            if blocked_out_arms and g_links:
                any_exit_blocked = any(
                    any(self.net.outgoing_edges[jid].get(arm) == vl.to_edge for arm in blocked_out_arms)
                    for vl in g_links
                )
                if any_exit_blocked:
                    reasons.append("downstream_exit_blocked")
            if not reasons:
                feasible.append(p)
            else:
                blocked_reasons[p] = reasons
                d_map = self.audit.action_denial_counts[p]
                for r in reasons:
                    d_map[r] = d_map.get(r, 0) + 1

        # If min_green_hold was the only lock preventing holding current phase, keep current phase
        if not feasible and rt.stage == "GREEN" and rt.current_phase in self.allowed_phases and rt.current_phase not in blocked_by_ped and rt.current_phase not in starved_ped:
            if not any("pedestrian" in r or "downstream" in r or "quarantined" in r or "ineligible" in r for r in blocked_reasons.get(rt.current_phase, [])):
                feasible.append(rt.current_phase)

        meta = {
            "blocked_by_ped": sorted(blocked_by_ped),
            "blocked_out_arms": sorted(blocked_out_arms),
            "blocked_reasons": blocked_reasons,
            "no_feasible_safe_movement": len(feasible) == 0,
        }
        return feasible, meta

    def _assert_transition_lamp_safety(self, jid: str, stage: str, lamp_state: str, ped_arms: dict[str, str]) -> None:
        veh_part = lamp_state[:12]
        if stage == "YELLOW":
            if "g" in veh_part or "G" in veh_part:
                self.audit.yellow_or_allred_g_violations.append(
                    {"t": round(self.sim_time, 2), "junction": jid, "stage": stage, "state": lamp_state}
                )
                raise AssertionError(f"Transition safety violation at {jid} during {stage}: {lamp_state}")
        elif stage.startswith("ALL_RED"):
            if set(veh_part) != {"r"}:
                self.audit.yellow_or_allred_g_violations.append(
                    {"t": round(self.sim_time, 2), "junction": jid, "stage": stage, "state": lamp_state}
                )
                raise AssertionError(f"All-red violation at {jid} during {stage}: {lamp_state}")
        # Verify pedestrian indices respect crossing locks
        for arm, ch in ped_arms.items():
            idx = self.net.pedestrian_crossings[jid][arm].index
            assert lamp_state[idx] == ch

    def _apply_decision(self, actions: dict[str, int | None], preempt_flags: dict[str, bool] | None = None) -> None:
        preempt_flags = preempt_flags or {}
        for jid in JUNCTION_IDS:
            rt = self._signals[jid]
            req = actions.get(jid)
            feasible, meta = self.feasible_phases(jid, preempt_urgent=bool(preempt_flags.get(jid, False)))

            if req is None or req not in feasible:
                if feasible:
                    req = feasible[0] if rt.current_phase not in feasible else rt.current_phase
                else:
                    # Operational "no feasible safe movement" condition: forced safe all-red hold logged outside sampled decisions
                    rt.no_feasible_safe_movement_count += 1
                    rec_hold = {
                        "t": round(self.sim_time, 2),
                        "junction": jid,
                        "requested": req,
                        "allowed_phases": list(self.allowed_phases),
                        "meta": meta,
                    }
                    self.audit.no_feasible_safe_movement_events.append(rec_hold)
                    self.audit.forced_all_red_holds.append(rec_hold)
                    if rt.stage == "GREEN":
                        rt.stage = "YELLOW"
                        rt.stage_elapsed_s = 0.0
                        rt.target_after_transition = None
                    rt.requested_phase = rt.current_phase
                    continue

            self.audit.action_exposure_counts[req] = self.audit.action_exposure_counts.get(req, 0) + 1
            rt.requested_phase = req
            if rt.stage == "ALL_RED_NO_FEASIBLE" and req in feasible:
                rt.current_phase = req
                rt.stage = "GREEN"
                rt.stage_elapsed_s = 0.0
                rt.green_elapsed_s = 0.0
            elif rt.stage == "GREEN" and req != rt.current_phase:
                self.audit.transition_log.append(
                    {"t": round(self.sim_time, 2), "junction": jid, "from_phase": rt.current_phase, "to_phase": req, "reason": "decision_switch"}
                )
                rt.stage = "YELLOW"
                rt.stage_elapsed_s = 0.0
                rt.target_after_transition = req
            elif rt.stage in ("YELLOW", "ALL_RED", "ALL_RED_EXTENDED"):
                rt.target_after_transition = req

    def step(
        self,
        actions: dict[str, int | None],
        preempt_flags: dict[str, bool] | None = None,
        duration_sec: float = DECISION_INTERVAL_SEC,
        record_substeps: bool = False,
    ) -> dict[str, Any]:
        self._apply_decision(actions, preempt_flags=preempt_flags)
        n_substeps = int(round(duration_sec / self.dt))
        preempt_set = {jid for jid, flg in (preempt_flags or {}).items() if flg}

        for _ in range(n_substeps):
            veh_only_states: dict[str, str] = {}
            for jid in JUNCTION_IDS:
                rt = self._signals[jid]
                box_occ, rear_clear_s = self._update_box_occupancy_and_clear_time(jid)
                rt.box_occupied = box_occ
                rt.estimated_rear_clear_s = rear_clear_s

                # Advance stage timers BEFORE selecting signal lamp for this substep
                if rt.stage == "YELLOW":
                    if rt.stage_elapsed_s + 1e-6 >= YELLOW_DURATION_SEC:
                        rt.stage = "ALL_RED"
                        rt.stage_elapsed_s = 0.0
                        rt.all_red_extension_s = 0.0
                elif rt.stage in ("ALL_RED", "ALL_RED_EXTENDED", "ALL_RED_NO_FEASIBLE"):
                    target = rt.target_after_transition
                    if rt.stage_elapsed_s + 1e-6 >= MIN_ALL_RED_SEC:
                        ped_conflict = (
                            self.pedestrians.has_occupied_crossing_conflict(jid, target)
                            if target is not None
                            else bool(self.pedestrians.conflicting_phases_for_occupied_crossings(jid))
                        )
                        if box_occ or ped_conflict:
                            rt.stage = "ALL_RED_EXTENDED"
                            rt.all_red_extension_s += self.dt
                        elif (
                            self.enable_pedestrians
                            and (
                                jid not in preempt_set
                                or any(
                                    self.pedestrians.crossings[jid][a].waiting_count >= 5
                                    or self.pedestrians.crossings[jid][a].oldest_wait_s >= 30.0
                                    for a in ARMS
                                )
                            )
                            and self.pedestrians.has_pending_walk_service(jid, target)
                        ):
                            # Hold one ALL_RED tick so step_signals sees all-red + empty box and grants WALK
                            rt.stage = "ALL_RED_EXTENDED"
                            rt.all_red_extension_s += self.dt
                        elif target is None:
                            feasible, _ = self.feasible_phases(jid, preempt_urgent=jid in preempt_set, ignore_min_green=True)
                            if feasible:
                                rt.current_phase = feasible[0]
                                rt.stage = "GREEN"
                                rt.stage_elapsed_s = 0.0
                                rt.green_elapsed_s = 0.0
                            else:
                                rt.stage = "ALL_RED_NO_FEASIBLE"
                        else:
                            # Pre-release F03 revalidation after transition: check ped lock AND exit/eligibility rules
                            feasible_rel, _ = self.feasible_phases(jid, preempt_urgent=jid in preempt_set, ignore_min_green=True)
                            if target not in feasible_rel or self.pedestrians.has_any_locked_crossing_for_phase(jid, target):
                                if feasible_rel:
                                    target = feasible_rel[0]
                                    rt.current_phase = target
                                    rt.target_after_transition = None
                                    rt.stage = "GREEN"
                                    rt.stage_elapsed_s = 0.0
                                    rt.green_elapsed_s = 0.0
                                else:
                                    rt.stage = "ALL_RED_NO_FEASIBLE"
                                    rt.target_after_transition = None
                                    self.audit.forced_all_red_holds.append(
                                        {"t": round(self.sim_time, 2), "junction": jid, "requested": target, "allowed_phases": list(self.allowed_phases), "reason": "pre_release_recheck_failed"}
                                    )
                            else:
                                rt.current_phase = target
                                rt.target_after_transition = None
                                rt.stage = "GREEN"
                                rt.stage_elapsed_s = 0.0
                                rt.green_elapsed_s = 0.0

                # Compute lamp string for this substep
                if rt.stage == "GREEN":
                    veh_only_states[jid] = self.net.green_state(jid, rt.current_phase)
                    rt.remaining_transition_s = 0.0
                elif rt.stage == "YELLOW":
                    veh_only_states[jid] = self.net.yellow_state(jid, rt.current_phase)
                    rt.remaining_transition_s = max(0.0, YELLOW_DURATION_SEC - rt.stage_elapsed_s)
                else:
                    veh_only_states[jid] = self.net.all_red_state(jid)
                    rt.remaining_transition_s = max(
                        0.0,
                        max(MIN_ALL_RED_SEC - rt.stage_elapsed_s, rt.estimated_rear_clear_s),
                    )

            box_occ_map = {jid: self._signals[jid].box_occupied for jid in JUNCTION_IDS}
            ped_chars = self.pedestrians.step_signals(self.dt, veh_only_states, preempt_set, box_occ_map)
            for jid in JUNCTION_IDS:
                rt = self._signals[jid]
                lamp_state = self.pedestrians.compose_sumo_tls_state(jid, veh_only_states[jid], ped_chars[jid])
                self._assert_transition_lamp_safety(jid, rt.stage, lamp_state, ped_chars[jid])
                rt.last_lamp_state = lamp_state
                libsumo.trafficlight.setRedYellowGreenState(jid, lamp_state)
                rt.stage_elapsed_s += self.dt
                if rt.stage == "GREEN":
                    rt.green_elapsed_s += self.dt

            if self.enable_pedestrians:
                modes = {jid: self._signals[jid].stage for jid in JUNCTION_IDS}
                self.pedestrians.inject_scenario_demand(self.scenario, self.sim_time, self.dt, modes, preempt_set)

            libsumo.simulationStep()
            self.sim_time = round(self.sim_time + self.dt, 4)
            step_dep_ids = list(libsumo.simulation.getDepartedIDList())
            step_arr_ids = list(libsumo.simulation.getArrivedIDList())
            self.audit.cum_loaded += int(libsumo.simulation.getLoadedNumber())
            self.audit.cum_departed += len(step_dep_ids)
            self.audit.cum_arrived += len(step_arr_ids)
            self.audit.departed_ids.update(step_dep_ids)
            self.audit.arrived_ids.update(step_arr_ids)
            for aid_a in step_arr_ids:
                if aid_a in self.audit.amb_departed_ids:
                    self.audit.amb_arrived_ids.add(aid_a)
            vehs = self._collect_vehicles()
            self.pedestrians.step_sensors_and_safety(
                dt=self.dt,
                sim_time=self.sim_time,
                vehicle_states=vehs,
                junction_veh_signals={jid: self._signals[jid].last_lamp_state for jid in JUNCTION_IDS},
            )
            self._record_collisions_and_teleports()
            if record_substeps:
                self._substep_history.append(
                    {
                        "t": self.sim_time,
                        "arrived": int(libsumo.simulation.getArrivedNumber()),
                        "departed": int(libsumo.simulation.getDepartedNumber()),
                        "signals": {
                            jid: {
                                "phase": self._signals[jid].current_phase,
                                "stage": self._signals[jid].stage,
                                "state": self._signals[jid].last_lamp_state,
                            }
                            for jid in JUNCTION_IDS
                        },
                        "vehicles": vehs,
                        "pedestrians": self.pedestrians.snapshot_pedestrians(),
                    }
                )

        return self.snapshot()

    def snapshot(self) -> dict[str, Any]:
        return {
            "t": round(self.sim_time, 2),
            "dt": self.dt,
            "action_mode": self.action_mode,
            "vehicles": list(self._latest_vehicles),
            "pedestrians": self.pedestrians.snapshot_pedestrians(),
            "pedestrian_crossings": self.pedestrians.snapshot_crossings(),
            "signals": {
                jid: {
                    "phase": rt.current_phase,
                    "requested_phase": rt.requested_phase,
                    "stage": rt.stage,
                    "state": rt.last_lamp_state,
                    "remaining_transition_s": round(rt.remaining_transition_s, 2),
                    "green_elapsed_s": round(rt.green_elapsed_s, 2),
                    "all_red_extension_s": round(rt.all_red_extension_s, 2),
                    "box_occupied": rt.box_occupied,
                    "no_feasible_count": rt.no_feasible_safe_movement_count,
                }
                for jid, rt in self._signals.items()
            },
            "safety": {
                "yellow_or_allred_g_violations": len(self.audit.yellow_or_allred_g_violations),
                "sumo_lane_gap_collisions": len(self.audit.sumo_lane_gap_collisions),
                "sumo_junction_collisions": len(self.audit.sumo_junction_collisions),
                "explained_collisions": len(self.audit.explained_collisions),
                "unexplained_collisions": len(self.audit.unexplained_collisions),
                "teleports": len(self.audit.teleports),
                "veh_pose_jumps": len(self.audit.veh_pose_jumps),
                "ped_entered_dont_walk": len(self.pedestrians.safety.entered_during_dont_walk),
                "ped_entered_clearance": len(self.pedestrians.safety.entered_during_clearance),
                "veh_entered_occupied_crossing": len(self.pedestrians.safety.vehicle_entered_occupied_crossing),
                "ped_marked_clear_while_occupied": len(self.pedestrians.safety.marked_clear_while_occupied),
                "ped_pose_jumps": len(self.pedestrians.safety.ped_pose_jumps),
                "min_ped_veh_dist_m": (
                    round(self.pedestrians.safety.min_ped_veh_dist_m, 3)
                    if self.pedestrians.safety.min_ped_veh_dist_m < 1e6
                    else None
                ),
                "min_ped_veh_ttc_s": (
                    round(self.pedestrians.safety.min_ped_veh_ttc_s, 3)
                    if self.pedestrians.safety.min_ped_veh_ttc_s < 1e6
                    else None
                ),
                "total_peds_spawned": self.pedestrians.safety.total_spawned,
                "total_ped_crossings_completed": self.pedestrians.safety.total_crossings_completed,
                "preempt_protected_completions": self.pedestrians.safety.crossings_started_under_preemption_finished_safely,
            },
            "vtypes_profile": self.vtypes_profile,
            "vtypes_sha256": self.vtypes_sha256,
            "protect_unsafe_legacy": self.protect_unsafe_legacy,
            "forced_all_red_hold_count": len(self.audit.forced_all_red_holds),
        }
