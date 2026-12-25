from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Any

from shapely.geometry import Point

from env.v2_network import ARMS, JUNCTION_IDS, PedCrossingMeta, V2NetworkRegistry
from scripts.sumo_setup import ensure_sumo_tools_on_path

ensure_sumo_tools_on_path()
import libsumo  # type: ignore  # noqa: E402

SIGNAL_WALK = "WALK"
SIGNAL_CLEARANCE = "CLEARANCE"
SIGNAL_DONT_WALK = "DONT_WALK"

WALK_MIN_SEC = 7.0
CLEARANCE_MIN_SEC = 16.0
PED_SPEED_MPS = 1.32
BLIND_AREA_DURATION_MOD = 0.08


@dataclass
class CrossingRuntimeState:
    junction_id: str
    arm: str
    signal_state: str = SIGNAL_DONT_WALK
    physical_occupancy: str = "empty"
    waiting_count: int = 0
    inside_count: int = 0
    oldest_wait_s: float = 0.0
    remaining_phase_s: float = 0.0
    signal_elapsed_s: float = 0.0
    blind_area_active: bool = False
    detection_confidence: float = 1.0
    arrivals_during_green: int = 0
    arrivals_during_yellow: int = 0
    arrivals_during_all_red: int = 0
    arrivals_during_emergency: int = 0
    last_cleared_before_empty: bool = False


@dataclass
class PedRecord:
    pid: str
    x: float
    y: float
    angle_deg: float
    speed: float
    road_id: str
    lane_pos: float
    scenario_tag: str
    last_crossing: str | None = None
    last_signal_when_entered: str | None = None
    wait_sec: float = 0.0


@dataclass
class PedestrianSafetyReport:
    entered_during_dont_walk: list[dict[str, Any]] = field(default_factory=list)
    entered_during_clearance: list[dict[str, Any]] = field(default_factory=list)
    vehicle_entered_occupied_crossing: list[dict[str, Any]] = field(default_factory=list)
    marked_clear_while_occupied: list[dict[str, Any]] = field(default_factory=list)
    ped_pose_jumps: list[dict[str, Any]] = field(default_factory=list)
    min_ped_veh_dist_m: float = float("inf")
    min_ped_veh_ttc_s: float = float("inf")
    total_spawned: int = 0
    total_crossings_completed: int = 0
    crossings_started_under_preemption_finished_safely: int = 0


class PedestrianCrossingManager:
    """Separate pedestrian signal FSM (WALK/CLEARANCE/DONT_WALK) and physical occupancy monitor."""

    def __init__(self, net_reg: V2NetworkRegistry, seed: int = 0) -> None:
        self.net = net_reg
        self.rng = random.Random(seed + 7919)
        self.crossings: dict[str, dict[str, CrossingRuntimeState]] = {}
        self.peds: dict[str, PedRecord] = {}
        self.safety = PedestrianSafetyReport()
        self._ped_seq = 0
        self._crossing_active_peds: dict[tuple[str, str], set[str]] = {}
        self._preempt_protected_crossings: set[tuple[str, str]] = set()
        self.reset(seed)

    def reset(self, seed: int = 0) -> None:
        self.rng = random.Random(seed + 7919)
        self.crossings = {
            jid: {arm: CrossingRuntimeState(junction_id=jid, arm=arm) for arm in ARMS}
            for jid in JUNCTION_IDS
        }
        self.peds = {}
        self.safety = PedestrianSafetyReport()
        self._ped_seq = 0
        self._crossing_active_peds = {(jid, arm): set() for jid in JUNCTION_IDS for arm in ARMS}
        self._preempt_protected_crossings = set()

    def _crossing_meta(self, jid: str, arm: str) -> PedCrossingMeta:
        return self.net.pedestrian_crossings[jid][arm]

    def spawn_pedestrian_route(
        self,
        from_edge: str,
        to_edge: str,
        depart_pos: float,
        sim_time: float,
        scenario_tag: str = "baseline",
        speed: float | None = None,
    ) -> str:
        self._ped_seq += 1
        pid = f"ped_{scenario_tag}_{self._ped_seq}"
        spd = speed if speed is not None else round(self.rng.uniform(1.15, 1.55), 2)
        try:
            libsumo.person.add(pid, from_edge, pos=depart_pos, depart=sim_time)
            libsumo.person.appendWalkingStage(pid, [from_edge, to_edge], arrivalPos=12.0, speed=spd)
            self.safety.total_spawned += 1
            self.peds[pid] = PedRecord(
                pid=pid,
                x=0.0,
                y=0.0,
                angle_deg=0.0,
                speed=0.0,
                road_id=from_edge,
                lane_pos=depart_pos,
                scenario_tag=scenario_tag,
            )
        except Exception:
            pass
        return pid

    def inject_scenario_demand(
        self,
        scenario: str,
        sim_time: float,
        dt: float,
        junction_modes: dict[str, str],
        emergency_junctions: set[str],
    ) -> None:
        # Scenario-specific arrival rates (pedestrians per second across network)
        if scenario == "ped_school":
            rate = 0.70
            target_junctions = ["J1", "J2", "J4"]
        elif scenario == "ped_station":
            rate = 0.85
            target_junctions = ["J2", "J3", "J5"]
        elif scenario == "ped_market":
            rate = 0.80
            target_junctions = ["J4", "J5", "J6"]
        elif scenario == "ped_random":
            rate = 0.45
            target_junctions = list(JUNCTION_IDS)
        elif scenario in ("peak", "rush_asymmetric", "surge", "bus_stop"):
            rate = 0.28
            target_junctions = list(JUNCTION_IDS)
        else:
            rate = 0.16
            target_junctions = list(JUNCTION_IDS)

        expected = rate * dt
        n_spawn = int(expected) + (1 if self.rng.random() < (expected - int(expected)) else 0)
        for _ in range(n_spawn):
            jid = self.rng.choice(target_junctions)
            arm = self.rng.choice(ARMS)
            inc_e = self.net.incoming_edges[jid][arm]
            inc_len = self.net.edge_lengths.get(inc_e, 260.0)
            alt_arms = [a for a in ARMS if a != arm]
            out_arm = self.rng.choice(alt_arms)
            out_e = self.net.outgoing_edges[jid][out_arm]
            depart_pos = max(10.0, inc_len - self.rng.uniform(12.0, 45.0))
            st = self.crossings[jid][arm]
            mode = junction_modes.get(jid, "ALL_RED")
            if jid in emergency_junctions:
                st.arrivals_during_emergency += 1
            elif mode == "GREEN":
                st.arrivals_during_green += 1
            elif mode == "YELLOW":
                st.arrivals_during_yellow += 1
            else:
                st.arrivals_during_all_red += 1
            self.spawn_pedestrian_route(
                from_edge=inc_e,
                to_edge=out_e,
                depart_pos=depart_pos,
                sim_time=sim_time,
                scenario_tag=scenario,
            )

    def _crossing_conflicts_with_veh_phase(
        self,
        jid: str,
        arm: str,
        veh_green_links: set[int],
    ) -> bool:
        c_meta = self._crossing_meta(jid, arm)
        return any(idx in veh_green_links for idx in c_meta.conflicting_links)

    def is_crossing_locked(self, jid: str, arm: str) -> bool:
        st = self.crossings[jid][arm]
        return (
            st.signal_state in (SIGNAL_WALK, SIGNAL_CLEARANCE)
            or st.physical_occupancy == "occupied"
        )

    def conflicting_phases_for_occupied_crossings(self, jid: str) -> set[int]:
        blocked: set[int] = set()
        for arm in ARMS:
            if self.is_crossing_locked(jid, arm):
                blocked.update(self._crossing_meta(jid, arm).conflicting_phases)
        return blocked

    def has_any_locked_crossing_for_phase(self, jid: str, phase_idx: int) -> bool:
        for arm in ARMS:
            if self.is_crossing_locked(jid, arm) and phase_idx in self._crossing_meta(jid, arm).conflicting_phases:
                return True
        return False

    def has_occupied_crossing_conflict(self, jid: str, phase_idx: int) -> bool:
        for arm in ARMS:
            st = self.crossings[jid][arm]
            if st.physical_occupancy == "occupied" and phase_idx in self._crossing_meta(jid, arm).conflicting_phases:
                return True
        return False

    def step_sensors_and_safety(
        self,
        dt: float,
        sim_time: float,
        vehicle_states: list[dict[str, Any]],
        junction_veh_signals: dict[str, str],
    ) -> None:
        live_ids = set(libsumo.person.getIDList())
        # Reset instantaneous per-crossing counts before fresh scan
        inside_by_crossing: dict[tuple[str, str], set[str]] = {
            (jid, arm): set() for jid in JUNCTION_IDS for arm in ARMS
        }
        waiting_by_crossing: dict[tuple[str, str], list[float]] = {
            (jid, arm): [] for jid in JUNCTION_IDS for arm in ARMS
        }

        for pid in sorted(live_ids):
            x, y = libsumo.person.getPosition(pid)
            angle = float(libsumo.person.getAngle(pid))
            spd = float(libsumo.person.getSpeed(pid))
            road_id = libsumo.person.getRoadID(pid)
            lane_pos = float(libsumo.person.getLanePosition(pid))
            wait_s = float(libsumo.person.getWaitingTime(pid))

            prev = self.peds.get(pid)
            if prev is not None and (prev.x != 0.0 or prev.y != 0.0):
                step_dist = math.hypot(x - prev.x, y - prev.y)
                is_wa_transition = "_w" in prev.road_id or "_w" in road_id
                jump_limit = 6.5 if is_wa_transition else max(4.5, spd * dt + 3.0)
                if step_dist > jump_limit:
                    self.safety.ped_pose_jumps.append(
                        {
                            "t": round(sim_time, 2),
                            "ped_id": pid,
                            "jump_m": round(step_dist, 3),
                            "from_road": prev.road_id,
                            "to_road": road_id,
                        }
                    )

            pt = Point(x, y)
            matched_crossing: tuple[str, str] | None = None
            for jid in JUNCTION_IDS:
                for arm in ARMS:
                    cm = self._crossing_meta(jid, arm)
                    if road_id == cm.crossing_edge or (
                        road_id.startswith(f":{jid}_")
                        and not road_id.startswith(f":{jid}_w")
                        and cm.polygon.contains(pt)
                    ):
                        matched_crossing = (jid, arm)
                        inside_by_crossing[matched_crossing].add(pid)
                        break
                if matched_crossing is not None:
                    break

            # Detect pedestrians waiting near stop line on incoming sidewalk or walkingarea
            if matched_crossing is None and spd < 0.25:
                for jid in JUNCTION_IDS:
                    for arm in ARMS:
                        inc_e = self.net.incoming_edges[jid][arm]
                        edge_len = self.net.edge_lengths.get(inc_e, 260.0)
                        cm = self._crossing_meta(jid, arm)
                        if (
                            (road_id == inc_e and lane_pos >= edge_len - 18.0)
                            or road_id == cm.walkingarea_from.rsplit("_", 1)[0]
                        ):
                            waiting_by_crossing[(jid, arm)].append(wait_s)
                            break

            # Safety transition tracking for crossing entry and completion
            prev_c = prev.last_crossing if prev else None
            if matched_crossing is not None and prev_c != f"{matched_crossing[0]}:{matched_crossing[1]}":
                jid_m, arm_m = matched_crossing
                c_st = self.crossings[jid_m][arm_m]
                if c_st.signal_state == SIGNAL_DONT_WALK:
                    self.safety.entered_during_dont_walk.append(
                        {"t": round(sim_time, 2), "ped_id": pid, "junction": jid_m, "arm": arm_m}
                    )
                elif c_st.signal_state == SIGNAL_CLEARANCE:
                    self.safety.entered_during_clearance.append(
                        {"t": round(sim_time, 2), "ped_id": pid, "junction": jid_m, "arm": arm_m}
                    )
            if prev_c is not None and (
                matched_crossing is None or prev_c != f"{matched_crossing[0]}:{matched_crossing[1]}"
            ):
                self.safety.total_crossings_completed += 1

            self.peds[pid] = PedRecord(
                pid=pid,
                x=float(x),
                y=float(y),
                angle_deg=angle,
                speed=spd,
                road_id=road_id,
                lane_pos=lane_pos,
                scenario_tag=prev.scenario_tag if prev else "live",
                last_crossing=f"{matched_crossing[0]}:{matched_crossing[1]}" if matched_crossing else None,
                last_signal_when_entered=(
                    self.crossings[matched_crossing[0]][matched_crossing[1]].signal_state
                    if matched_crossing
                    else None
                ),
                wait_sec=wait_s,
            )

        # Clean disappeared pedestrians safely
        for gone_id in set(self.peds.keys()) - live_ids:
            rec = self.peds.pop(gone_id)
            if rec.last_crossing is not None:
                # Vanishing mid-crossing is a trajectory anomaly unless already exited
                self.safety.ped_pose_jumps.append(
                    {
                        "t": round(sim_time, 2),
                        "ped_id": gone_id,
                        "jump_m": -1.0,
                        "reason": f"disappeared_mid_crossing_{rec.last_crossing}",
                    }
                )

        j_vehs: dict[str, list[dict[str, Any]]] = {jid: [] for jid in JUNCTION_IDS}
        for vs in vehicle_states:
            rid = str(vs["road_id"])
            if rid.startswith(":") and len(rid) >= 3:
                j_tag = rid[1:3]
                if j_tag in j_vehs:
                    j_vehs[j_tag].append(vs)

        # Update physical occupancy per crossing & check vehicle encroachment
        for jid in JUNCTION_IDS:
            for arm in ARMS:
                c_st = self.crossings[jid][arm]
                inside_ids = inside_by_crossing[(jid, arm)]
                was_occupied = c_st.physical_occupancy == "occupied"
                is_occupied = len(inside_ids) > 0
                c_st.inside_count = len(inside_ids)
                c_st.physical_occupancy = "occupied" if is_occupied else "empty"
                w_list = waiting_by_crossing[(jid, arm)]
                c_st.waiting_count = len(w_list)
                c_st.oldest_wait_s = max(w_list) if w_list else 0.0

                if was_occupied and not is_occupied and (jid, arm) in self._preempt_protected_crossings:
                    self.safety.crossings_started_under_preemption_finished_safely += 1
                    self._preempt_protected_crossings.discard((jid, arm))

                if c_st.signal_state == SIGNAL_DONT_WALK and c_st.last_cleared_before_empty and is_occupied:
                    self.safety.marked_clear_while_occupied.append(
                        {"t": round(sim_time, 2), "junction": jid, "arm": arm, "inside_count": len(inside_ids)}
                    )
                c_st.last_cleared_before_empty = c_st.signal_state == SIGNAL_DONT_WALK and not is_occupied

                # Check if any vehicle actually INSIDE the junction box enters an occupied crossing
                if is_occupied and j_vehs[jid]:
                    cm = self._crossing_meta(jid, arm)
                    for vs in j_vehs[jid]:
                        vx, vy = float(vs["x"]), float(vs["y"])
                        if cm.polygon.contains(Point(vx, vy)):
                            self.safety.vehicle_entered_occupied_crossing.append(
                                {
                                    "t": round(sim_time, 2),
                                    "junction": jid,
                                    "arm": arm,
                                    "veh_id": vs["id"],
                                    "veh_type": vs["type"],
                                }
                            )

                # Sensor blind-area / confidence telemetry (only slightly noisy when buses/trucks nearby)
                c_st.blind_area_active = self.rng.random() < BLIND_AREA_DURATION_MOD and c_st.waiting_count > 0
                c_st.detection_confidence = round(0.75 if c_st.blind_area_active else 0.98, 2)

        # Pedestrian-vehicle minimum clearance distance & time-to-conflict (vectorized moving vehicles only)
        if live_ids and vehicle_states and self.peds:
            moving = [vs for vs in vehicle_states if float(vs.get("speed", 0.0)) >= 0.25]
            if moving:
                import numpy as np
                recs = list(self.peds.values())
                px = np.array([r.x for r in recs], dtype=np.float64)[:, None]
                py = np.array([r.y for r in recs], dtype=np.float64)[:, None]
                prad = np.radians([r.angle_deg for r in recs])[:, None]
                pspd = np.array([r.speed for r in recs], dtype=np.float64)[:, None]
                vx = np.array([float(v["x"]) for v in moving], dtype=np.float64)[None, :]
                vy = np.array([float(v["y"]) for v in moving], dtype=np.float64)[None, :]
                vspd = np.array([float(v["speed"]) for v in moving], dtype=np.float64)[None, :]
                vrad = np.radians([float(v["angle"]) for v in moving])[None, :]

                dx = px - vx
                dy = py - vy
                dist = np.hypot(dx, dy)
                min_d = float(dist.min())
                if min_d < self.safety.min_ped_veh_dist_m:
                    self.safety.min_ped_veh_dist_m = min_d
                mask = dist < 25.0
                if np.any(mask):
                    rvx = vspd * np.sin(vrad) - pspd * np.sin(prad)
                    rvy = vspd * np.cos(vrad) - pspd * np.cos(prad)
                    closing = (dx * rvx + dy * rvy) / np.maximum(0.25, dist)
                    valid = mask & (closing > 0.25)
                    if np.any(valid):
                        ttc = np.maximum(0.0, (dist[valid] - 0.5) / closing[valid])
                        m_ttc = float(ttc.min())
                        if m_ttc < self.safety.min_ped_veh_ttc_s:
                            self.safety.min_ped_veh_ttc_s = m_ttc

    def step_signals(
        self,
        dt: float,
        junction_veh_states: dict[str, str],
        preempted_junctions: set[str],
        box_occupied_map: dict[str, bool] | None = None,
    ) -> dict[str, dict[str, str]]:
        """Update per-crossing WALK / CLEARANCE / DONT_WALK independently from vehicle link indices.
        Pedestrians already inside an occupied crossing NEVER get overridden by ambulance preemption.
        """
        box_occupied_map = box_occupied_map or {}
        ped_chars: dict[str, dict[str, str]] = {jid: {} for jid in JUNCTION_IDS}
        for jid in JUNCTION_IDS:
            veh_sig = junction_veh_states[jid]
            active_veh_links = {i for i, ch in enumerate(veh_sig) if ch in ("G", "g", "y", "Y")}
            is_preempted = jid in preempted_junctions
            box_busy = bool(box_occupied_map.get(jid, False))
            for arm in ARMS:
                c_st = self.crossings[jid][arm]
                c_st.signal_elapsed_s += dt
                has_veh_conflict = self._crossing_conflicts_with_veh_phase(jid, arm, active_veh_links)

                if c_st.signal_state == SIGNAL_WALK:
                    c_st.remaining_phase_s = max(0.0, WALK_MIN_SEC - c_st.signal_elapsed_s)
                    # End WALK -> CLEARANCE when walk timer expires OR urgent preemption requests it
                    if c_st.signal_elapsed_s >= WALK_MIN_SEC or (is_preempted and c_st.signal_elapsed_s >= 2.0):
                        c_st.signal_state = SIGNAL_CLEARANCE
                        c_st.signal_elapsed_s = 0.0
                        c_st.remaining_phase_s = CLEARANCE_MIN_SEC
                        if is_preempted and c_st.physical_occupancy == "occupied":
                            self._preempt_protected_crossings.add((jid, arm))
                elif c_st.signal_state == SIGNAL_CLEARANCE:
                    c_st.remaining_phase_s = max(0.0, CLEARANCE_MIN_SEC - c_st.signal_elapsed_s)
                    if is_preempted and c_st.physical_occupancy == "occupied":
                        self._preempt_protected_crossings.add((jid, arm))
                    # Cannot drop to DONT_WALK while physically occupied!
                    if c_st.signal_elapsed_s >= CLEARANCE_MIN_SEC and c_st.physical_occupancy == "empty":
                        c_st.signal_state = SIGNAL_DONT_WALK
                        c_st.signal_elapsed_s = 0.0
                        c_st.remaining_phase_s = 0.0
                else:  # SIGNAL_DONT_WALK
                    c_st.remaining_phase_s = 0.0
                    # Only open WALK if pedestrians are waiting, no active conflicting vehicle movement, box clear, and not preempted
                    if (
                        not has_veh_conflict
                        and not box_busy
                        and not is_preempted
                        and c_st.waiting_count > 0
                    ):
                        c_st.signal_state = SIGNAL_WALK
                        c_st.signal_elapsed_s = 0.0
                        c_st.remaining_phase_s = WALK_MIN_SEC

                ped_chars[jid][arm] = "G" if c_st.signal_state == SIGNAL_WALK else "r"
        return ped_chars

    def compose_sumo_tls_state(self, jid: str, veh_state: str, ped_arms: dict[str, str]) -> str:
        chars = list(veh_state)
        for arm in ARMS:
            idx = self._crossing_meta(jid, arm).index
            chars[idx] = ped_arms[arm]
        return "".join(chars)

    def snapshot_pedestrians(self) -> list[dict[str, Any]]:
        return [
            {
                "id": rec.pid,
                "x": round(rec.x, 3),
                "y": round(rec.y, 3),
                "angle": round(rec.angle_deg, 2),
                "speed": round(rec.speed, 2),
                "edge_id": rec.road_id,
                "crossing": rec.last_crossing or "",
            }
            for rec in sorted(self.peds.values(), key=lambda r: r.pid)
        ]

    def snapshot_crossings(self) -> dict[str, dict[str, dict[str, Any]]]:
        return {
            jid: {
                arm: {
                    "signal_state": st.signal_state,
                    "physical_occupancy": st.physical_occupancy,
                    "waiting_count": st.waiting_count,
                    "inside_count": st.inside_count,
                    "oldest_wait_s": round(st.oldest_wait_s, 2),
                    "remaining_phase_s": round(st.remaining_phase_s, 2),
                    "blind_area_active": st.blind_area_active,
                    "detection_confidence": st.detection_confidence,
                    "arrivals": {
                        "green": st.arrivals_during_green,
                        "yellow": st.arrivals_during_yellow,
                        "all_red": st.arrivals_during_all_red,
                        "emergency": st.arrivals_during_emergency,
                    },
                }
                for arm, st in arms.items()
            }
            for jid, arms in self.crossings.items()
        }
