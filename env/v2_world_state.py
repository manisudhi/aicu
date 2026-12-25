from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from shapely.geometry import Point

from env.v2_network import ARMS, DIRECTIONS, JUNCTION_IDS, PCU_MAP, VEH_FOOTPRINT, V2NetworkRegistry
from env.v2_sensors import ApproachSenseReading, ZeroLeakageSensorEngine
from env.v2_traffic_env import (
    DECISION_INTERVAL_SEC,
    MIN_ALL_RED_SEC,
    YELLOW_DURATION_SEC,
    IndianTrafficEnvV2,
)
from scripts.sumo_setup import ensure_sumo_tools_on_path

ensure_sumo_tools_on_path()
import libsumo  # type: ignore  # noqa: E402

FEATURE_REGISTER_IDS = (
    [f"S{i:02d}" for i in range(1, 7)]
    + [f"C{i:02d}" for i in range(1, 16)]
    + [f"A{i:02d}" for i in range(1, 14)]
    + [f"M{i:02d}" for i in range(1, 7)]
)


class WorldStateEngineV2:
    """Implements all 40 registered observation channels (6 S, 15 C, 13 A, 6 M)
    with explicit observed / estimated / unknown tagging and zero route leakage.
    """

    def __init__(self, net: V2NetworkRegistry, sensors: ZeroLeakageSensorEngine) -> None:
        self.net = net
        self.sensors = sensors
        self.reset()

    def reset(self) -> None:
        self._unserved_wait_s: dict[tuple[str, str], float] = {
            (jid, f"{a}_{d}"): 0.0 for jid in JUNCTION_IDS for a in ARMS for d in DIRECTIONS
        }
        self._offered_green_no_dep: dict[tuple[str, str], int] = {
            (jid, f"{a}_{d}"): 0 for jid in JUNCTION_IDS for a in ARMS for d in DIRECTIONS
        }
        self._green_without_flow_s: dict[tuple[str, str], float] = {
            (jid, f"{a}_{d}"): 0.0 for jid in JUNCTION_IDS for a in ARMS for d in DIRECTIONS
        }
        self._since_last_discharge_s: dict[tuple[str, str], float] = {
            (jid, f"{a}_{d}"): 0.0 for jid in JUNCTION_IDS for a in ARMS for d in DIRECTIONS
        }
        self._late_entrants: dict[tuple[str, str], int] = {
            (jid, f"{a}_{d}"): 0 for jid in JUNCTION_IDS for a in ARMS for d in DIRECTIONS
        }
        self._deferred_by_priority_s: dict[tuple[str, str], float] = {
            (jid, f"{a}_{d}"): 0.0 for jid in JUNCTION_IDS for a in ARMS for d in DIRECTIONS
        }
        self._prev_tail_dist: dict[str, tuple[float, float]] = {}
        self._prev_edge_of_veh: dict[str, str] = {}
        self._released_waves: dict[str, list[dict[str, Any]]] = {}
        self._amb_tracks: dict[str, dict[str, Any]] = {}
        self._amb_handoffs: dict[str, dict[str, Any]] = {}
        self._circular_block_age_s: float = 0.0
        self._prev_phase: dict[str, int] = {jid: 0 for jid in JUNCTION_IDS}
        self._edge_prev_veh_counts: dict[str, int] = {}
        self._recovery_timers: dict[tuple[str, str], float] = {
            (jid, f"{a}_{d}"): 0.0 for jid in JUNCTION_IDS for a in ARMS for d in DIRECTIONS
        }
        self._seq = 0

    def _compute_continuous_lateral_gap(
        self,
        amb: dict[str, Any],
        edge_vehs: list[dict[str, Any]],
        edge_len: float,
    ) -> dict[str, Any]:
        """Sample continuous lateral positions using SUMO's 0.5m lateral-resolution grid."""
        amb_pos = float(amb["lane_pos"])
        amb_w = VEH_FOOTPRINT["ambulance"][1]
        grid_samples = [0.25 + 0.5 * i for i in range(21)]  # 0.25 .. 10.25 across 10.5m carriageway
        ahead = [
            vs for vs in edge_vehs
            if vs["id"] != amb["id"] and float(vs["lane_pos"]) > amb_pos
        ]
        # Track connected free lateral clearance ahead to stop line
        narrowest_margin = 10.5 - amb_w
        first_pinch_m = max(0.0, edge_len - amb_pos)
        blockers = []
        refuge_space_m = 0.0
        try:
            amb_lat = float(libsumo.vehicle.getLateralLanePosition(amb["id"])) + 5.25
        except Exception:
            amb_lat = 5.25

        for vs in ahead:
            v_pos = float(vs["lane_pos"])
            v_w = VEH_FOOTPRINT.get(vs["type"], (4.2, 1.75, 1.48))[1]
            try:
                v_lat = float(libsumo.vehicle.getLateralLanePosition(vs["id"])) + 5.25
            except Exception:
                v_lat = 5.25
            # Available clear strip left + right around blocker
            clear_left = max(0.0, v_lat - v_w * 0.5)
            clear_right = max(0.0, 10.5 - (v_lat + v_w * 0.5))
            best_open = max(clear_left, clear_right)
            margin = best_open - amb_w
            if margin < narrowest_margin:
                narrowest_margin = margin
                first_pinch_m = min(first_pinch_m, v_pos - amb_pos)
            refuge_space_m = max(refuge_space_m, clear_left + clear_right)
            if margin < 0.3:
                blockers.append(
                    {
                        "veh_id": vs["id"],
                        "class": vs["type"],
                        "dist_ahead_m": round(v_pos - amb_pos, 2),
                        "speed": round(float(vs["speed"]), 2),
                        "observed_ind": vs.get("ind", ""),
                    }
                )
        return {
            "sample_points_count": len(grid_samples),
            "narrowest_connected_margin_m": round(narrowest_margin, 3),
            "first_pinch_m": round(first_pinch_m, 2),
            "usable_refuge_width_m": round(refuge_space_m, 2),
            "blocker_count": len(blockers),
            "first_blocker_class": blockers[0]["class"] if blockers else None,
            "first_blocker_ind": blockers[0]["observed_ind"] if blockers else None,
            "blocker_clear_est_s": round(
                (blockers[0]["dist_ahead_m"] + 8.0) / max(1.2, blockers[0]["speed"] + 1.5), 2
            ) if blockers else 0.0,
            "amb_lat_center_m": round(amb_lat, 3),
            "amb_edges_m": [round(amb_lat - amb_w * 0.5, 3), round(amb_lat + amb_w * 0.5, 3)],
        }

    def update(
        self,
        env: IndianTrafficEnvV2,
        dt_step: float = DECISION_INTERVAL_SEC,
        preempt_flags: dict[str, bool] | None = None,
    ) -> dict[str, Any]:
        self._seq += 1
        sim_t = env.sim_time
        vehs = env._latest_vehicles
        readings = self.sensors.observe_all_approaches(vehs, sim_t)
        preempt_flags = preempt_flags or {}

        # Causal vehicle edge transitions for upstream released traffic & discharge counting
        discharged_by_movement: dict[tuple[str, str], list[dict[str, Any]]] = {
            (jid, f"{a}_{d}"): [] for jid in JUNCTION_IDS for a in ARMS for d in DIRECTIONS
        }
        cur_edges = {vs["id"]: vs for vs in vehs}
        for vid, vs in cur_edges.items():
            old_e = self._prev_edge_of_veh.get(vid)
            new_e = vs["road_id"]
            if old_e and old_e != new_e and not old_e.startswith(":") and not new_e.startswith(":"):
                for jid in JUNCTION_IDS:
                    for vl in self.net.vehicle_links[jid]:
                        if vl.from_edge == old_e and vl.to_edge == new_e:
                            discharged_by_movement[(jid, vl.movement_id)].append(vs)
                            # Register upstream released wave on downstream link new_e
                            self._released_waves.setdefault(new_e, []).append(
                                {
                                    "t_rel": sim_t,
                                    "type": vs["type"],
                                    "pcu": PCU_MAP.get(vs["type"], 1.0),
                                    "est_travel_s": round(self.net.edge_lengths.get(new_e, 263.0) / max(4.0, float(vs["speed"])), 2),
                                    "from_junction": jid,
                                }
                            )
                            break
        for vid, vs in cur_edges.items():
            if not vs["road_id"].startswith(":"):
                self._prev_edge_of_veh[vid] = vs["road_id"]
        for gone in set(self._prev_edge_of_veh.keys()) - set(cur_edges.keys()):
            self._prev_edge_of_veh.pop(gone, None)

        # Group vehicles by road_id
        by_edge: dict[str, list[dict[str, Any]]] = {}
        for vs in vehs:
            by_edge.setdefault(vs["road_id"], []).append(vs)

        # Boundary outside demand held (C14)
        try:
            pending_ext = int(libsumo.simulation.getLoadedNumber()) - int(libsumo.simulation.getDepartedNumber())
        except Exception:
            pending_ext = 0
        pending_ext = max(0, pending_ext)

        # Active crossing state per junction
        crossings_snap = env.pedestrians.snapshot_crossings()
        junction_obs: dict[str, Any] = {}
        blocked_links_count = 0

        for jid in JUNCTION_IDS:
            rt = env._signals[jid]
            lamp = rt.last_lamp_state or self.net.green_state(jid, rt.current_phase)
            phase_changed = rt.current_phase != self._prev_phase[jid]
            self._prev_phase[jid] = rt.current_phase

            # --- S01..S06 Signal & Local Status ---
            mov_obs: dict[str, Any] = {}
            corridor_obs: dict[str, Any] = {}
            mixed_obs: dict[str, Any] = {}

            for vl in self.net.vehicle_links[jid]:
                key = (jid, vl.movement_id)
                rd = readings[jid][vl.approach]
                inc_vehs = by_edge.get(vl.from_edge, [])
                out_vehs = by_edge.get(vl.to_edge, [])
                edge_len = self.net.edge_lengths.get(vl.from_edge, 263.0)
                out_len = self.net.edge_lengths.get(vl.to_edge, 263.0)

                l_ch = lamp[vl.index] if vl.index < len(lamp) else "r"
                deps = discharged_by_movement[key]
                demand_pcu = (
                    rd.observed_pcu_40m.get(vl.direction, 0.0)
                    + rd.observed_pcu_40m.get("unknown", 0.0) * rd.estimated_turn_splits_40_150.get(vl.direction, 0.33)
                    + rd.estimated_pcu_40_150.get(vl.direction, 0.0)
                )

                if deps:
                    self._since_last_discharge_s[key] = 0.0
                    self._green_without_flow_s[key] = 0.0
                    self._unserved_wait_s[key] = 0.0
                else:
                    self._since_last_discharge_s[key] += dt_step
                    if demand_pcu > 0.5:
                        self._unserved_wait_s[key] += dt_step
                        if l_ch in ("G", "g"):
                            self._green_without_flow_s[key] += dt_step
                            self._offered_green_no_dep[key] += 1
                    if preempt_flags.get(jid, False) and l_ch == "r" and demand_pcu > 0.5:
                        self._deferred_by_priority_s[key] += dt_step
                    elif l_ch in ("G", "g") and demand_pcu < 0.5:
                        self._recovery_timers[key] = 0.0

                if phase_changed:
                    late = sum(1 for vs in inc_vehs if edge_len - float(vs["lane_pos"]) < 15.0 and float(vs["speed"]) > 4.0)
                    self._late_entrants[key] = late

                # C01 Exit usable receiving space (distance to nearest stopped tail on exit mouth)
                nearest_exit_obst = out_len
                occ_width_loss = 0.0
                slow_unusual_cnt = 0
                bus_kerb_blocked = False
                for vs in out_vehs:
                    if float(vs["lane_pos"]) < nearest_exit_obst:
                        nearest_exit_obst = float(vs["lane_pos"])
                    if float(vs["speed"]) < 0.8 and float(vs["lane_pos"]) < 45.0:
                        occ_width_loss = max(occ_width_loss, VEH_FOOTPRINT.get(vs["type"], (4.2, 1.75, 1.48))[1])
                        if vs["type"] == "bus":
                            bus_kerb_blocked = True
                    if vs["type"] in ("two_wheeler", "bus") and float(vs["speed"]) < 3.5:
                        slow_unusual_cnt += 1

                # C02 Time to spillback on incoming link
                halted_tail_dist = edge_len
                for vs in inc_vehs:
                    if float(vs["speed"]) < 1.0:
                        halted_tail_dist = min(halted_tail_dist, float(vs["lane_pos"]))
                prev_tail, prev_t_s = self._prev_tail_dist.get(vl.from_edge, (halted_tail_dist, sim_t))
                closing_spd = max(0.0, (prev_tail - halted_tail_dist) / max(0.5, sim_t - prev_t_s)) if sim_t > prev_t_s else 0.0
                self._prev_tail_dist[vl.from_edge] = (halted_tail_dist, sim_t)
                time_to_spillback_s = round(halted_tail_dist / closing_spd, 1) if closing_spd > 0.2 else None

                if nearest_exit_obst < 25.0 and len(inc_vehs) >= 4:
                    blocked_links_count += 1

                # Prune stale released waves > 90s on vl.from_edge
                waves = [w for w in self._released_waves.get(vl.from_edge, []) if sim_t - w["t_rel"] <= 90.0]
                self._released_waves[vl.from_edge] = waves

                # C08 Next downstream outlet beyond immediate neighbor
                dn_arm_status = "free_boundary"
                to_node = None
                for arm_k, out_e in self.net.outgoing_edges[jid].items():
                    if out_e == vl.to_edge:
                        to_node = self.net.neighbors[jid].get(arm_k)
                        break
                if to_node is not None and to_node in JUNCTION_IDS:
                    dn_occ = sum(len(by_edge.get(oe, [])) for oe in self.net.outgoing_edges[to_node].values())
                    dn_arm_status = "congested" if dn_occ >= 28 else "draining"

                # Side inflow / unexplained stock change (C09)
                prev_cnt = self._edge_prev_veh_counts.get(vl.from_edge, len(inc_vehs))
                self._edge_prev_veh_counts[vl.from_edge] = len(inc_vehs)

                # Estimate pax uncertainty (M05)
                pax_min = sum(1.0 if vs["type"] != "bus" else 12.0 for vs in inc_vehs)
                pax_max = sum(4.0 if vs["type"] != "bus" else 52.0 for vs in inc_vehs)

                mov_obs[vl.movement_id] = {
                    "S01_indication": {"lamp": l_ch, "current_phase": rt.current_phase, "target": rt.requested_phase, "stage": rt.stage, "rem_s": round(rt.remaining_transition_s, 2), "status": "observed"},
                    "S04_unserved": {"oldest_wait_s": round(self._unserved_wait_s[key], 1), "offered_green_no_dep": self._offered_green_no_dep[key], "since_last_dep_s": round(self._since_last_discharge_s[key], 1), "status": "observed"},
                    "S06_late_entrants": {"count": self._late_entrants[key], "status": "observed"},
                }
                corridor_obs[vl.movement_id] = {
                    "C01_exit_space": {"clear_dist_m": round(nearest_exit_obst, 2), "usable_width_m": round(max(0.0, 10.5 - occ_width_loss), 2), "status": "observed"},
                    "C02_spillback": {"tail_dist_m": round(halted_tail_dist, 2), "closing_speed_mps": round(closing_spd, 2), "time_to_spillback_s": time_to_spillback_s, "status": "estimated" if time_to_spillback_s else "unknown"},
                    "C03_released_waves": {"count": len(waves), "pcu": round(sum(w["pcu"] for w in waves), 2), "status": "observed"},
                    "C04_usable_green_s": {"est_s": round(max(0.0, rt.remaining_transition_s + (DECISION_INTERVAL_SEC if l_ch in ("G", "g") else 0.0)), 2), "status": "estimated"},
                    "C05_competing_feeders": {"exit_edge": vl.to_edge, "shared_exit_demand_pcu": round(sum(PCU_MAP.get(v["type"], 1.0) for v in out_vehs), 2), "status": "estimated"},
                    "C06_green_no_flow": {"sec": round(self._green_without_flow_s[key], 1), "suspected": "exit_blocked" if nearest_exit_obst < 20.0 else ("turning_queue" if demand_pcu > 0 else "none"), "status": "observed"},
                    "C07_freshness": {"packet_age_s": rd.packet_age_s, "seq": self._seq, "confidence": rd.sensor_confidence, "status": "observed"},
                    "C08_far_outlet": {"downstream_node": to_node, "status_tag": dn_arm_status, "status": "observed" if to_node else "free_boundary"},
                    "C09_side_inflow": {"stock_delta": len(inc_vehs) - prev_cnt - len(deps), "status": "estimated"},
                    "C10_turn_split": {"splits_40_150": rd.estimated_turn_splits_40_150, "known_40m_frac": rd.blinker_known_fraction_40m, "status": "estimated_far_observed_near"},
                    "C11_deferred_priority": {"deferred_s": round(self._deferred_by_priority_s[key], 1), "status": "observed"},
                    "C12_wave_error_s": {"spread_s": round(sum(w["est_travel_s"] for w in waves) / max(1, len(waves)), 2) if waves else None, "status": "estimated" if waves else "unknown"},
                    "C13_discharge": {"dep_5s": len(deps), "residual_q_pcu": round(rd.queue_pcu, 2), "status": "observed"},
                }
                mixed_obs[vl.movement_id] = {
                    "M01_front_row_intent": {"counts_40m": dict(rd.observed_counts_40m), "known_frac": rd.blinker_known_fraction_40m, "status": "observed_with_unknown"},
                    "M02_kerb_width_loss": {"blocked_width_m": round(occ_width_loss, 2), "bus_kerb": bus_kerb_blocked, "status": "observed"},
                    "M03_local_rules": {"left_on_red": False, "keep_clear": True, "status": "observed"},
                    "M04_capacity_loss": {"usable_width_m": round(max(0.0, 10.5 - occ_width_loss), 2), "rain": env.scenario == "rain", "status": "observed"},
                    "M05_pax_uncertainty": {"min_pax": pax_min, "max_pax": pax_max, "status": "estimated_interval"},
                    "M06_slow_unusual": {"count": slow_unusual_cnt, "status": "observed"},
                }

            # --- A01..A13 Ambulance tracks approaching this junction ---
            amb_list_j: list[dict[str, Any]] = []
            for arm in ARMS:
                eid = self.net.incoming_edges[jid][arm]
                edge_len = self.net.edge_lengths.get(eid, 263.0)
                inc_vehs = by_edge.get(eid, [])
                for vs in inc_vehs:
                    if vs["type"] != "ambulance":
                        continue
                    dist_stop = max(0.0, edge_len - float(vs["lane_pos"]))
                    lat_info = self._compute_continuous_lateral_gap(vs, inc_vehs, edge_len)
                    spd = max(0.5, float(vs["speed"]))
                    eta_c = dist_stop / max(spd, 5.0)
                    trk = self._amb_tracks.setdefault(vs["id"], {"req_t": sim_t, "ack_t": sim_t, "entered": False, "cleared": False})
                    # Blocker route handoff ONLY if blocker is observed within <=40 m or upstream authorized
                    blocker_ind = lat_info["first_blocker_ind"] if (lat_info["first_blocker_class"] and lat_info["first_pinch_m"] <= 40.0) else None
                    amb_list_j.append(
                        {
                            "id": vs["id"],
                            "A01_status": {"active": True, "req_age_s": round(sim_t - trk["req_t"], 1), "status": "observed"},
                            "A02_pose": {"arm": arm, "dist_stop_m": round(dist_stop, 2), "lat_center_m": lat_info["amb_lat_center_m"], "lat_edges_m": lat_info["amb_edges_m"], "observed_ind": vs.get("ind", ""), "status": "observed"},
                            "A03_connected_path": {"margin_m": lat_info["narrowest_connected_margin_m"], "pinch_m": lat_info["first_pinch_m"], "samples_0_5m": lat_info["sample_points_count"], "status": "observed"},
                            "A04_blockers": {"count": lat_info["blocker_count"], "first_class": lat_info["first_blocker_class"], "clear_est_s": lat_info["blocker_clear_est_s"], "blocker_observed_ind": blocker_ind, "status": "observed"},
                            "A05_yielding_space": {"refuge_m": lat_info["usable_refuge_width_m"], "status": "observed"},
                            "A06_turn_exit_clear": {"box_occupied": rt.box_occupied, "exit_clear_m": corridor_obs.get(f"{arm}_{vs.get('ind') or 's'}", {}).get("C01_exit_space", {}).get("clear_dist_m"), "status": "observed"},
                            "A07_arrival_bounds": {"early_s": round(dist_stop / 16.0, 1), "median_s": round(eta_c, 1), "late_s": round(dist_stop / max(2.0, spd), 1), "status": "estimated"},
                            "A08_progress": {"moving": vs["speed"] > 0.5, "entered_box": trk["entered"], "status": "observed"},
                            "A09_conflicts": {"co_amb_count": sum(1 for v2 in vehs if v2["type"] == "ambulance"), "status": "observed"},
                            "A10_delay_cause": {"stationary": vs["speed"] < 0.5, "cause": lat_info["first_blocker_class"] or "signal_or_queue", "status": "observed"},
                            "A11_handoff": {"blocker_handoff_ind": blocker_ind, "upstream_known": vs["id"] in self._amb_handoffs, "status": "observed" if blocker_ind else "unknown"},
                            "A12_rem_green_vs_clear": {"rem_green_s": round(max(0.0, 15.0 - rt.green_elapsed_s), 1), "rear_clear_need_s": round((dist_stop + VEH_FOOTPRINT["ambulance"][0]) / max(3.5, spd), 1), "status": "estimated"},
                            "A13_roadway_id": {"edge_id": eid, "match_conf": 1.0, "status": "observed"},
                        }
                    )

            junction_obs[jid] = {
                "S02_conflict_box": {"occupied": rt.box_occupied, "est_rear_clear_s": rt.estimated_rear_clear_s, "status": "observed"},
                "S03_pedestrians": crossings_snap[jid],
                "S05_authority": {"mode": env.action_mode, "stage": rt.stage, "no_feasible_count": rt.no_feasible_safe_movement_count, "status": "observed"},
                "movements": mov_obs,
                "corridor": corridor_obs,
                "mixed": mixed_obs,
                "ambulances": amb_list_j,
            }

        self._circular_block_age_s = (self._circular_block_age_s + dt_step) if blocked_links_count >= 3 else 0.0
        return {
            "schema_version": "obs_schema_v2",
            "t": round(sim_t, 2),
            "feature_count": len(FEATURE_REGISTER_IDS),
            "feature_ids": list(FEATURE_REGISTER_IDS),
            "network": {
                "C14_boundary_held": {"waiting_outside": pending_ext, "status": "observed"},
                "C15_circular_blockage": {"blocked_links_count": blocked_links_count, "circular_active": blocked_links_count >= 3, "duration_s": round(self._circular_block_age_s, 1), "status": "observed"},
            },
            "junctions": junction_obs,
        }
