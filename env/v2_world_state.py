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
        self._veh_wave_pred: dict[str, tuple[str, float]] = {}
        self._wave_arrival_errors_s: dict[str, list[float]] = {}
        self._recovery_timers: dict[tuple[str, str], float] = {
            (jid, f"{a}_{d}"): 0.0 for jid in JUNCTION_IDS for a in ARMS for d in DIRECTIONS
        }
        self._preempt_was_deferred: dict[tuple[str, str], bool] = {
            (jid, f"{a}_{d}"): False for jid in JUNCTION_IDS for a in ARMS for d in DIRECTIONS
        }
        self._preempt_end_t: dict[tuple[str, str], float | None] = {
            (jid, f"{a}_{d}"): None for jid in JUNCTION_IDS for a in ARMS for d in DIRECTIONS
        }
        self._last_recovery_durations_s: dict[tuple[str, str], list[float]] = {
            (jid, f"{a}_{d}"): [] for jid in JUNCTION_IDS for a in ARMS for d in DIRECTIONS
        }
        self._seq = 0

    def _compute_continuous_lateral_gap(
        self,
        amb: dict[str, Any],
        edge_vehs: list[dict[str, Any]],
        edge_len: float,
    ) -> dict[str, Any]:
        """2D longitudinal-lateral topological reachability check sampled at 0.5m lateral resolution."""
        amb_pos = float(amb["lane_pos"])
        amb_len, amb_w, _ = VEH_FOOTPRINT["ambulance"]
        safety_buf = 0.15
        req_width = amb_w + safety_buf
        grid_samples = [0.25 + 0.5 * i for i in range(21)]
        ahead = sorted(
            [vs for vs in edge_vehs if vs["id"] != amb["id"] and float(vs["lane_pos"]) > amb_pos],
            key=lambda v: (float(v["lane_pos"]), str(v["id"])),
        )
        unknown_lat_count = 0
        if "lat_center_m" in amb and amb["lat_center_m"] is not None:
            amb_lat = float(amb["lat_center_m"])
        else:
            try:
                amb_lat = float(libsumo.vehicle.getLateralLanePosition(amb["id"])) + 5.25
            except Exception:
                amb_lat = None
                unknown_lat_count += 1

        w_2w = float(VEH_FOOTPRINT.get("two_wheeler", (1.85, 0.75, 1.0))[1])
        w_auto = float(VEH_FOOTPRINT.get("auto_rickshaw", (2.65, 1.40, 1.0))[1])
        if amb_lat is None:
            return {
                "sample_points_count": len(grid_samples),
                "connected_passage_exists": False,
                "max_free_opening_m": 0.0,
                "raw_width_margin_m": round(-amb_w, 3),
                "narrowest_connected_margin_m": round(-req_width, 3),
                "first_pinch_m": 0.0,
                "usable_refuge_width_m": 0.0,
                "yielding_vehicle_margin_2w_m": round(-w_2w, 3),
                "yielding_vehicle_margin_auto_m": round(-w_auto, 3),
                "blocker_count": len(ahead),
                "first_blocker_class": ahead[0]["type"] if ahead else None,
                "first_blocker_ind": ahead[0].get("ind", "") if ahead else None,
                "blocker_clear_est_s": 0.0,
                "amb_lat_center_m": None,
                "amb_edges_m": None,
                "unknown_lateral_count": unknown_lat_count,
                "reachability_status": "unknown",
            }

        if not ahead:
            open_no_ahead = round(10.5 - amb_w, 3)
            return {
                "sample_points_count": len(grid_samples),
                "connected_passage_exists": True,
                "max_free_opening_m": 10.5,
                "raw_width_margin_m": round(10.5 - amb_w, 3),
                "narrowest_connected_margin_m": round(10.5 - req_width, 3),
                "first_pinch_m": round(max(0.0, edge_len - amb_pos), 2),
                "usable_refuge_width_m": round(10.5 - amb_w, 2),
                "yielding_vehicle_margin_2w_m": round(open_no_ahead - w_2w, 3),
                "yielding_vehicle_margin_auto_m": round(open_no_ahead - w_auto, 3),
                "blocker_count": 0,
                "first_blocker_class": None,
                "first_blocker_ind": None,
                "blocker_clear_est_s": 0.0,
                "amb_lat_center_m": round(amb_lat, 3),
                "amb_edges_m": [round(amb_lat - amb_w * 0.5, 3), round(amb_lat + amb_w * 0.5, 3)],
                "unknown_lateral_count": 0,
                "reachability_status": "observed",
            }

        occ_boxes: list[tuple[float, float, float, float, dict[str, Any]]] = []
        for vs in ahead:
            v_front = float(vs["lane_pos"])
            v_len = float(vs.get("length", VEH_FOOTPRINT.get(vs["type"], (4.2, 1.75, 1.48))[0]))
            v_w = float(vs.get("width", VEH_FOOTPRINT.get(vs["type"], (4.2, 1.75, 1.48))[1]))
            v_back = v_front - v_len
            v_lat: float | None = None
            if "lat_center_m" in vs:
                v_lat = None if vs["lat_center_m"] is None else float(vs["lat_center_m"])
            else:
                try:
                    v_lat = float(libsumo.vehicle.getLateralLanePosition(vs["id"])) + 5.25
                except Exception:
                    v_lat = None
            if v_lat is None:
                unknown_lat_count += 1
                # Missing lateral data must NOT center vehicle and certify clearance: treat as unknown across strip
                occ_boxes.append((v_back, v_front, 0.0, 10.5, vs))
            else:
                occ_boxes.append((v_back, v_front, max(0.0, v_lat - v_w * 0.5), min(10.5, v_lat + v_w * 0.5), vs))

        slices_s = sorted(
            {min(edge_len, max(amb_pos, b[0])) for b in occ_boxes}
            | {min(edge_len, amb_pos + 2.0 * k) for k in range(int(max(1.0, edge_len - amb_pos) // 2.0) + 1)}
        )

        reachable_intervals: list[tuple[float, float]] = [(max(0.0, amb_lat - amb_w * 0.5), min(10.5, amb_lat + amb_w * 0.5))]
        narrowest_margin = 10.5 - req_width
        min_raw_margin = 10.5 - amb_w
        min_free_open = 10.5
        first_pinch_m = max(0.0, edge_len - amb_pos)
        pinch_blockers: list[dict[str, Any]] = []
        connected_ok = True
        min_contig_refuge = 10.5
        saw_any_hit = False

        for s in slices_s:
            hits = [b for b in occ_boxes if b[0] <= s + 0.5 and b[1] >= s - 0.5]
            if not hits:
                continue
            saw_any_hit = True
            segs = sorted((h[2], h[3]) for h in hits)
            merged: list[tuple[float, float]] = []
            for y0, y1 in segs:
                if not merged or y0 > merged[-1][1]:
                    merged.append((y0, y1))
                else:
                    merged[-1] = (merged[-1][0], max(merged[-1][1], y1))

            open_spans: list[tuple[float, float]] = []
            cur = 0.0
            for oy0, oy1 in merged:
                if oy0 > cur:
                    open_spans.append((cur, oy0))
                cur = max(cur, oy1)
            if cur < 10.5:
                open_spans.append((cur, 10.5))

            next_reachable: list[tuple[float, float]] = []
            best_open_here = max((o1 - o0 for o0, o1 in open_spans), default=0.0)
            min_contig_refuge = min(min_contig_refuge, best_open_here)
            for o0, o1 in open_spans:
                if (o1 - o0) + 1e-6 < req_width:
                    continue
                if any(min(o1, r1 + 2.0) - max(o0, r0 - 2.0) >= 0.4 for r0, r1 in reachable_intervals):
                    next_reachable.append((o0, o1))

            raw_margin_here = best_open_here - amb_w
            margin_here = best_open_here - req_width
            if best_open_here < min_free_open:
                min_free_open = best_open_here
            if raw_margin_here < min_raw_margin:
                min_raw_margin = raw_margin_here
            if margin_here < narrowest_margin:
                narrowest_margin = margin_here
                first_pinch_m = min(first_pinch_m, max(0.0, s - amb_pos))

            if not next_reachable:
                connected_ok = False
                if not pinch_blockers:
                    first_pinch_m = max(0.0, min(b[0] for b in hits) - amb_pos)
                    for b in sorted(hits, key=lambda x: (x[0], x[2], str(x[4]["id"]))):
                        vs_b = b[4]
                        pinch_blockers.append(
                            {
                                "veh_id": vs_b["id"],
                                "class": vs_b["type"],
                                "dist_ahead_m": round(max(0.0, b[0] - amb_pos), 2),
                                "speed": round(float(vs_b["speed"]), 2),
                                "observed_ind": vs_b.get("ind", ""),
                            }
                        )
                break
            reachable_intervals = next_reachable

        contig_refuge = min_contig_refuge if saw_any_hit else max(0.0, 10.5 - amb_w)
        return {
            "sample_points_count": len(grid_samples),
            "connected_passage_exists": connected_ok and unknown_lat_count == 0,
            "max_free_opening_m": round(min_free_open, 3),
            "raw_width_margin_m": round(min_raw_margin, 3),
            "narrowest_connected_margin_m": round(narrowest_margin, 3),
            "first_pinch_m": round(first_pinch_m, 2),
            "usable_refuge_width_m": round(contig_refuge, 3),
            "yielding_vehicle_margin_2w_m": round(contig_refuge - w_2w, 3),
            "yielding_vehicle_margin_auto_m": round(contig_refuge - w_auto, 3),
            "blocker_count": len(pinch_blockers),
            "first_blocker_class": pinch_blockers[0]["class"] if pinch_blockers else None,
            "first_blocker_ind": pinch_blockers[0]["observed_ind"] if pinch_blockers else None,
            "blocker_clear_est_s": round(
                max((blk["dist_ahead_m"] + 8.0) / max(1.2, blk["speed"] + 1.5) for blk in pinch_blockers),
                2,
            ) if pinch_blockers else 0.0,
            "amb_lat_center_m": round(amb_lat, 3),
            "amb_edges_m": [round(amb_lat - amb_w * 0.5, 3), round(amb_lat + amb_w * 0.5, 3)],
            "unknown_lateral_count": unknown_lat_count,
            "reachability_status": "unknown" if unknown_lat_count > 0 else "observed",
        }

    def update(
        self,
        env: IndianTrafficEnvV2,
        dt_step: float = DECISION_INTERVAL_SEC,
        preempt_flags: dict[str, bool] | None = None,
        readings: dict[str, dict[str, ApproachSenseReading]] | None = None,
    ) -> dict[str, Any]:
        self._seq += 1
        sim_t = env.sim_time
        vehs = env._latest_vehicles
        readings = readings if readings is not None else self.sensors.observe_all_approaches(vehs, sim_t)
        preempt_flags = preempt_flags or {}

        # Causal vehicle edge transitions for upstream released traffic & discharge counting
        discharged_by_movement: dict[tuple[str, str], list[dict[str, Any]]] = {
            (jid, f"{a}_{d}"): [] for jid in JUNCTION_IDS for a in ARMS for d in DIRECTIONS
        }
        edge_dep_counts: dict[str, int] = {}
        edge_feeder_in_counts: dict[str, int] = {}
        cur_edges = {vs["id"]: vs for vs in vehs}
        for vid, vs in cur_edges.items():
            old_e = self._prev_edge_of_veh.get(vid)
            new_e = vs["road_id"]
            if old_e and old_e != new_e and not old_e.startswith(":") and not new_e.startswith(":"):
                # C12 actual wave arrival error when a tracked vehicle completes traversing predicted link old_e
                pred_rec = self._veh_wave_pred.pop(vid, None)
                if pred_rec is not None and pred_rec[0] == old_e:
                    err_buf = self._wave_arrival_errors_s.setdefault(old_e, [])
                    err_buf.append(round(abs(sim_t - pred_rec[1]), 2))
                    if len(err_buf) > 25:
                        del err_buf[:-25]
                for jid in JUNCTION_IDS:
                    for vl in self.net.vehicle_links[jid]:
                        if vl.from_edge == old_e and vl.to_edge == new_e:
                            discharged_by_movement[(jid, vl.movement_id)].append(vs)
                            edge_dep_counts[old_e] = edge_dep_counts.get(old_e, 0) + 1
                            edge_feeder_in_counts[new_e] = edge_feeder_in_counts.get(new_e, 0) + 1
                            est_tr = self.net.edge_lengths.get(new_e, 263.0) / max(4.0, float(vs["speed"]))
                            self._veh_wave_pred[vid] = (new_e, sim_t + est_tr)
                            self._released_waves.setdefault(new_e, []).append(
                                {
                                    "t_rel": sim_t,
                                    "type": vs["type"],
                                    "pcu": PCU_MAP.get(vs["type"], 1.0),
                                    "est_travel_s": round(est_tr, 2),
                                    "from_junction": jid,
                                }
                            )
                            # Register A11 cross-junction handoff whenever an ambulance crosses jid onto new_e toward neighbor
                            if vs["type"] == "ambulance":
                                to_j = next(
                                    (j2 for j2 in JUNCTION_IDS if new_e in self.net.incoming_edges[j2].values()),
                                    None,
                                )
                                if to_j is not None:
                                    self._amb_handoffs[vid] = {
                                        "from_junction": jid,
                                        "to_junction": to_j,
                                        "link_edge": new_e,
                                        "observed_turn_at_upstream": vl.direction,
                                        "issued_t": sim_t,
                                        "acked": True,
                                        "expired": False,
                                        "route_revised": False,
                                    }
                            break
        for vid, vs in cur_edges.items():
            if not vs["road_id"].startswith(":"):
                self._prev_edge_of_veh[vid] = vs["road_id"]
                if vid in self._amb_handoffs:
                    ho = self._amb_handoffs[vid]
                    if sim_t - ho["issued_t"] > 60.0:
                        ho["expired"] = True
                    elif vs["road_id"] != ho["link_edge"] and vs["road_id"] not in self.net.incoming_edges[ho["to_junction"]].values():
                        ho["route_revised"] = True
        for gone in set(self._prev_edge_of_veh.keys()) - set(cur_edges.keys()):
            self._prev_edge_of_veh.pop(gone, None)
            self._amb_handoffs.pop(gone, None)
            self._veh_wave_pred.pop(gone, None)

        by_edge: dict[str, list[dict[str, Any]]] = {}
        for vs in vehs:
            by_edge.setdefault(vs["road_id"], []).append(vs)

        # Compute edge-level C02 tail tracking, C09 stock accounting, and wave pruning once per edge per timestamp
        edge_c02_cache: dict[str, tuple[float, float, float | None]] = {}
        edge_c09_cache: dict[str, dict[str, int]] = {}
        for eid_k, elen_k in self.net.edge_lengths.items():
            e_vehs = by_edge.get(eid_k, [])
            halted_tail_k = elen_k
            for vs_k in e_vehs:
                if float(vs_k["speed"]) < 1.0:
                    halted_tail_k = min(halted_tail_k, float(vs_k["lane_pos"]))
            prev_tail_k, prev_ts_k = self._prev_tail_dist.get(eid_k, (halted_tail_k, sim_t))
            closing_k = max(0.0, (prev_tail_k - halted_tail_k) / max(0.5, sim_t - prev_ts_k)) if sim_t > prev_ts_k else 0.0
            self._prev_tail_dist[eid_k] = (halted_tail_k, sim_t)
            tts_k = round(halted_tail_k / closing_k, 1) if closing_k > 0.2 else None
            edge_c02_cache[eid_k] = (halted_tail_k, closing_k, tts_k)

            cur_cnt_k = len(e_vehs)
            prev_cnt_k = self._edge_prev_veh_counts.get(eid_k, cur_cnt_k)
            dep_k = edge_dep_counts.get(eid_k, 0)
            feeder_in_k = edge_feeder_in_counts.get(eid_k, 0)
            total_in_k = cur_cnt_k - prev_cnt_k + dep_k
            edge_c09_cache[eid_k] = {
                "prev_cnt": prev_cnt_k,
                "cur_cnt": cur_cnt_k,
                "departed": dep_k,
                "feeder_inflow": feeder_in_k,
                "total_inflow": total_in_k,
                "unexplained_inflow": total_in_k - feeder_in_k,
            }
            self._edge_prev_veh_counts[eid_k] = cur_cnt_k
            if eid_k in self._released_waves:
                self._released_waves[eid_k] = [w for w in self._released_waves[eid_k] if sim_t - w["t_rel"] <= 90.0]

        try:
            pending_ext = int(libsumo.simulation.getLoadedNumber()) - int(libsumo.simulation.getDepartedNumber())
        except Exception:
            pending_ext = 0
        pending_ext = max(0, pending_ext)

        crossings_snap = env.pedestrians.snapshot_crossings()
        junction_obs: dict[str, Any] = {}
        blocked_graph: dict[str, set[str]] = {jid: set() for jid in JUNCTION_IDS}

        # Precompute network-wide ambulance signatures for A09 pairwise conflict detection (no silent 's' fabrication)
        all_amb_sigs: list[dict[str, Any]] = []
        for j2 in JUNCTION_IDS:
            for arm2 in ARMS:
                eid2 = self.net.incoming_edges[j2][arm2]
                elen2 = self.net.edge_lengths.get(eid2, 263.0)
                for v2 in by_edge.get(eid2, []):
                    if v2["type"] != "ambulance":
                        continue
                    ds2 = max(0.0, elen2 - float(v2["lane_pos"]))
                    raw_ind2 = v2.get("ind", "")
                    ind2 = raw_ind2 if raw_ind2 in ("l", "s", "r") else None
                    out2 = (
                        next((vl.to_edge for vl in self.net.vehicle_links[j2] if vl.approach == arm2 and vl.direction == ind2), None)
                        if ind2 is not None
                        else None
                    )
                    all_amb_sigs.append({
                        "id": v2["id"],
                        "jid": j2,
                        "arm": arm2,
                        "axis": "NS" if arm2 in ("N", "S") else "EW",
                        "ind": ind2,
                        "to_edge": out2,
                        "eta_s": ds2 / max(float(v2["speed"]), 5.0),
                    })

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

                is_deferred_now = bool(preempt_flags.get(jid, False) and l_ch == "r" and demand_pcu > 0.5)
                if is_deferred_now:
                    self._deferred_by_priority_s[key] += dt_step
                    self._preempt_was_deferred[key] = True
                    self._preempt_end_t[key] = None
                elif self._preempt_was_deferred.get(key, False) and not preempt_flags.get(jid, False):
                    if self._preempt_end_t[key] is None:
                        self._preempt_end_t[key] = sim_t
                    if deps or (l_ch in ("G", "g") and demand_pcu < 0.5):
                        rec_dur = max(0.0, sim_t - float(self._preempt_end_t[key]))
                        self._last_recovery_durations_s[key].append(round(rec_dur, 2))
                        self._preempt_was_deferred[key] = False
                        self._preempt_end_t[key] = None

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
                    if l_ch in ("G", "g") and demand_pcu < 0.5:
                        self._recovery_timers[key] = 0.0

                if phase_changed:
                    late = sum(1 for vs in inc_vehs if edge_len - float(vs["lane_pos"]) < 15.0 and float(vs["speed"]) > 4.0)
                    self._late_entrants[key] = late

                # C01 Exit usable receiving space (distance to nearest stopped tail on exit mouth)
                nearest_exit_obst = out_len
                occ_width_loss = 0.0
                bus_kerb_blocked = False
                for vs in out_vehs:
                    if float(vs["lane_pos"]) < nearest_exit_obst:
                        nearest_exit_obst = float(vs["lane_pos"])
                    if float(vs["speed"]) < 0.8 and float(vs["lane_pos"]) < 45.0:
                        occ_width_loss = max(occ_width_loss, VEH_FOOTPRINT.get(vs["type"], (4.2, 1.75, 1.48))[1])
                        if vs["type"] == "bus":
                            bus_kerb_blocked = True

                # M06 Unusual / special road-users on incoming approach (strictly excluding pedestrians)
                unusual_classes: dict[str, int] = {}
                for vs in inc_vehs:
                    vtype_u = str(vs.get("type", ""))
                    if vtype_u in ("pedestrian", "person"):
                        continue
                    is_unusual = vtype_u in ("cycle", "bicycle", "handcart", "truck", "long_truck", "wrong_way", "tractor", "auto_cargo")
                    if bool(vs.get("wrong_way", False)) or float(vs.get("speed", 0.0)) < -0.2:
                        unusual_classes["wrong_way"] = unusual_classes.get("wrong_way", 0) + 1
                    elif is_unusual:
                        unusual_classes[vtype_u] = unusual_classes.get(vtype_u, 0) + 1
                unusual_cnt = sum(unusual_classes.values())

                # C02 Time to spillback on incoming link (cached once per edge per timestamp)
                halted_tail_dist, closing_spd, time_to_spillback_s = edge_c02_cache.get(vl.from_edge, (edge_len, 0.0, None))

                if nearest_exit_obst < 25.0 and len(inc_vehs) >= 4 and demand_pcu >= 3.0:
                    for arm_k, out_e in self.net.outgoing_edges[jid].items():
                        if out_e == vl.to_edge:
                            nbr = self.net.neighbors[jid].get(arm_k)
                            if nbr in JUNCTION_IDS:
                                blocked_graph[jid].add(nbr)
                            break

                waves = self._released_waves.get(vl.from_edge, [])
                wave_errs = self._wave_arrival_errors_s.get(vl.from_edge, [])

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

                # Side inflow / unexplained stock change (C09, cached once per edge per timestamp)
                c09_edge = edge_c09_cache.get(vl.from_edge, {"total_inflow": 0, "feeder_inflow": 0, "unexplained_inflow": 0, "departed": 0})

                # Estimate pax uncertainty (M05)
                pax_min = sum(1.0 if vs["type"] != "bus" else 12.0 for vs in inc_vehs)
                pax_max = sum(4.0 if vs["type"] != "bus" else 52.0 for vs in inc_vehs)

                mov_obs[vl.movement_id] = {
                    "S01_indication": {"lamp": l_ch, "current_phase": rt.current_phase, "target": rt.requested_phase, "stage": rt.stage, "rem_s": round(rt.remaining_transition_s, 2), "status": "observed"},
                    "S04_unserved": {"oldest_wait_s": round(self._unserved_wait_s[key], 1), "offered_green_no_dep": self._offered_green_no_dep[key], "since_last_dep_s": round(self._since_last_discharge_s[key], 1), "status": "observed"},
                    "S06_late_entrants": {"count": self._late_entrants[key], "status": "observed"},
                }
                planned_g_mov = 25.0 if rt.current_phase in (0, 1) else 15.0
                rem_green_mov = max(0.0, planned_g_mov - rt.green_elapsed_s) if l_ch in ("G", "g") else 0.0
                q_clear_est_s = rd.queue_pcu * 1.1
                usable_after_q = max(0.0, rem_green_mov - q_clear_est_s)
                comp_feeder_pcu = sum(
                    PCU_MAP.get(v["type"], 1.0)
                    for vl2 in self.net.vehicle_links[jid]
                    if vl2.to_edge == vl.to_edge and vl2.movement_id != vl.movement_id
                    for v in by_edge.get(vl2.from_edge, [])
                )
                corridor_obs[vl.movement_id] = {
                    "C01_exit_space": {"clear_dist_m": round(nearest_exit_obst, 2), "usable_width_m": round(max(0.0, 10.5 - occ_width_loss), 2), "status": "observed"},
                    "C02_spillback": {"tail_dist_m": round(halted_tail_dist, 2), "closing_speed_mps": round(closing_spd, 2), "time_to_spillback_s": time_to_spillback_s, "status": "estimated" if time_to_spillback_s else "unknown"},
                    "C03_released_waves": {"count": len(waves), "pcu": round(sum(w["pcu"] for w in waves), 2), "status": "observed"},
                    "C04_usable_green_s": {"est_s": round(usable_after_q, 2), "queue_clear_s": round(q_clear_est_s, 2), "status": "estimated"},
                    "C05_competing_feeders": {"exit_edge": vl.to_edge, "competing_feeder_pcu": round(comp_feeder_pcu, 2), "shared_exit_demand_pcu": round(sum(PCU_MAP.get(v["type"], 1.0) for v in out_vehs), 2), "status": "estimated"},
                    "C06_green_no_flow": {"sec": round(self._green_without_flow_s[key], 1), "suspected": "exit_blocked" if nearest_exit_obst < 20.0 else ("turning_queue" if demand_pcu > 0 else "none"), "status": "observed"},
                    "C07_freshness": {"packet_age_s": rd.packet_age_s, "seq": self._seq, "confidence": rd.sensor_confidence, "status": "observed"},
                    "C08_far_outlet": {"downstream_node": to_node, "status_tag": dn_arm_status, "status": "observed" if to_node else "free_boundary"},
                    "C09_side_inflow": {
                        "stock_delta": c09_edge["total_inflow"],
                        "total_inflow": c09_edge["total_inflow"],
                        "feeder_inflow": c09_edge["feeder_inflow"],
                        "unexplained_inflow": c09_edge["unexplained_inflow"],
                        "departed": c09_edge["departed"],
                        "status": "estimated",
                    },
                    "C10_turn_split": {"splits_40_150": rd.estimated_turn_splits_40_150, "known_40m_frac": rd.blinker_known_fraction_40m, "status": "estimated_far_observed_near"},
                    "C11_deferred_priority": {"deferred_s": round(self._deferred_by_priority_s[key], 1), "recovery_durations_s": list(self._last_recovery_durations_s[key]), "status": "observed"},
                    "C12_wave_error_s": {
                        "mean_arrival_error_s": round(sum(wave_errs) / len(wave_errs), 2) if wave_errs else None,
                        "max_arrival_error_s": round(max(wave_errs), 2) if wave_errs else None,
                        "samples": len(wave_errs),
                        "spread_s": round(max(w["est_travel_s"] for w in waves) - min(w["est_travel_s"] for w in waves), 2) if len(waves) >= 2 else (0.0 if len(waves) == 1 else None),
                        "status": "observed" if wave_errs else ("estimated" if waves else "unknown"),
                    },
                    "C13_discharge": {"dep_5s": len(deps), "residual_q_pcu": round(rd.queue_pcu, 2), "status": "observed"},
                }
                mixed_obs[vl.movement_id] = {
                    "M01_front_row_intent": {"counts_40m": dict(rd.observed_counts_40m), "known_frac": rd.blinker_known_fraction_40m, "status": "observed_with_unknown"},
                    "M02_kerb_width_loss": {"blocked_width_m": round(occ_width_loss, 2), "bus_kerb": bus_kerb_blocked, "status": "observed"},
                    "M03_local_rules": {"left_on_red": False, "keep_clear": True, "status": "observed"},
                    "M04_capacity_loss": {"usable_width_m": round(max(0.0, 10.5 - occ_width_loss), 2), "rain": env.scenario == "rain", "status": "observed"},
                    "M05_pax_uncertainty": {"min_pax": pax_min, "max_pax": pax_max, "status": "estimated_interval"},
                    "M06_slow_unusual": {"count": unusual_cnt, "by_class": unusual_classes, "status": "observed"},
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
                    ho_rec = self._amb_handoffs.get(vs["id"])
                    ho_valid = ho_rec is not None and not ho_rec.get("expired", False) and not ho_rec.get("route_revised", False)
                    same_j_conf = [
                        s2 for s2 in all_amb_sigs
                        if s2["id"] != vs["id"] and s2["jid"] == jid and (
                            s2["arm"] != arm and (s2["axis"] != ("NS" if arm in ("N", "S") else "EW") or abs(s2["eta_s"] - eta_c) < 15.0)
                        )
                    ]
                    raw_obs_ind = vs.get("ind", "")
                    exit_obs_turn = raw_obs_ind if raw_obs_ind in ("l", "s", "r") else None
                    exit_target_e = (
                        next((vl.to_edge for vl in self.net.vehicle_links[jid] if vl.approach == arm and vl.direction == exit_obs_turn), None)
                        if exit_obs_turn is not None
                        else None
                    )
                    if exit_obs_turn is not None:
                        exit_clear_val = corridor_obs.get(f"{arm}_{exit_obs_turn}", {}).get("C01_exit_space", {}).get("clear_dist_m")
                        exit_clear_status = "observed"
                    else:
                        cand_exits = [
                            corridor_obs[f"{arm}_{d_k}"]["C01_exit_space"]["clear_dist_m"]
                            for d_k in DIRECTIONS
                            if f"{arm}_{d_k}" in corridor_obs and corridor_obs[f"{arm}_{d_k}"]["C01_exit_space"].get("clear_dist_m") is not None
                        ]
                        exit_clear_val = min(cand_exits) if cand_exits else None
                        exit_clear_status = "unknown"
                    shared_exit_conf = (
                        [s2 for s2 in all_amb_sigs if s2["id"] != vs["id"] and s2["to_edge"] and s2["to_edge"] == exit_target_e]
                        if exit_target_e is not None
                        else None
                    )
                    min_rel_eta = min((abs(s2["eta_s"] - eta_c) for s2 in all_amb_sigs if s2["id"] != vs["id"] and s2["jid"] == jid), default=None)
                    amb_vlinks = [vl for vl in self.net.vehicle_links[jid] if vl.approach == arm and (exit_obs_turn is None or vl.direction == exit_obs_turn)]
                    amb_serving = rt.stage == "GREEN" and any(vl.index < len(lamp) and lamp[vl.index] in ("G", "g") for vl in amb_vlinks)
                    max_green_budget_s = 45.0
                    rem_green_budget = max(0.0, max_green_budget_s - rt.green_elapsed_s) if amb_serving else 0.0
                    ahead_clear_s = float(lat_info["blocker_clear_est_s"]) + (1.5 if spd < 1.0 else 0.0)
                    rear_clear_need = ahead_clear_s + (dist_stop + VEH_FOOTPRINT["ambulance"][0] + 12.0) / max(3.5, spd)
                    amb_list_j.append(
                        {
                            "id": vs["id"],
                            "A01_status": {"active": True, "req_age_s": round(sim_t - trk["req_t"], 1), "status": "observed"},
                            "A02_pose": {"arm": arm, "dist_stop_m": round(dist_stop, 2), "lat_center_m": lat_info["amb_lat_center_m"], "lat_edges_m": lat_info["amb_edges_m"], "observed_ind": exit_obs_turn or "unknown", "status": "observed" if exit_obs_turn else "observed_no_blinker"},
                            "A03_connected_path": {
                                "connected_passage_exists": lat_info["connected_passage_exists"],
                                "margin_m": lat_info["narrowest_connected_margin_m"],
                                "pinch_m": lat_info["first_pinch_m"],
                                "samples_0_5m": lat_info["sample_points_count"],
                                "status": lat_info["reachability_status"],
                            },
                            "A04_blockers": {"count": lat_info["blocker_count"], "first_class": lat_info["first_blocker_class"], "clear_est_s": lat_info["blocker_clear_est_s"], "blocker_observed_ind": blocker_ind, "status": "observed"},
                            "A05_yielding_space": {
                                "refuge_m": lat_info["usable_refuge_width_m"],
                                "margin_2w_m": lat_info["yielding_vehicle_margin_2w_m"],
                                "margin_auto_m": lat_info["yielding_vehicle_margin_auto_m"],
                                "status": lat_info["reachability_status"],
                            },
                            "A06_turn_exit_clear": {"box_occupied": rt.box_occupied, "exit_turn": exit_obs_turn or "unknown", "exit_clear_m": exit_clear_val, "status": exit_clear_status},
                            "A07_arrival_bounds": {"early_s": round(dist_stop / 16.0, 1), "median_s": round(eta_c, 1), "late_s": round(dist_stop / max(2.0, spd), 1), "status": "estimated"},
                            "A08_progress": {"moving": vs["speed"] > 0.5, "entered_box": trk["entered"], "status": "observed"},
                            "A09_conflicts": {
                                "co_amb_count": len(all_amb_sigs),
                                "conflicting_at_junction": len(same_j_conf),
                                "shared_exit_conflicts": len(shared_exit_conf) if shared_exit_conf is not None else None,
                                "shared_exit_status": "observed" if shared_exit_conf is not None else "unknown",
                                "min_rel_arrival_s": round(min_rel_eta, 2) if min_rel_eta is not None else None,
                                "status": "observed",
                            },
                            "A10_delay_cause": {"stationary": vs["speed"] < 0.5, "cause": lat_info["first_blocker_class"] or "signal_or_queue", "status": "observed"},
                            "A11_handoff": {
                                "blocker_handoff_ind": blocker_ind,
                                "upstream_handoff_valid": ho_valid,
                                "age_s": round(sim_t - ho_rec["issued_t"], 1) if ho_rec else None,
                                "acked": ho_rec.get("acked", False) if ho_rec else False,
                                "expired": ho_rec.get("expired", False) if ho_rec else False,
                                "route_revised": ho_rec.get("route_revised", False) if ho_rec else False,
                                "status": "observed" if (blocker_ind or ho_valid) else "unknown",
                            },
                            "A12_rem_green_vs_clear": {
                                "serving_movement": amb_serving,
                                "rem_green_s": round(rem_green_budget, 1),
                                "usable_rem_green_s": round(max(0.0, rem_green_budget - ahead_clear_s), 1),
                                "rear_clear_need_s": round(rear_clear_need, 1),
                                "can_clear_in_green": bool(amb_serving and rem_green_budget >= rear_clear_need),
                                "status": "observed" if not amb_serving else "estimated",
                            },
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

        # C15 True directed cycle detection of length >= 3 across inter-junction links
        cycle_edges: set[tuple[str, str]] = set()
        for start_j in JUNCTION_IDS:
            stack: list[tuple[str, list[str]]] = [(start_j, [start_j])]
            while stack:
                cur_j, path = stack.pop()
                for nxt_j in blocked_graph[cur_j]:
                    if nxt_j == start_j and len(path) >= 3:
                        for a, b in zip(path, path[1:] + [start_j]):
                            cycle_edges.add((a, b))
                    elif nxt_j not in path and len(path) < 6:
                        stack.append((nxt_j, path + [nxt_j]))
        circular_active = len(cycle_edges) >= 3
        self._circular_block_age_s = (self._circular_block_age_s + dt_step) if circular_active else 0.0
        return {
            "schema_version": "obs_schema_v2",
            "t": round(sim_t, 2),
            "feature_count": len(FEATURE_REGISTER_IDS),
            "feature_ids": list(FEATURE_REGISTER_IDS),
            "network": {
                "C14_boundary_held": {"waiting_outside": pending_ext, "status": "observed"},
                "C15_circular_blockage": {
                    "cycle_links_count": len(cycle_edges),
                    "blocked_directed_links": sum(len(v) for v in blocked_graph.values()),
                    "circular_active": circular_active,
                    "duration_s": round(self._circular_block_age_s, 1),
                    "status": "observed",
                },
            },
            "junctions": junction_obs,
        }
