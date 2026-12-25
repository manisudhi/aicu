"""Stable, inspectable v2 feature contract. No access to routes or simulator truth."""
from __future__ import annotations

import math
import numpy as np
from env.v2_network import ARMS, COMMON_12_MOVEMENTS, JUNCTION_IDS

# Each named scalar carries a presence bit; statuses and categories are one-hot.
# Numeric scaling is deterministic, shared with inference and independent of legacy buffers.
FIELDS = {
    "S01": "lamp current_phase target stage rem_s",
    "S02": "occupied est_rear_clear_s",
    "S03": "signal_state physical_occupancy waiting_count inside_count oldest_wait_s remaining_phase_s blind_area_active detection_confidence arrivals.green arrivals.yellow arrivals.all_red arrivals.emergency",
    "S04": "oldest_wait_s offered_green_no_dep since_last_dep_s",
    "S05": "mode stage no_feasible_count",
    "S06": "count",
    "C01": "clear_dist_m usable_width_m",
    "C02": "tail_dist_m closing_speed_mps time_to_spillback_s",
    "C03": "count pcu",
    "C04": "est_s queue_clear_s",
    "C05": "competing_feeder_pcu shared_exit_demand_pcu",
    "C06": "sec suspected",
    "C07": "packet_age_s seq confidence",
    "C08": "status_tag",
    "C09": "stock_delta feeder_inflow unexplained_inflow departed",
    "C10": "splits_40_150.l splits_40_150.s splits_40_150.r known_40m_frac",
    "C11": "deferred_s recovery_durations_s",
    "C12": "spread_s mean_arrival_error_s max_arrival_error_s samples",
    "C13": "dep_5s residual_q_pcu",
    "C14": "waiting_outside",
    "C15": "cycle_links_count blocked_directed_links circular_active duration_s",
    "M01": "counts_40m.l counts_40m.s counts_40m.r counts_40m.unknown known_frac",
    "M02": "blocked_width_m bus_kerb",
    "M03": "left_on_red keep_clear",
    "M04": "usable_width_m rain",
    "M05": "min_pax max_pax",
    "M06": "count by_class",
    "A01": "active req_age_s",
    "A02": "arm dist_stop_m lat_center_m lat_edges_m.0 lat_edges_m.1 observed_ind",
    "A03": "connected_passage_exists margin_m pinch_m samples_0_5m",
    "A04": "count first_class clear_est_s blocker_observed_ind",
    "A05": "refuge_m margin_2w_m margin_auto_m",
    "A06": "box_occupied exit_turn exit_clear_m",
    "A07": "early_s median_s late_s",
    "A08": "moving entered_box",
    "A09": "co_amb_count conflicting_at_junction shared_exit_conflicts shared_exit_status min_rel_arrival_s",
    "A10": "stationary cause",
    "A11": "blocker_handoff_ind upstream_handoff_valid age_s acked expired route_revised",
    "A12": "serving_movement rem_green_s usable_rem_green_s rear_clear_need_s can_clear_in_green",
    "A13": "edge_id match_conf",
}
STATUS = ("observed", "estimated", "unknown", "observed_with_unknown",
          "estimated_far_observed_near", "estimated_interval", "free_boundary", "stale", "observed_no_blinker")
TURN = ("l", "s", "r", "hazards", "none", "", "unseen", "unknown")
SPECIAL = ("cycle", "bicycle", "handcart", "truck", "long_truck", "wrong_way", "tractor", "auto_cargo")
CLASSES = ("bus", "car", "auto_rickshaw", "two_wheeler", "truck", "ambulance")
CATS = {
    "lamp": ("r", "y", "Y", "g", "G"),
    "current_phase": tuple(range(24)), "target": tuple(range(24)),
    "stage": ("GREEN", "YELLOW", "ALL_RED", "ALL_RED_EXTENDED", "ALL_RED_NO_FEASIBLE"),
    "mode": ("new_16p", "comb_24p", "hist_4p", "base_8p"),
    "signal_state": ("WALK", "CLEARANCE", "DONT_WALK"),
    "physical_occupancy": ("occupied", "empty"),
    "status_tag": ("congested", "draining", "free_boundary", "blocked", "clear"),
    "suspected": ("exit_blocked", "turning_queue", "none"),
    "arm": tuple(ARMS), "observed_ind": TURN, "blocker_observed_ind": TURN,
    "blocker_handoff_ind": TURN, "first_class": CLASSES, "exit_turn": TURN,
    "shared_exit_status": ("unknown", "observed"),
    "cause": CLASSES + ("signal_or_queue", "pedestrian", "spillback", "priority"),
}
MOV = ("S01", "S04", "S06")
COR = tuple(f"C{i:02}" for i in range(1, 14))
MIX = tuple(f"M{i:02}" for i in range(1, 7))
AMB = tuple(f"A{i:02}" for i in range(1, 14))


def scalar(value):
    if value is None:
        return [0., 0.]
    n = float(value)
    if not math.isfinite(n):
        raise ValueError(f"Non-finite observation {value}")
    return [math.copysign(math.log1p(abs(n)), n), 1.]


def category(value, choices):
    out = [0.] * (len(choices) + 1)
    out[choices.index(value) if value in choices else -1] = 1.
    return out


def index(group):
    return {key[:3]: value for key, value in group.items() if key[:3] in FIELDS}


def emit(dst, groups, ids, edges=()):
    for fid in ids:
        obj = groups[fid]
        if fid != "S03":
            dst.extend(category(obj["status"], STATUS))
        for field in FIELDS[fid].split():
            val = obj
            for part in field.split("."):
                if val is None:
                    break
                val = val[int(part)] if part.isdigit() else val[part]
            if field == "edge_id":
                dst.extend(category(val, edges))
            elif field in CATS:
                dst.extend(category(val, CATS[field]))
            elif field == "by_class":
                for key in SPECIAL:
                    dst.extend(scalar(val.get(key, 0) if val is not None else None))
            elif field == "recovery_durations_s":
                for n in (len(val), val[-1] if val else None, max(val, default=None)):
                    dst.extend(scalar(n))
            else:
                dst.extend(scalar(val))


def adjacency(net):
    return [[int(k == j or k in net.neighbors[j].values()) for k in JUNCTION_IDS]
            for j in JUNCTION_IDS]


def encode(world, readings, net, priority):
    if world["schema_version"] != "obs_schema_v2" or set(world["feature_ids"]) != set(FIELDS):
        raise ValueError("World-state and trainer schema differ")
    junctions, ambulances = [], []
    for ji, jid in enumerate(JUNCTION_IDS):
        node = world["junctions"][jid]
        row = category(jid, JUNCTION_IDS) + [float(priority[jid])]
        emit(row, index(node), ("S02", "S05"))
        emit(row, index(world["network"]), ("C14", "C15"))
        for arm in ARMS:
            emit(row, {"S03": node["S03_pedestrians"][arm]}, ("S03",))
            rd = readings[jid][arm]
            for v in (rd.total_pcu_150m, rd.halted_veh, rd.sensor_confidence,
                      rd.estimate_confidence, rd.occluded_fraction, rd.packet_age_s):
                row.extend(scalar(v))
            for d in ("l", "s", "r", "unknown"):
                row.extend(scalar(rd.observed_pcu_40m.get(d)))
                if d != "unknown":
                    row.extend(scalar(rd.estimated_pcu_40_150.get(d)))
        for m in COMMON_12_MOVEMENTS:
            emit(row, index(node["movements"][m]), MOV)
            emit(row, index(node["corridor"][m]), COR)
            emit(row, index(node["mixed"][m]), MIX)
        junctions.append(row)
        edges = tuple(net.incoming_edges[jid][a] for a in ARMS)
        for amb in sorted(node["ambulances"], key=lambda a: a["id"]):
            vals = []
            emit(vals, index(amb), AMB, edges)
            ambulances.append((ji, vals))
    return np.asarray(junctions, dtype=np.float32), ambulances


def ambulance_dim():
    dim = 0
    for fid in AMB:
        dim += len(STATUS) + 1
        for field in FIELDS[fid].split():
            dim += (len(ARMS) + 1 if field == "edge_id" else
                    len(CATS[field]) + 1 if field in CATS else 2)
    return dim
