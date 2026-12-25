"""Observation and global state builder for the 2x3 traffic grid.

Observation layout per junction (OBS_DIM = 107, no junction ID, ~[0, 1]):
  [0..55]   4 approaches (N, E, S, W) x 14 values:
              +0..2: zone 0-25m   (pax_norm, pcu_occ, speed_ratio)
              +3..5: zone 25-75m  (pax_norm, pcu_occ, speed_ratio)
              +6..8: zone 75-150m (pax_norm, pcu_occ, speed_ratio)
              +9..10: right-turn demand near stop line (pax_norm, pcu_occ)
              +11: max wait time (norm by 120s)
              +12: ambulance flag (0 or 1)
              +13: nearest ambulance ETA (norm by 60s; 1.0 if none)
  [56..59]  4 downstream outgoing edge occupancies (N, E, S, W)
  [60..63]  current phase one-hot (4)
  [64]      time in phase (norm by max_green)
  [65]      min_green remaining (norm by min_green)
  [66]      switchable flag (1.0 if min_green satisfied else 0.0)
  [67..74]  4 approaches (N, E, S, W) x 2 geometry values:
              (total_approach_length / 300m, pocket_lane_count / 4)
  [75..106] 4 neighbor slots (N, E, S, W) x 8 values:
              [0..3]: neighbor phase one-hot
              [4]:    neighbor elapsed time in phase (norm by max_green)
              [5]:    passenger units on link from neighbor toward me (norm)
              [6]:    ambulance ETA on that link (norm; 1.0 if none)
              [7]:    binary mask (1.0 if neighbor exists else 0.0)

Global state layout (STATE_DIM = 656):
  [0..641]   concatenated observations in J1..J6 order (6 * 107)
  [642..655] PCU occupancy of the 14 directed internal links between junctions
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from env.config import (
    APPROACH_ORDER,
    FRONT_ROW_ZONE_M,
    JUNCTIONS,
    MAX_GREEN,
    MIN_GREEN,
    NORM_AMBULANCE_ETA_SEC,
    NORM_EDGE_LENGTH_M,
    NORM_LANE_COUNT,
    NORM_LINK_PAX,
    NORM_RIGHT_PAX,
    NORM_WAIT_SEC,
    NORM_ZONE_PAX,
    NUM_PHASES,
    OBS_DIM,
    OBS_PER_NEIGHBOR,
    PCU_PER_METER_PER_LANE,
    RIGHT_TURN_ZONE_M,
    STATE_DIM,
    ZONE_BOUNDS_M,
)


@dataclass(frozen=True)
class VehicleSample:
    """Lightweight snapshot of one active vehicle for obs/reward computation."""

    vid: str
    vtype: str
    edge_id: str
    lane_id: str
    lane_idx: int
    lane_pos: float
    speed: float
    waiting_time: float
    free_speed: float
    passengers: float
    pcu: float
    is_ambulance: bool


def _clip01(x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    return float(x)


def compute_vehicle_dist_and_approach(
    veh: VehicleSample,
    edge_to_approach: dict[str, tuple[str, str, bool, float, float]],
) -> tuple[str, str, float] | None:
    """Map a vehicle on an incoming edge (main or .240 pocket) to (jid, dir, dist_to_stop).

    edge_to_approach maps edge_id -> (junction_id, approach_dir, is_pocket, pocket_len, main_len).
    """
    entry = edge_to_approach.get(veh.edge_id)
    if entry is None:
        return None
    jid, app_dir, is_pocket, pocket_len, main_len = entry
    if is_pocket:
        dist = max(0.0, pocket_len - veh.lane_pos)
    else:
        dist = max(0.0, pocket_len + (main_len - veh.lane_pos))
    return jid, app_dir, dist


def build_observations_and_state(
    vehicles: list[VehicleSample],
    junction_approaches: dict[str, dict[str, dict]],
    junction_out_edges: dict[str, dict[str, str]],
    edge_to_approach: dict[str, tuple[str, str, bool, float, float]],
    internal_links: tuple[str, ...],
    link_capacities: dict[str, float],
    neighbors: dict[str, dict[str, str | None]],
    current_phase: dict[str, int],
    time_in_phase: dict[str, float],
    right_turn_vids: set[str],
    out_edge_lengths: dict[str, float],
    out_edge_lanes: dict[str, int],
    left_turn_vids: set[str] | None = None,
    straight_vids: set[str] | None = None,
) -> tuple[dict[str, np.ndarray], np.ndarray, dict[str, float], dict[str, float]]:
    """Build per-junction observations, global state, outgoing occupancies, and link pax.

    Returns:
        obs_dict: {jid: np.ndarray(OBS_DIM, float32)}
        global_state: np.ndarray(STATE_DIM, float32)
        outgoing_occ: {out_edge_id: occupancy in [0, 1]}
        link_pax: {internal_link_main_edge: total passengers}
    """
    # Group vehicles by (jid, approach_dir) with distance to stop line
    app_vehicles: dict[tuple[str, str], list[tuple[VehicleSample, float]]] = {
        (j, d): [] for j in JUNCTIONS for d in APPROACH_ORDER
    }
    # Accumulate PCU and passengers per logical link (stripping .240 suffix)
    link_pcu: dict[str, float] = {}
    link_pax: dict[str, float] = {}
    link_amb_eta: dict[str, float] = {}

    for v in vehicles:
        if v.edge_id.startswith(":"):
            continue
        base_edge = v.edge_id[:-4] if v.edge_id.endswith(".240") else v.edge_id
        link_pcu[base_edge] = link_pcu.get(base_edge, 0.0) + v.pcu
        link_pax[base_edge] = link_pax.get(base_edge, 0.0) + v.passengers

        mapped = compute_vehicle_dist_and_approach(v, edge_to_approach)
        if mapped is not None:
            jid, app_dir, dist = mapped
            app_vehicles[(jid, app_dir)].append((v, dist))
            if v.is_ambulance:
                eta = dist / max(v.speed, v.free_speed * 0.5, 5.0)
                prev = link_amb_eta.get(base_edge, float("inf"))
                if eta < prev:
                    link_amb_eta[base_edge] = eta

    # Compute outgoing edge occupancy (base edge + its .240 pocket if it enters another junction)
    outgoing_occ: dict[str, float] = {}
    for jid in JUNCTIONS:
        for app_dir in APPROACH_ORDER:
            out_edge = junction_out_edges[jid][app_dir]
            cap = link_capacities.get(out_edge, 0.0)
            if cap <= 0.0:
                length = out_edge_lengths.get(out_edge, 220.0)
                lanes = out_edge_lanes.get(out_edge, 2)
                cap = max(1.0, length * lanes * PCU_PER_METER_PER_LANE)
            outgoing_occ[out_edge] = _clip01(link_pcu.get(out_edge, 0.0) / cap)

    obs_dict: dict[str, np.ndarray] = {}
    for jid in JUNCTIONS:
        vec = np.zeros(OBS_DIM, dtype=np.float32)
        idx = 0

        # 1. Per-approach features (N, E, S, W) x 14 = 56
        for app_dir in APPROACH_ORDER:
            meta = junction_approaches[jid][app_dir]
            pocket_lanes = int(meta["pocket_lanes"])
            main_lanes = int(meta["main_lanes"])
            pocket_len = float(meta["pocket_len"])
            vlist = app_vehicles[(jid, app_dir)]

            # 3 distance zones
            for z_lo, z_hi in ZONE_BOUNDS_M:
                z_pax = 0.0
                z_pcu = 0.0
                z_spd_ratio_sum = 0.0
                z_cnt = 0
                for v, dist in vlist:
                    if z_lo <= dist < z_hi:
                        z_pax += v.passengers
                        z_pcu += v.pcu
                        z_spd_ratio_sum += _clip01(v.speed / max(v.free_speed, 1.0))
                        z_cnt += 1
                # Effective lane count inside this zone
                pocket_overlap = max(0.0, min(z_hi, pocket_len) - z_lo)
                main_overlap = max(0.0, (z_hi - z_lo) - pocket_overlap)
                eff_cap = max(
                    1.0,
                    (pocket_overlap * pocket_lanes + main_overlap * main_lanes)
                    * PCU_PER_METER_PER_LANE,
                )
                vec[idx] = _clip01(z_pax / NORM_ZONE_PAX[(z_lo, z_hi)])
                vec[idx + 1] = _clip01(z_pcu / eff_cap)
                vec[idx + 2] = _clip01(z_spd_ratio_sum / z_cnt) if z_cnt > 0 else 1.0
                idx += 3

            # Right-turn demand near stop line (dedicated pocket lane 2 or turning right)
            rt_pax = 0.0
            rt_pcu = 0.0
            lt_pcu = 0.0
            st_pcu = 0.0
            eff_rt_len = pocket_len if pocket_len > 0.0 else RIGHT_TURN_ZONE_M
            rt_cap = max(1.0, eff_rt_len * PCU_PER_METER_PER_LANE)
            lt_set = left_turn_vids or ()
            st_set = straight_vids or ()
            for v, dist in vlist:
                if dist <= RIGHT_TURN_ZONE_M:
                    if v.vid in right_turn_vids:
                        rt_pax += v.passengers
                        rt_pcu += v.pcu
                    elif v.vid in lt_set:
                        lt_pcu += v.pcu
                    elif v.vid in st_set or not st_set:
                        st_pcu += v.pcu
            vec[idx] = _clip01(rt_pax / NORM_RIGHT_PAX)
            vec[idx + 1] = _clip01(rt_pcu / rt_cap)
            vec[idx + 2] = _clip01(lt_pcu / rt_cap)
            vec[idx + 3] = _clip01(st_pcu / rt_cap)
            idx += 4

            front_lt = 0.0
            front_st = 0.0
            front_rt = 0.0
            front_cap = max(1.0, FRONT_ROW_ZONE_M * 3.0 * PCU_PER_METER_PER_LANE)
            for v, dist in vlist:
                if dist <= FRONT_ROW_ZONE_M:
                    if v.vid in right_turn_vids:
                        front_rt += v.pcu
                    elif v.vid in lt_set:
                        front_lt += v.pcu
                    elif v.vid in st_set or not st_set:
                        front_st += v.pcu
            vec[idx] = _clip01(front_lt / front_cap)
            vec[idx + 1] = _clip01(front_st / front_cap)
            vec[idx + 2] = _clip01(front_rt / front_cap)
            idx += 3

            # Max wait, ambulance flag, nearest ambulance ETA
            max_wait = 0.0
            amb_flag = 0.0
            min_amb_eta = float("inf")
            for v, dist in vlist:
                if v.waiting_time > max_wait:
                    max_wait = v.waiting_time
                if v.is_ambulance:
                    amb_flag = 1.0
                    eta = dist / max(v.speed, v.free_speed * 0.5, 5.0)
                    if eta < min_amb_eta:
                        min_amb_eta = eta

            vec[idx] = _clip01(max_wait / NORM_WAIT_SEC)
            vec[idx + 1] = amb_flag
            vec[idx + 2] = (
                _clip01(min_amb_eta / NORM_AMBULANCE_ETA_SEC)
                if amb_flag > 0.5
                else 1.0
            )
            idx += 3

        # 2. Downstream occupancies (N, E, S, W) = 4
        for app_dir in APPROACH_ORDER:
            out_edge = junction_out_edges[jid][app_dir]
            vec[idx] = outgoing_occ.get(out_edge, 0.0)
            idx += 1

        # 3. Current phase one-hot (4) + timing (3) = 7
        ph = current_phase[jid]
        if 0 <= ph < NUM_PHASES:
            vec[idx + ph] = 1.0
        idx += NUM_PHASES

        t_in = time_in_phase[jid]
        vec[idx] = _clip01(t_in / float(MAX_GREEN))
        vec[idx + 1] = _clip01(max(0.0, float(MIN_GREEN) - t_in) / float(MIN_GREEN))
        vec[idx + 2] = 1.0 if t_in >= float(MIN_GREEN) else 0.0
        idx += 3

        # 4. Approach geometry: length and lane count (4 * 2 = 8)
        for app_dir in APPROACH_ORDER:
            meta = junction_approaches[jid][app_dir]
            vec[idx] = _clip01(float(meta["total_len"]) / NORM_EDGE_LENGTH_M)
            vec[idx + 1] = _clip01(float(meta["pocket_lanes"]) / NORM_LANE_COUNT)
            idx += 2

        # 5. Neighbor slots (N, E, S, W) x 8 = 32
        for app_dir in APPROACH_ORDER:
            nbr_id = neighbors[jid][app_dir]
            if nbr_id is None:
                idx += OBS_PER_NEIGHBOR
                continue
            nbr_ph = current_phase[nbr_id]
            if 0 <= nbr_ph < NUM_PHASES:
                vec[idx + nbr_ph] = 1.0
            vec[idx + NUM_PHASES] = _clip01(time_in_phase[nbr_id] / float(MAX_GREEN))
            incoming_main = junction_approaches[jid][app_dir]["main_edge"]
            vec[idx + NUM_PHASES + 1] = _clip01(link_pax.get(incoming_main, 0.0) / NORM_LINK_PAX)
            amb_eta = link_amb_eta.get(incoming_main, float("inf"))
            vec[idx + NUM_PHASES + 2] = (
                _clip01(amb_eta / NORM_AMBULANCE_ETA_SEC)
                if amb_eta < float("inf")
                else 1.0
            )
            vec[idx + NUM_PHASES + 3] = 1.0
            idx += OBS_PER_NEIGHBOR

        assert idx == OBS_DIM, f"Observation size mismatch: {idx} != {OBS_DIM}"
        np.nan_to_num(vec, copy=False, nan=0.0, posinf=1.0, neginf=0.0)
        obs_dict[jid] = vec

    # Global state: J1..J6 observations + 14 directed internal link occupancies
    state = np.zeros(STATE_DIM, dtype=np.float32)
    offset = 0
    for jid in JUNCTIONS:
        state[offset : offset + OBS_DIM] = obs_dict[jid]
        offset += OBS_DIM
    for k, link_id in enumerate(internal_links):
        cap = max(1.0, link_capacities.get(link_id, 1.0))
        state[offset + k] = _clip01(link_pcu.get(link_id, 0.0) / cap)
    np.nan_to_num(state, copy=False, nan=0.0, posinf=1.0, neginf=0.0)

    return obs_dict, state, outgoing_occ, link_pax
