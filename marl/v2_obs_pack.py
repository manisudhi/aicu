"""V2 Structured 40-Feature Observation Packer & Traceability Map (obs_schema_v2).

Converts `WorldStateEngineV2.update(...)` nested dicts directly into fixed-shape
NumPy / PyTorch tensors with explicit epistemic masks (observed / estimated /
unknown), multi-ambulance slots, 2x3 junction adjacency, and a complete 40-ID
(`S01..S06`, `C01..C15`, `A01..A13`, `M01..M06`) slice map for zero-dead-branch
ablation verification.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from env.v2_network import ARMS, COMMON_12_MOVEMENTS, DIRECTIONS, JUNCTION_IDS, V2NetworkRegistry
from scripts.build_network import NEIGHBORS

MAX_AMB_SLOTS = 4
NUM_JUNCTIONS = len(JUNCTION_IDS)
NUM_MOVEMENTS = len(COMMON_12_MOVEMENTS)
NUM_ARMS = len(ARMS)
NUM_ACTIONS = 24

_STAGE_TO_IDX = {
    "GREEN": 0,
    "YELLOW": 1,
    "ALL_RED": 2,
    "ALL_RED_EXTENDED": 3,
    "ALL_RED_NO_FEASIBLE": 4,
}
_ARM_TO_IDX = {a: i for i, a in enumerate(ARMS)}
_IND_TO_IDX = {"l": 0, "s": 1, "r": 2, "unknown": 3, "": 3, None: 3}
_BLK_CLS_TO_IDX = {"bus": 0, "car": 1, "auto_rickshaw": 2, "two_wheeler": 3, "ambulance": 4}
_MODE_TO_IDX = {"hist_4p": 0, "base_8p": 1, "new_16p": 2, "comb_24p": 3}

# Feature counts per sub-tensor:
# mov_vec (per movement): 62 continuous/binary dims across S01,S04,S06,C01..C13,M01..M06 + epistemic masks
MOV_DIM = 62
# cross_vec (per arm crossing): 15 dims for S03
CROSS_DIM = 15
# junc_vec (per junction global/box/network): 20 dims for S02, S05, C14, C15
JUNC_DIM = 20
# amb_vec (per ambulance slot): 38 dims for A01..A13
AMB_DIM = 38

FLAT_JUNC_OBS_DIM = NUM_MOVEMENTS * MOV_DIM + NUM_ARMS * CROSS_DIM + JUNC_DIM + MAX_AMB_SLOTS * AMB_DIM
GLOBAL_STATE_DIM = NUM_JUNCTIONS * FLAT_JUNC_OBS_DIM

# Byte-exact feature ID slice registry inside a single junction's flattened vector
# Used by ablation checks to prove every single one of S01..M06 changes outputs.
def _build_feature_slices() -> dict[str, list[int]]:
    slices: dict[str, list[int]] = {f"S{i:02d}": [] for i in range(1, 7)}
    for i in range(1, 16):
        slices[f"C{i:02d}"] = []
    for i in range(1, 14):
        slices[f"A{i:02d}"] = []
    for i in range(1, 7):
        slices[f"M{i:02d}"] = []

    def add_mov(fid: str, start: int, count: int) -> None:
        for m_i in range(NUM_MOVEMENTS):
            base = m_i * MOV_DIM
            slices[fid].extend(range(base + start, base + start + count))

    add_mov("S01", 0, 7)
    add_mov("S04", 7, 3)
    add_mov("S06", 10, 1)
    add_mov("C01", 11, 2)
    add_mov("C02", 13, 4)
    add_mov("C03", 17, 2)
    add_mov("C04", 19, 2)
    add_mov("C05", 21, 2)
    add_mov("C06", 23, 3)
    add_mov("C07", 26, 2)
    add_mov("C08", 28, 3)
    add_mov("C09", 31, 4)
    add_mov("C10", 35, 5)
    add_mov("C11", 40, 2)
    add_mov("C12", 42, 6)
    add_mov("C13", 48, 2)
    add_mov("M01", 50, 4)
    add_mov("M02", 54, 2)
    add_mov("M03", 56, 2)
    add_mov("M04", 58, 2)
    add_mov("M05", 60, 1)  # plus 2 below -> wait keep exact indices!
    # Re-align M05/M06 cleanly: 62 dims total:
    slices["M05"].clear()
    slices["M06"].clear()
    # Let's index cleanly: 0..61!
    return {}


# Clean programmatic layout builder guarantees exact non-overlapping indices
MOV_LAYOUT: list[tuple[str, int]] = [
    ("S01", 7),   # 0..6
    ("S04", 3),   # 7..9
    ("S06", 1),   # 10
    ("C01", 2),   # 11..12
    ("C02", 4),   # 13..16 (tail_dist, closing_spd, tts, tts_known)
    ("C03", 2),   # 17..18
    ("C04", 2),   # 19..20
    ("C05", 2),   # 21..22
    ("C06", 3),   # 23..25
    ("C07", 2),   # 26..27
    ("C08", 3),   # 28..30
    ("C09", 4),   # 31..34
    ("C10", 5),   # 35..39
    ("C11", 2),   # 40..41
    ("C12", 6),   # 42..47 (mean_err, max_err, spread, samples, is_obs, is_est)
    ("C13", 2),   # 48..49
    ("M01", 4),   # 50..53
    ("M02", 2),   # 54..55
    ("M03", 2),   # 56..57
    ("M04", 2),   # 58..59
    ("M05", 2),   # 60..61 (min_pax, max_pax)
    ("M06", 4),   # 62..65 (unusual_cnt, wrong_way, cycle_or_hc, long_truck)
]
MOV_DIM = sum(c for _, c in MOV_LAYOUT)  # 66

CROSS_LAYOUT: list[tuple[str, int]] = [
    ("S03", 15),
]
CROSS_DIM = 15

JUNC_LAYOUT: list[tuple[str, int]] = [
    ("S02", 2),   # box_occupied, est_rear_clear_s
    ("S05", 7),   # mode_norm, stage_onehot(5), no_feasible_count
    ("C14", 1),   # waiting_outside
    ("C15", 4),   # circular_active, cycle_links_count, blocked_directed_links, duration_s
]
JUNC_DIM = sum(c for _, c in JUNC_LAYOUT)  # 14

AMB_LAYOUT: list[tuple[str, int]] = [
    ("A01", 2),   # active, req_age_s
    ("A02", 11),  # arm_oh(4), dist_stop, lat_c, lat_lo, lat_hi, lat_known, ind_oh(2: l,s,r -> 3? wait make ind_oh 4 -> sum 13!)
]
# Explicit exact AMB layout summing cleanly:
AMB_LAYOUT = [
    ("A01", 2),   # 0..1: active, req_age_s
    ("A02", 13),  # 2..14: arm_oh(4), dist_stop, lat_c, lat_lo, lat_hi, lat_known, ind_oh(4)
    ("A03", 5),   # 15..19: connected_ok, margin_m, pinch_m, samples_norm, observed_ok
    ("A04", 6),   # 20..25: count, clear_est_s, blk_cls_oh(4)
    ("A05", 3),   # 26..28: refuge_m, margin_2w, margin_auto
    ("A06", 4),   # 29..32: box_occ, exit_clear_m, exit_known, exit_unk
    ("A07", 3),   # 33..35: early_s, median_s, late_s
    ("A08", 2),   # 36..37: moving, entered_box
    ("A09", 5),   # 38..42: co_amb, conf_j, shared_exit, shared_exit_known, min_rel_eta
    ("A10", 2),   # 43..44: stationary, blocker_cause
    ("A11", 5),   # 45..49: has_ho, upstream_valid, age_s, acked, expired_or_rev
    ("A12", 5),   # 50..54: serving, rem_green, usable_rem, rear_clear_need, can_clear
    ("A13", 1),   # 55: match_conf
]
AMB_DIM = sum(c for _, c in AMB_LAYOUT)  # 56

FLAT_JUNC_OBS_DIM = NUM_MOVEMENTS * MOV_DIM + NUM_ARMS * CROSS_DIM + JUNC_DIM + MAX_AMB_SLOTS * AMB_DIM
GLOBAL_STATE_DIM = NUM_JUNCTIONS * FLAT_JUNC_OBS_DIM


def compute_feature_slice_map() -> dict[str, list[int]]:
    smap: dict[str, list[int]] = {}
    # Movement block
    off = 0
    for fid, cnt in MOV_LAYOUT:
        smap.setdefault(fid, [])
        for m_i in range(NUM_MOVEMENTS):
            base = m_i * MOV_DIM + off
            smap[fid].extend(range(base, base + cnt))
        off += cnt
    # Crossings block
    c_base = NUM_MOVEMENTS * MOV_DIM
    c_off = 0
    for fid, cnt in CROSS_LAYOUT:
        smap.setdefault(fid, [])
        for a_i in range(NUM_ARMS):
            base = c_base + a_i * CROSS_DIM + c_off
            smap[fid].extend(range(base, base + cnt))
        c_off += cnt
    # Junction block
    j_base = c_base + NUM_ARMS * CROSS_DIM
    j_off = 0
    for fid, cnt in JUNC_LAYOUT:
        smap.setdefault(fid, []).extend(range(j_base + j_off, j_base + j_off + cnt))
        j_off += cnt
    # Ambulance slots block
    a_base = j_base + JUNC_DIM
    a_off = 0
    for fid, cnt in AMB_LAYOUT:
        smap.setdefault(fid, [])
        for s_i in range(MAX_AMB_SLOTS):
            base = a_base + s_i * AMB_DIM + a_off
            smap[fid].extend(range(base, base + cnt))
        a_off += cnt
    return smap


FEATURE_SLICE_MAP: dict[str, list[int]] = compute_feature_slice_map()


def build_junction_adjacency() -> np.ndarray:
    """6x6 symmetric adjacency matrix (with self-loops) for the 2x3 J1..J6 graph."""
    adj = np.eye(NUM_JUNCTIONS, dtype=np.float32)
    idx_map = {jid: i for i, jid in enumerate(JUNCTION_IDS)}
    for jid, nbrs in NEIGHBORS.items():
        i = idx_map[jid]
        for n_jid in nbrs.values():
            if n_jid in idx_map:
                j = idx_map[n_jid]
                adj[i, j] = 1.0
                adj[j, i] = 1.0
    return adj


def pack_world_state_v2(ws_obs: dict[str, Any]) -> dict[str, np.ndarray]:
    """Pack WorldStateEngineV2 snapshot dict into fixed-size float32 arrays.

    Returns:
      obs: (6, FLAT_JUNC_OBS_DIM) local+neighbor+amb structured observation per junction
      state: (GLOBAL_STATE_DIM,) global central-critic state vector
      amb_slot_mask: (6, MAX_AMB_SLOTS) boolean active ambulance slots
      adjacency: (6, 6) graph adjacency matrix
    """
    obs = np.zeros((NUM_JUNCTIONS, FLAT_JUNC_OBS_DIM), dtype=np.float32)
    amb_slot_mask = np.zeros((NUM_JUNCTIONS, MAX_AMB_SLOTS), dtype=bool)
    net_o = ws_obs.get("network", {})
    c14_wait = float(net_o.get("C14_boundary_held", {}).get("waiting_outside", 0.0))
    c15 = net_o.get("C15_circular_blockage", {})

    for j_idx, jid in enumerate(JUNCTION_IDS):
        jo = ws_obs["junctions"][jid]
        vec = obs[j_idx]

        # 1. 12 Movements (66 dims each)
        movs = jo["movements"]
        cors = jo["corridor"]
        mixs = jo["mixed"]
        for m_i, m_id in enumerate(COMMON_12_MOVEMENTS):
            base = m_i * MOV_DIM
            mv = movs[m_id]
            cr = cors[m_id]
            mx = mixs[m_id]

            s01 = mv["S01_indication"]
            lamp = str(s01.get("lamp", "r"))
            s04 = mv["S04_unserved"]
            s06 = mv["S06_late_entrants"]
            c01 = cr["C01_exit_space"]
            c02 = cr["C02_spillback"]
            c03 = cr["C03_released_waves"]
            c04 = cr["C04_usable_green_s"]
            c05 = cr["C05_competing_feeders"]
            c06 = cr["C06_green_no_flow"]
            c07 = cr["C07_freshness"]
            c08 = cr["C08_far_outlet"]
            c09 = cr["C09_side_inflow"]
            c10 = cr["C10_turn_split"]
            c11 = cr["C11_deferred_priority"]
            c12 = cr["C12_wave_error_s"]
            c13 = cr["C13_discharge"]
            m01 = mx["M01_front_row_intent"]
            m02 = mx["M02_kerb_width_loss"]
            m03 = mx["M03_local_rules"]
            m04 = mx["M04_capacity_loss"]
            m05 = mx["M05_pax_uncertainty"]
            m06 = mx["M06_slow_unusual"]

            rec = np.zeros(MOV_DIM, dtype=np.float32)
            # S01 (0..6)
            rec[0] = 1.0 if lamp in ("G", "g") else 0.0
            rec[1] = 1.0 if lamp in ("y", "Y") else 0.0
            rec[2] = 1.0 if lamp == "r" else 0.0
            rec[3] = float(s01.get("current_phase", 0)) / 23.0
            rec[4] = float(s01.get("target", 0)) / 23.0
            rec[5] = float(_STAGE_TO_IDX.get(str(s01.get("stage", "GREEN")), 0)) / 4.0
            rec[6] = min(1.0, float(s01.get("rem_s", 0.0)) / 15.0)
            # S04 (7..9)
            rec[7] = min(1.0, float(s04.get("oldest_wait_s", 0.0)) / 120.0)
            rec[8] = min(1.0, float(s04.get("offered_green_no_dep", 0)) / 10.0)
            rec[9] = min(1.0, float(s04.get("since_last_dep_s", 0.0)) / 120.0)
            # S06 (10)
            rec[10] = min(1.0, float(s06.get("count", 0)) / 10.0)
            # C01 (11..12)
            rec[11] = min(1.0, float(c01.get("clear_dist_m", 250.0)) / 260.0)
            rec[12] = float(c01.get("usable_width_m", 10.5)) / 10.5
            # C02 (13..16)
            rec[13] = min(1.0, float(c02.get("tail_dist_m", 260.0)) / 260.0)
            rec[14] = min(1.0, float(c02.get("closing_speed_mps", 0.0)) / 15.0)
            tts = c02.get("time_to_spillback_s")
            rec[15] = min(1.0, float(tts) / 120.0) if tts is not None else 1.0
            rec[16] = 1.0 if tts is not None else 0.0
            # C03 (17..18)
            rec[17] = min(1.0, float(c03.get("count", 0)) / 25.0)
            rec[18] = min(1.0, float(c03.get("pcu", 0.0)) / 40.0)
            # C04 (19..20)
            rec[19] = min(1.0, float(c04.get("est_s", 0.0)) / 45.0)
            rec[20] = min(1.0, float(c04.get("queue_clear_s", 0.0)) / 60.0)
            # C05 (21..22)
            rec[21] = min(1.0, float(c05.get("competing_feeder_pcu", 0.0)) / 60.0)
            rec[22] = min(1.0, float(c05.get("shared_exit_demand_pcu", 0.0)) / 60.0)
            # C06 (23..25)
            rec[23] = min(1.0, float(c06.get("sec", 0.0)) / 60.0)
            rec[24] = 1.0 if c06.get("suspected") == "exit_blocked" else 0.0
            rec[25] = 1.0 if c06.get("suspected") == "turning_queue" else 0.0
            # C07 (26..27)
            rec[26] = min(1.0, float(c07.get("packet_age_s", 0.0)) / 5.0)
            rec[27] = float(c07.get("confidence", 1.0))
            # C08 (28..30)
            dn_tag = str(c08.get("status_tag", "free_boundary"))
            rec[28] = 1.0 if dn_tag == "congested" else 0.0
            rec[29] = 1.0 if dn_tag == "draining" else 0.0
            rec[30] = 1.0 if dn_tag == "free_boundary" else 0.0
            # C09 (31..34)
            rec[31] = max(-1.0, min(1.0, float(c09.get("total_inflow", c09.get("stock_delta", 0))) / 20.0))
            rec[32] = min(1.0, float(c09.get("feeder_inflow", 0)) / 20.0)
            rec[33] = max(-1.0, min(1.0, float(c09.get("unexplained_inflow", 0)) / 20.0))
            rec[34] = min(1.0, float(c09.get("departed", 0)) / 20.0)
            # C10 (35..39)
            sp = c10.get("splits_40_150", {})
            rec[35] = float(sp.get("l", 0.25))
            rec[36] = float(sp.get("s", 0.50))
            rec[37] = float(sp.get("r", 0.25))
            kf = c10.get("known_40m_frac")
            rec[38] = float(kf) if kf is not None else 0.0
            rec[39] = 1.0 if kf is not None else 0.0
            # C11 (40..41)
            rec[40] = min(1.0, float(c11.get("deferred_s", 0.0)) / 180.0)
            recs_d = c11.get("recovery_durations_s", [])
            rec[41] = min(1.0, float(recs_d[-1]) / 60.0) if recs_d else 0.0
            # C12 (42..47)
            err_m = c12.get("mean_arrival_error_s")
            err_x = c12.get("max_arrival_error_s")
            spr = c12.get("spread_s")
            rec[42] = min(1.0, float(err_m) / 30.0) if err_m is not None else 0.0
            rec[43] = min(1.0, float(err_x) / 30.0) if err_x is not None else 0.0
            rec[44] = min(1.0, float(spr) / 30.0) if spr is not None else 0.0
            rec[45] = min(1.0, float(c12.get("samples", 0)) / 25.0)
            rec[46] = 1.0 if c12.get("status") == "observed" else 0.0
            rec[47] = 1.0 if c12.get("status") == "estimated" else 0.0
            # C13 (48..49)
            rec[48] = min(1.0, float(c13.get("dep_5s", 0)) / 20.0)
            rec[49] = min(1.0, float(c13.get("residual_q_pcu", 0.0)) / 50.0)
            # M01 (50..53)
            c40 = m01.get("counts_40m", {})
            rec[50] = min(1.0, float(c40.get("l", 0)) / 15.0)
            rec[51] = min(1.0, float(c40.get("s", 0)) / 15.0)
            rec[52] = min(1.0, float(c40.get("r", 0)) / 15.0)
            rec[53] = min(1.0, float(c40.get("unknown", 0)) / 15.0)
            # M02 (54..55)
            rec[54] = float(m02.get("blocked_width_m", 0.0)) / 10.5
            rec[55] = 1.0 if m02.get("bus_kerb", False) else 0.0
            # M03 (56..57)
            rec[56] = 1.0 if m03.get("keep_clear", True) else 0.0
            rec[57] = 1.0 if m03.get("left_on_red", False) else 0.0
            # M04 (58..59)
            rec[58] = float(m04.get("usable_width_m", 10.5)) / 10.5
            rec[59] = 1.0 if m04.get("rain", False) else 0.0
            # M05 (60..61)
            rec[60] = min(1.0, float(m05.get("min_pax", 0.0)) / 300.0)
            rec[61] = min(1.0, float(m05.get("max_pax", 0.0)) / 600.0)
            # M06 (62..65)
            by_cls = m06.get("by_class", {})
            rec[62] = min(1.0, float(m06.get("count", 0)) / 10.0)
            rec[63] = min(1.0, float(by_cls.get("wrong_way", 0)) / 5.0)
            rec[64] = min(1.0, float(by_cls.get("cycle", 0) + by_cls.get("handcart", 0) + by_cls.get("bicycle", 0)) / 5.0)
            rec[65] = min(1.0, float(by_cls.get("long_truck", 0) + by_cls.get("truck", 0)) / 5.0)

            vec[base : base + MOV_DIM] = rec

        # 2. 4 Crossings S03 (15 dims each)
        c_base = NUM_MOVEMENTS * MOV_DIM
        peds_j = jo["S03_pedestrians"]
        for a_i, arm in enumerate(ARMS):
            st = peds_j[arm]
            cr_b = c_base + a_i * CROSS_DIM
            crec = np.zeros(CROSS_DIM, dtype=np.float32)
            sig = str(st.get("signal_state", "DONT_WALK"))
            crec[0] = 1.0 if sig == "WALK" else 0.0
            crec[1] = 1.0 if sig == "CLEARANCE" else 0.0
            crec[2] = 1.0 if sig == "DONT_WALK" else 0.0
            crec[3] = 1.0 if st.get("physical_occupancy") == "occupied" else 0.0
            crec[4] = min(1.0, float(st.get("waiting_count", 0)) / 25.0)
            crec[5] = min(1.0, float(st.get("inside_count", 0)) / 25.0)
            crec[6] = min(1.0, float(st.get("oldest_wait_s", 0.0)) / 90.0)
            crec[7] = min(1.0, float(st.get("remaining_phase_s", 0.0)) / 20.0)
            crec[8] = 1.0 if st.get("blind_area_active", False) else 0.0
            crec[9] = float(st.get("detection_confidence", 0.98))
            arr = st.get("arrivals", {})
            crec[10] = min(1.0, float(arr.get("green", 0)) / 50.0)
            crec[11] = min(1.0, float(arr.get("yellow", 0)) / 50.0)
            crec[12] = min(1.0, float(arr.get("all_red", 0)) / 50.0)
            crec[13] = min(1.0, float(arr.get("emergency", 0)) / 50.0)
            crec[14] = 1.0  # sensor status active
            vec[cr_b : cr_b + CROSS_DIM] = crec

        # 3. Junction & Network S02, S05, C14, C15 (14 dims)
        j_base = c_base + NUM_ARMS * CROSS_DIM
        s02 = jo["S02_conflict_box"]
        s05 = jo["S05_authority"]
        jvec = np.zeros(JUNC_DIM, dtype=np.float32)
        jvec[0] = 1.0 if s02.get("occupied", False) else 0.0
        jvec[1] = min(1.0, float(s02.get("est_rear_clear_s", 0.0)) / 20.0)
        jvec[2] = float(_MODE_TO_IDX.get(str(s05.get("mode", "comb_24p")), 3)) / 3.0
        stg_idx = _STAGE_TO_IDX.get(str(s05.get("stage", "GREEN")), 0)
        jvec[3 + stg_idx] = 1.0
        jvec[8] = min(1.0, float(s05.get("no_feasible_count", 0)) / 20.0)
        jvec[9] = min(1.0, c14_wait / 300.0)
        jvec[10] = 1.0 if c15.get("circular_active", False) else 0.0
        jvec[11] = min(1.0, float(c15.get("cycle_links_count", 0)) / 6.0)
        jvec[12] = min(1.0, float(c15.get("blocked_directed_links", 0)) / 14.0)
        jvec[13] = min(1.0, float(c15.get("duration_s", 0.0)) / 120.0)
        vec[j_base : j_base + JUNC_DIM] = jvec

        # 4. Multi-Ambulance Slots A01..A13 (sorted by nearest stop distance)
        a_base = j_base + JUNC_DIM
        ambs_sorted = sorted(
            jo.get("ambulances", []),
            key=lambda a: (float(a.get("A02_pose", {}).get("dist_stop_m", 999.0)), str(a.get("id", ""))),
        )[:MAX_AMB_SLOTS]
        for s_i, amb in enumerate(ambs_sorted):
            amb_slot_mask[j_idx, s_i] = True
            ab = a_base + s_i * AMB_DIM
            avec = np.zeros(AMB_DIM, dtype=np.float32)
            a01 = amb["A01_status"]
            a02 = amb["A02_pose"]
            a03 = amb["A03_connected_path"]
            a04 = amb["A04_blockers"]
            a05 = amb["A05_yielding_space"]
            a06 = amb["A06_turn_exit_clear"]
            a07 = amb["A07_arrival_bounds"]
            a08 = amb["A08_progress"]
            a09 = amb["A09_conflicts"]
            a10 = amb["A10_delay_cause"]
            a11 = amb["A11_handoff"]
            a12 = amb["A12_rem_green_vs_clear"]
            a13 = amb["A13_roadway_id"]

            # A01 (0..1)
            avec[0] = 1.0 if a01.get("active", True) else 0.0
            avec[1] = min(1.0, float(a01.get("req_age_s", 0.0)) / 120.0)
            # A02 (2..14)
            avec[2 + _ARM_TO_IDX.get(str(a02.get("arm", "N")), 0)] = 1.0
            avec[6] = min(1.0, float(a02.get("dist_stop_m", 260.0)) / 260.0)
            lat_c = a02.get("lat_center_m")
            edges_l = a02.get("lat_edges_m") or [0.0, 0.0]
            avec[7] = float(lat_c) / 10.5 if lat_c is not None else 0.0
            avec[8] = float(edges_l[0]) / 10.5 if lat_c is not None else 0.0
            avec[9] = float(edges_l[1]) / 10.5 if lat_c is not None else 0.0
            avec[10] = 1.0 if lat_c is not None else 0.0
            avec[11 + _IND_TO_IDX.get(a02.get("observed_ind"), 3)] = 1.0
            # A03 (15..19)
            avec[15] = 1.0 if a03.get("connected_passage_exists", False) else 0.0
            avec[16] = max(-1.0, min(1.0, float(a03.get("margin_m", 0.0)) / 5.0))
            avec[17] = min(1.0, float(a03.get("pinch_m", 0.0)) / 260.0)
            avec[18] = min(1.0, float(a03.get("samples_0_5m", 0)) / 21.0)
            avec[19] = 1.0 if a03.get("status") == "observed" else 0.0
            # A04 (20..25)
            avec[20] = min(1.0, float(a04.get("count", 0)) / 10.0)
            avec[21] = min(1.0, float(a04.get("clear_est_s", 0.0)) / 60.0)
            b_idx = _BLK_CLS_TO_IDX.get(str(a04.get("first_class", "")))
            if b_idx is not None and b_idx < 4:
                avec[22 + b_idx] = 1.0
            # A05 (26..28)
            avec[26] = float(a05.get("refuge_m", 0.0)) / 10.5
            avec[27] = max(-1.0, min(1.0, float(a05.get("margin_2w_m", 0.0)) / 5.0))
            avec[28] = max(-1.0, min(1.0, float(a05.get("margin_auto_m", 0.0)) / 5.0))
            # A06 (29..32)
            avec[29] = 1.0 if a06.get("box_occupied", False) else 0.0
            ex_d = a06.get("exit_clear_m")
            avec[30] = min(1.0, float(ex_d) / 260.0) if ex_d is not None else 0.0
            avec[31] = 1.0 if a06.get("status") == "observed" else 0.0
            avec[32] = 1.0 if a06.get("status") == "unknown" else 0.0
            # A07 (33..35)
            avec[33] = min(1.0, float(a07.get("early_s", 0.0)) / 90.0)
            avec[34] = min(1.0, float(a07.get("median_s", 0.0)) / 90.0)
            avec[35] = min(1.0, float(a07.get("late_s", 0.0)) / 120.0)
            # A08 (36..37)
            avec[36] = 1.0 if a08.get("moving", False) else 0.0
            avec[37] = 1.0 if a08.get("entered_box", False) else 0.0
            # A09 (38..42)
            avec[38] = min(1.0, float(a09.get("co_amb_count", 0)) / 8.0)
            avec[39] = min(1.0, float(a09.get("conflicting_at_junction", 0)) / 4.0)
            sh_c = a09.get("shared_exit_conflicts")
            avec[40] = min(1.0, float(sh_c) / 4.0) if sh_c is not None else 0.0
            avec[41] = 1.0 if a09.get("shared_exit_status") == "observed" else 0.0
            mrel = a09.get("min_rel_arrival_s")
            avec[42] = min(1.0, float(mrel) / 60.0) if mrel is not None else 1.0
            # A10 (43..44)
            avec[43] = 1.0 if a10.get("stationary", False) else 0.0
            avec[44] = 0.0 if a10.get("cause") == "signal_or_queue" else 1.0
            # A11 (45..49)
            avec[45] = 1.0 if a11.get("blocker_handoff_ind") else 0.0
            avec[46] = 1.0 if a11.get("upstream_handoff_valid") else 0.0
            ho_age = a11.get("age_s")
            avec[47] = min(1.0, float(ho_age) / 60.0) if ho_age is not None else 1.0
            avec[48] = 1.0 if a11.get("acked", False) else 0.0
            avec[49] = 1.0 if (a11.get("expired", False) or a11.get("route_revised", False)) else 0.0
            # A12 (50..54)
            avec[50] = 1.0 if a12.get("serving_movement", False) else 0.0
            avec[51] = min(1.0, float(a12.get("rem_green_s", 0.0)) / 45.0)
            avec[52] = min(1.0, float(a12.get("usable_rem_green_s", 0.0)) / 45.0)
            avec[53] = min(1.0, float(a12.get("rear_clear_need_s", 0.0)) / 45.0)
            avec[54] = 1.0 if a12.get("can_clear_in_green", False) else 0.0
            # A13 (55)
            avec[55] = float(a13.get("match_conf", 1.0))

            vec[ab : ab + AMB_DIM] = avec

    return {
        "obs": obs,
        "state": obs.reshape(-1),
        "amb_slot_mask": amb_slot_mask,
        "adjacency": build_junction_adjacency(),
    }
