from __future__ import annotations

from typing import Any

from env.v2_network import (
    ACTION_MODES,
    ARMS,
    DIRECTIONS,
    JUNCTION_IDS,
    PCU_MAP,
    PCU_REF,
    SATURATION_FLOW_VPH,
    V2NetworkRegistry,
)
from env.v2_sensors import ApproachSenseReading, ZeroLeakageSensorEngine
from env.v2_traffic_env import DECISION_INTERVAL_SEC, IndianTrafficEnvV2

S_REF = 1900.0


def movement_demand_pcu(rd: ApproachSenseReading, direction: str) -> float:
    near = float(rd.observed_pcu_40m.get(direction, 0.0))
    unk_share = float(rd.observed_pcu_40m.get("unknown", 0.0)) * float(
        rd.estimated_turn_splits_40_150.get(direction, 0.33)
    )
    far = float(rd.estimated_pcu_40_150.get(direction, 0.0))
    return near + unk_share + far


def _downstream_weighted_queue_pcu(
    net: V2NetworkRegistry,
    env: IndianTrafficEnvV2,
    jid: str,
    to_edge: str,
    readings: dict[str, dict[str, ApproachSenseReading]],
    edge_pcu: dict[str, float],
    down_movement_queues: dict[tuple[str, str], float] | None = None,
) -> float:
    arm_out = next((a for a in ARMS if net.outgoing_edges[jid].get(a) == to_edge), None)
    if arm_out is None:
        return 0.0
    to_node = net.neighbors[jid].get(arm_out)
    if to_node is None or to_node not in JUNCTION_IDS:
        return 0.0
    down_arm = next((a for a in ARMS if net.incoming_edges[to_node].get(a) == to_edge), None)
    if down_arm is None:
        return 0.0
    rd_down = readings[to_node][down_arm]
    beta = rd_down.estimated_turn_splits_40_150
    # Per-movement downstream queue PCU weighted by estimated turning proportions sum_{d'} beta_{o->d'} * Q_{o,d'}
    weighted = 0.0
    for d in DIRECTIONS:
        b_d = float(beta.get(d, 0.33))
        if down_movement_queues is not None and (to_edge, d) in down_movement_queues:
            q_od = float(down_movement_queues[(to_edge, d)])
        else:
            q_od = movement_demand_pcu(rd_down, d)
        weighted += b_d * q_od
    return weighted


def _exit_spillback_blocked_edges(env: IndianTrafficEnvV2, net: V2NetworkRegistry) -> set[str]:
    occ_mouth: dict[str, float] = {}
    occ_total: dict[str, float] = {}
    for vs in env._latest_vehicles:
        rid = vs["road_id"]
        if rid.startswith(":"):
            continue
        occ_total[rid] = occ_total.get(rid, 0.0) + float(vs["length"]) + 1.5
        if float(vs["lane_pos"]) <= 30.0 and float(vs["speed"]) < 1.0:
            occ_mouth[rid] = occ_mouth.get(rid, 0.0) + float(vs["length"]) + 1.5
    return {eid for eid, m_used in occ_mouth.items() if m_used >= 26.0 and occ_total.get(eid, 0.0) >= 120.0}

FIXED_SCHEDULES: dict[str, list[tuple[int, float]]] = {
    "hist_4p": [(4, 15.0), (5, 15.0), (6, 15.0), (7, 15.0)],
    "base_8p": [(0, 25.0), (1, 25.0), (2, 15.0), (3, 15.0), (4, 15.0), (5, 15.0), (6, 15.0), (7, 15.0)],
    "new_16p": [
        (20, 20.0), (21, 20.0), (22, 15.0), (23, 15.0),
        (8, 15.0), (9, 15.0), (10, 15.0), (11, 15.0),
    ],
    "comb_24p": [
        (0, 20.0), (1, 20.0), (2, 15.0), (3, 15.0),
        (20, 15.0), (21, 15.0), (8, 10.0), (9, 10.0), (10, 10.0), (11, 10.0),
    ],
}


class BaseV2Controller:
    name: str = "base"

    def __init__(self, action_mode: str, net: V2NetworkRegistry) -> None:
        self.action_mode = action_mode
        self.net = net
        self.allowed_phases = list(ACTION_MODES[action_mode])

    def reset(self) -> None:
        pass

    def select_actions(
        self,
        env: IndianTrafficEnvV2,
        readings: dict[str, dict[str, ApproachSenseReading]],
    ) -> tuple[dict[str, int | None], dict[str, bool]]:
        raise NotImplementedError


HIST_STAGGER_OFFSETS: dict[str, float] = {"J1": 0.0, "J2": 20.0, "J3": 40.0, "J4": 10.0, "J5": 30.0, "J6": 50.0}


class FixedTimeV2Controller(BaseV2Controller):
    name = "fixed_time"

    def __init__(self, action_mode: str, net: V2NetworkRegistry, staggered: bool | None = None) -> None:
        super().__init__(action_mode, net)
        self.schedule = FIXED_SCHEDULES[action_mode]
        self.staggered = (action_mode == "hist_4p") if staggered is None else bool(staggered)
        self._slot_idx: dict[str, int] = {jid: 0 for jid in JUNCTION_IDS}
        self._slot_elapsed: dict[str, float] = {jid: 0.0 for jid in JUNCTION_IDS}
        self.reset()

    def reset(self) -> None:
        cycle_len = sum(d for _, d in self.schedule)
        for jid in JUNCTION_IDS:
            off = (HIST_STAGGER_OFFSETS.get(jid, 0.0) % cycle_len) if self.staggered else 0.0
            idx = 0
            while idx < len(self.schedule) and off >= self.schedule[idx][1]:
                off -= self.schedule[idx][1]
                idx = (idx + 1) % len(self.schedule)
            self._slot_idx[jid] = idx
            self._slot_elapsed[jid] = off

    def select_actions(
        self,
        env: IndianTrafficEnvV2,
        readings: dict[str, dict[str, ApproachSenseReading]],
    ) -> tuple[dict[str, int | None], dict[str, bool]]:
        actions: dict[str, int | None] = {}
        for jid in JUNCTION_IDS:
            feasible, _ = env.feasible_phases(jid)
            if not feasible:
                actions[jid] = None
                continue
            idx = self._slot_idx[jid]
            target_p, dur = self.schedule[idx]
            self._slot_elapsed[jid] += DECISION_INTERVAL_SEC
            if self._slot_elapsed[jid] >= dur:
                self._slot_idx[jid] = (idx + 1) % len(self.schedule)
                self._slot_elapsed[jid] = 0.0
                target_p = self.schedule[self._slot_idx[jid]][0]
            actions[jid] = target_p if target_p in feasible else feasible[0]
        return actions, {jid: False for jid in JUNCTION_IDS}


class ActuatedV2Controller(BaseV2Controller):
    name = "actuated"

    def __init__(self, action_mode: str, net: V2NetworkRegistry, max_green_s: float = 40.0) -> None:
        super().__init__(action_mode, net)
        self.max_green_s = max_green_s

    def _movement_demand_pcu(
        self,
        rd: ApproachSenseReading,
        direction: str,
    ) -> float:
        near = float(rd.observed_pcu_40m.get(direction, 0.0))
        unk_share = float(rd.observed_pcu_40m.get("unknown", 0.0)) * float(
            rd.estimated_turn_splits_40_150.get(direction, 0.33)
        )
        far = float(rd.estimated_pcu_40_150.get(direction, 0.0))
        return near + unk_share + far

    def select_actions(
        self,
        env: IndianTrafficEnvV2,
        readings: dict[str, dict[str, ApproachSenseReading]],
    ) -> tuple[dict[str, int | None], dict[str, bool]]:
        actions: dict[str, int | None] = {}
        for jid in JUNCTION_IDS:
            feasible, _ = env.feasible_phases(jid)
            if not feasible:
                actions[jid] = None
                continue
            rt = env._signals[jid]
            # Score every feasible phase purely by observed/estimated incoming demand
            scores: dict[int, float] = {}
            for p in feasible:
                links = self.net.green_vehicle_links(jid, p)
                sc = sum(
                    self._movement_demand_pcu(readings[jid][vl.approach], vl.direction)
                    for vl in links
                )
                scores[p] = sc

            cur = rt.current_phase
            if cur in feasible and rt.green_elapsed_s < self.max_green_s and scores.get(cur, 0.0) >= 2.0:
                best_other = max((scores[p] for p in feasible if p != cur), default=0.0)
                if scores[cur] >= 0.75 * best_other:
                    actions[jid] = cur
                    continue
            best_p = max(feasible, key=lambda p: (scores[p], -len(self.net.green_vehicle_links(jid, p))))
            actions[jid] = best_p
        return actions, {jid: False for jid in JUNCTION_IDS}


class MaxPressureV2Controller(BaseV2Controller):
    """Exact Varaiya Max-Pressure with downstream beta-weighted queues, S-weights, and partial-blockage gating."""
    name = "max_pressure"

    def _phase_pressure(
        self,
        env: IndianTrafficEnvV2,
        jid: str,
        phase_idx: int,
        readings: dict[str, dict[str, ApproachSenseReading]],
        edge_pcu: dict[str, float],
        blocked_exits: set[str],
    ) -> tuple[float, bool]:
        links = self.net.green_vehicle_links(jid, phase_idx)
        pressure = 0.0
        total_pos_in = 0.0
        blocked_pos_in = 0.0
        for vl in links:
            rd_in = readings[jid][vl.approach]
            q_in = movement_demand_pcu(rd_in, vl.direction)
            if vl.to_edge in blocked_exits:
                blocked_pos_in += q_in
                total_pos_in += q_in
                continue  # Zero weight for spillback-blocked exit link (never award pressure to blocked outlet!)
            total_pos_in += q_in
            q_out = _downstream_weighted_queue_pcu(self.net, env, jid, vl.to_edge, readings, edge_pcu)
            sat_w = SATURATION_FLOW_VPH[vl.direction] / S_REF
            pressure += sat_w * ((q_in - q_out) / PCU_REF)
        partially_blocked = len(links) > 1 and total_pos_in > 0.1 and (blocked_pos_in / total_pos_in) >= 0.50
        return pressure, partially_blocked

    def select_actions(
        self,
        env: IndianTrafficEnvV2,
        readings: dict[str, dict[str, ApproachSenseReading]],
    ) -> tuple[dict[str, int | None], dict[str, bool]]:
        edge_pcu: dict[str, float] = {}
        for vs in env._latest_vehicles:
            rid = vs["road_id"]
            if not rid.startswith(":"):
                edge_pcu[rid] = edge_pcu.get(rid, 0.0) + PCU_MAP.get(vs["type"], 1.0)
        blocked_exits = _exit_spillback_blocked_edges(env, self.net)

        actions: dict[str, int | None] = {}
        for jid in JUNCTION_IDS:
            feasible, _ = env.feasible_phases(jid, check_exit_spillback=True)
            if not feasible:
                actions[jid] = None
                continue
            scored = []
            for p in feasible:
                pr, part_blk = self._phase_pressure(env, jid, p, readings, edge_pcu, blocked_exits)
                # Demote partially blocked composite phases below clean unblocked phases
                scored.append((0 if not part_blk else -1, pr, p))
            best_p = max(scored)[2]
            actions[jid] = best_p
        return actions, {jid: False for jid in JUNCTION_IDS}


def compute_authorized_emergency_requests(
    env: IndianTrafficEnvV2,
    net: V2NetworkRegistry,
    readings: dict[str, dict[str, ApproachSenseReading]],
    priority_enabled: bool = True,
) -> tuple[dict[str, bool], dict[str, dict[str, str]], list[dict[str, Any]]]:
    """Unified F02 authorized emergency request evaluator shared across controllers."""
    preempt_flags: dict[str, bool] = {jid: False for jid in JUNCTION_IDS}
    amb_arm_map: dict[str, dict[str, str]] = {jid: {} for jid in JUNCTION_IDS}
    events: list[dict[str, Any]] = []
    blocked_exits = _exit_spillback_blocked_edges(env, net)

    by_j_ambs: dict[str, list[dict[str, Any]]] = {jid: [] for jid in JUNCTION_IDS}
    for vs in env._latest_vehicles:
        if vs["type"] != "ambulance" or str(vs["road_id"]).startswith(":"):
            continue
        for jid in JUNCTION_IDS:
            for arm in ARMS:
                if net.incoming_edges[jid][arm] == vs["road_id"]:
                    elen = net.edge_lengths.get(vs["road_id"], 263.0)
                    dist = max(0.0, elen - float(vs["lane_pos"]))
                    if dist <= 150.0:
                        spd = max(3.5, float(vs["speed"]))
                        eta = dist / spd
                        raw_ind = str(vs.get("ind", ""))
                        obs_ind = raw_ind if (dist <= 40.0 and raw_ind in DIRECTIONS) else "unknown"
                        by_j_ambs[jid].append({
                            "veh_id": vs["id"],
                            "arm": arm,
                            "dist_m": round(dist, 2),
                            "eta_s": round(eta, 2),
                            "obs_ind": obs_ind,
                            "eligible": eta <= 25.0 or dist <= 120.0,
                        })
                    break

    for jid in JUNCTION_IDS:
        reqs = by_j_ambs[jid]
        if not reqs:
            continue
        eligible_reqs = [r for r in reqs if r["eligible"]]
        if not priority_enabled or not eligible_reqs:
            for r in reqs:
                events.append({
                    "t": round(env.sim_time, 2),
                    "veh_id": r["veh_id"],
                    "junction_id": jid,
                    "arm": r["arm"],
                    "dist_m": r["dist_m"],
                    "eta_s": r["eta_s"],
                    "obs_ind": r["obs_ind"],
                    "requested": bool(priority_enabled and r["eligible"]),
                    "eligible": r["eligible"],
                    "granted": False,
                    "status": "denied_disabled" if not priority_enabled else "delayed_far",
                    "reason": "priority_off" if not priority_enabled else "eta_above_25s",
                })
            continue

        feas, meta = env.feasible_phases(jid, preempt_urgent=True, check_exit_spillback=True)
        # Check which eligible requests have at least one feasible phase serving their arm & turn
        any_granted = False
        for r in eligible_reqs:
            matching_feas = [
                p for p in feas
                if any(
                    vl.approach == r["arm"]
                    and (r["obs_ind"] == "unknown" or vl.direction == r["obs_ind"])
                    and vl.to_edge not in blocked_exits
                    for vl in net.green_vehicle_links(jid, p)
                )
            ]
            if matching_feas:
                any_granted = True
                amb_arm_map[jid][r["arm"]] = r["obs_ind"]
                events.append({
                    "t": round(env.sim_time, 2),
                    "veh_id": r["veh_id"],
                    "junction_id": jid,
                    "arm": r["arm"],
                    "dist_m": r["dist_m"],
                    "eta_s": r["eta_s"],
                    "obs_ind": r["obs_ind"],
                    "requested": True,
                    "eligible": True,
                    "granted": True,
                    "status": "granted",
                    "reason": "authorized_feasible",
                })
            else:
                reason = (
                    "no_feasible_safe_movement" if meta["no_feasible_safe_movement"]
                    else ("pedestrian_crossing_lock" if meta["blocked_by_ped"] else "exit_or_min_hold_blocked")
                )
                events.append({
                    "t": round(env.sim_time, 2),
                    "veh_id": r["veh_id"],
                    "junction_id": jid,
                    "arm": r["arm"],
                    "dist_m": r["dist_m"],
                    "eta_s": r["eta_s"],
                    "obs_ind": r["obs_ind"],
                    "requested": True,
                    "eligible": True,
                    "granted": False,
                    "status": "delayed",
                    "reason": reason,
                })
        preempt_flags[jid] = any_granted
    return preempt_flags, amb_arm_map, events


class BlockerAwareNew16pController(BaseV2Controller):
    """Blocker-aware controller strictly within new_16p (8..23):
    uses shared F02 emergency authorization, anti-starvation wait pressure, and causal blocker intent.
    """
    name = "blocker_aware_16p"

    def __init__(self, net: V2NetworkRegistry, priority_enabled: bool = True) -> None:
        super().__init__("new_16p", net)
        self.priority_enabled = bool(priority_enabled)
        self._wait_s: dict[tuple[str, str], float] = {
            (jid, f"{a}_{d}"): 0.0 for jid in JUNCTION_IDS for a in ARMS for d in DIRECTIONS
        }
        self._green_no_flow_s: dict[str, float] = {jid: 0.0 for jid in JUNCTION_IDS}
        self._prev_near_pcu: dict[tuple[str, str], float] = {}
        self.last_amb_events: list[dict[str, Any]] = []

    def reset(self) -> None:
        for k in self._wait_s:
            self._wait_s[k] = 0.0
        for j in self._green_no_flow_s:
            self._green_no_flow_s[j] = 0.0
        self._prev_near_pcu.clear()
        self.last_amb_events.clear()

    def _front_row_head_blocker_dir(
        self,
        env: IndianTrafficEnvV2,
        jid: str,
        arm: str,
    ) -> str | None:
        eid = self.net.incoming_edges[jid][arm]
        elen = self.net.edge_lengths.get(eid, 263.0)
        head = [v for v in env._latest_vehicles if v["road_id"] == eid and (elen - float(v["lane_pos"])) <= 18.0]
        if not head:
            return None
        front = max(head, key=lambda v: float(v["lane_pos"]))
        ind = str(front.get("ind", ""))
        return ind if ind in DIRECTIONS else "unknown"

    def _update_flow_timers(
        self,
        env: IndianTrafficEnvV2,
        readings: dict[str, dict[str, ApproachSenseReading]],
    ) -> None:
        near_moving_by_edge: dict[str, bool] = {}
        for vs in env._latest_vehicles:
            rid = str(vs["road_id"])
            if rid.startswith(":"):
                near_moving_by_edge[rid] = True
                continue
            elen = self.net.edge_lengths.get(rid, 263.0)
            if (elen - float(vs["lane_pos"])) <= 35.0 and float(vs["speed"]) > 2.2:
                near_moving_by_edge[rid] = True

        for jid in JUNCTION_IDS:
            rt = env._signals[jid]
            cur_links = self.net.green_vehicle_links(jid, rt.current_phase)
            cur_movs = {vl.movement_id for vl in cur_links}
            draining_any = any(near_moving_by_edge.get(vl.from_edge, False) for vl in cur_links)
            for vl in self.net.vehicle_links[jid]:
                k = (jid, vl.movement_id)
                dem = movement_demand_pcu(readings[jid][vl.approach], vl.direction)
                prev_d = self._prev_near_pcu.get(k, dem)
                if vl.movement_id in cur_movs:
                    if draining_any or prev_d - dem >= 0.4 or dem < 0.5:
                        draining_any = True
                        self._wait_s[k] = 0.0
                    else:
                        self._wait_s[k] += DECISION_INTERVAL_SEC
                elif dem > 0.4:
                    self._wait_s[k] += DECISION_INTERVAL_SEC
                else:
                    self._wait_s[k] = 0.0
                self._prev_near_pcu[k] = dem
            if rt.stage == "GREEN" and cur_links and not draining_any and sum(movement_demand_pcu(readings[jid][vl.approach], vl.direction) for vl in cur_links) > 1.0:
                self._green_no_flow_s[jid] += DECISION_INTERVAL_SEC
            else:
                self._green_no_flow_s[jid] = 0.0

    def select_actions(
        self,
        env: IndianTrafficEnvV2,
        readings: dict[str, dict[str, ApproachSenseReading]],
    ) -> tuple[dict[str, int | None], dict[str, bool]]:
        edge_pcu: dict[str, float] = {}
        for vs in env._latest_vehicles:
            rid = vs["road_id"]
            if not rid.startswith(":"):
                edge_pcu[rid] = edge_pcu.get(rid, 0.0) + PCU_MAP.get(vs["type"], 1.0)
        blocked_exits = _exit_spillback_blocked_edges(env, self.net)
        self._update_flow_timers(env, readings)
        preempt_flags, amb_arm_map_all, amb_events = compute_authorized_emergency_requests(
            env, self.net, readings, priority_enabled=self.priority_enabled
        )
        self.last_amb_events = amb_events

        actions: dict[str, int | None] = {}
        for jid in JUNCTION_IDS:
            urgent = preempt_flags[jid]
            feasible, _ = env.feasible_phases(jid, preempt_urgent=urgent, check_exit_spillback=True)
            if not feasible:
                actions[jid] = None
                continue
            rt = env._signals[jid]
            stalled = self._green_no_flow_s[jid] >= 10.0
            amb_arm_map = amb_arm_map_all[jid]
            best_score = -1e9
            best_p = feasible[0]
            for p in feasible:
                links = self.net.green_vehicle_links(jid, p)
                sc = 0.0
                for vl in links:
                    if vl.to_edge in blocked_exits:
                        sc -= 6.0
                        continue
                    q_in = movement_demand_pcu(readings[jid][vl.approach], vl.direction)
                    q_out = _downstream_weighted_queue_pcu(self.net, env, jid, vl.to_edge, readings, edge_pcu)
                    sat_w = SATURATION_FLOW_VPH[vl.direction] / S_REF
                    sc += sat_w * ((q_in - q_out) / PCU_REF)
                    sc += 0.35 * min(60.0, self._wait_s[(jid, vl.movement_id)])
                    head_blk = self._front_row_head_blocker_dir(env, jid, vl.approach)
                    if head_blk == vl.direction:
                        sc += 4.0 if stalled else 1.5
                    if vl.approach in amb_arm_map:
                        req_d = amb_arm_map[vl.approach]
                        if req_d == "unknown" or req_d == vl.direction:
                            sc += 18.0
                if stalled and p == rt.current_phase and len(feasible) > 1:
                    sc -= 15.0
                if sc > best_score:
                    best_score = sc
                    best_p = p
            actions[jid] = best_p
        return actions, preempt_flags


class CondProtComb24pController(BlockerAwareNew16pController):
    """Protected 24-state controller: uses identical F02 emergency rules + unified env.feasible_phases F03 mask."""
    name = "cond_prot_24p"

    def __init__(self, net: V2NetworkRegistry, priority_enabled: bool = True) -> None:
        super().__init__(net, priority_enabled=priority_enabled)
        self.action_mode = "comb_24p"
        self.allowed_phases = list(ACTION_MODES["comb_24p"])
