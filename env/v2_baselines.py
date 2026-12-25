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


class FixedTimeV2Controller(BaseV2Controller):
    name = "fixed_time"

    def __init__(self, action_mode: str, net: V2NetworkRegistry) -> None:
        super().__init__(action_mode, net)
        self.schedule = FIXED_SCHEDULES[action_mode]
        self._slot_idx: dict[str, int] = {jid: 0 for jid in JUNCTION_IDS}
        self._slot_elapsed: dict[str, float] = {jid: 0.0 for jid in JUNCTION_IDS}

    def reset(self) -> None:
        self._slot_idx = {jid: 0 for jid in JUNCTION_IDS}
        self._slot_elapsed = {jid: 0.0 for jid in JUNCTION_IDS}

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
    """Exact Varaiya Max-Pressure using causal 40m/150m turn estimates and hard feasibility masks."""
    name = "max_pressure"

    def _edge_downstream_pcu(
        self,
        edge_id: str,
        vehicles: list[dict[str, Any]],
    ) -> float:
        total = 0.0
        for vs in vehicles:
            if vs["road_id"] == edge_id:
                total += PCU_MAP.get(vs["type"], 1.0)
        return total

    def _phase_pressure(
        self,
        jid: str,
        phase_idx: int,
        readings: dict[str, dict[str, ApproachSenseReading]],
        edge_pcu: dict[str, float],
    ) -> float:
        links = self.net.green_vehicle_links(jid, phase_idx)
        pressure = 0.0
        for vl in links:
            rd_in = readings[jid][vl.approach]
            q_in = (
                float(rd_in.observed_pcu_40m.get(vl.direction, 0.0))
                + float(rd_in.observed_pcu_40m.get("unknown", 0.0))
                * float(rd_in.estimated_turn_splits_40_150.get(vl.direction, 0.33))
                + float(rd_in.estimated_pcu_40_150.get(vl.direction, 0.0))
            )

            # Downstream junction & estimated turning split sum on outgoing edge
            to_node = self.net.neighbors[jid].get(
                next(arm for arm in ARMS if self.net.outgoing_edges[jid].get(arm) == vl.to_edge)
            )
            q_out = 0.0
            if to_node is not None and to_node in JUNCTION_IDS:
                # Find matching incoming reading at downstream junction
                for arm in ARMS:
                    if self.net.incoming_edges[to_node].get(arm) == vl.to_edge:
                        rd_down = readings[to_node][arm]
                        raw_down_pcu = edge_pcu.get(vl.to_edge, 0.0)
                        beta = rd_down.estimated_turn_splits_40_150
                        q_out = sum(beta.get(d, 0.33) for d in DIRECTIONS) * raw_down_pcu
                        break
            else:
                q_out = 0.0  # boundary exit has free outflow

            sat_w = SATURATION_FLOW_VPH[vl.direction] / S_REF
            pressure += sat_w * ((q_in - q_out) / PCU_REF)
        return pressure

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

        actions: dict[str, int | None] = {}
        for jid in JUNCTION_IDS:
            feasible, _ = env.feasible_phases(jid, check_exit_spillback=True)
            if not feasible:
                actions[jid] = None
                continue
            best_p = max(
                feasible,
                key=lambda p: self._phase_pressure(jid, p, readings, edge_pcu),
            )
            actions[jid] = best_p
        return actions, {jid: False for jid in JUNCTION_IDS}
