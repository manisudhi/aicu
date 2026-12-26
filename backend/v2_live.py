from __future__ import annotations

import json
import multiprocessing as mp
import os
import queue
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from env.config import ROOT

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.protocol import (  # noqa: E402
    MAX_SPEED,
    MIN_SPEED,
    build_controller_ack_message,
    build_error_message,
    build_reset_done_message,
    is_preemption_controller,
)
from backend.scenario_director import ScenarioDirector  # noqa: E402
from env.v2_baselines import (  # noqa: E402
    ActuatedV2Controller,
    BlockerAwareNew16pController,
    CondProtComb24pController,
    FixedTimeV2Controller,
    MaxPressureV2Controller,
    compute_authorized_emergency_requests,
)
from env.v2_network import JUNCTION_IDS, V2_NET_XML, V2_TLS_PHASES_JSON, V2NetworkRegistry  # noqa: E402
from env.v2_sensors import ZeroLeakageSensorEngine  # noqa: E402
from env.v2_traffic_env import DECISION_INTERVAL_SEC, IndianTrafficEnvV2  # noqa: E402
from env.v2_world_state import WorldStateEngineV2  # noqa: E402
from scripts.make_demand_v2 import MANIFEST_V2_PATH  # noqa: E402
from scripts.sumo_setup import ensure_sumo_tools_on_path  # noqa: E402

ensure_sumo_tools_on_path()
import libsumo  # type: ignore  # noqa: E402


def _resolve_v2_route(scenario: str) -> Path:
    manifest = json.loads(MANIFEST_V2_PATH.read_text(encoding="utf-8"))
    if scenario in manifest["scenarios"]:
        return ROOT / manifest["scenarios"][scenario]["canonical_route_file"]
    return ROOT / manifest["scenarios"]["mixed"]["canonical_route_file"]


PHASE6_PREVIEW_CKPT = ROOT / "checkpoints_v2_24p" / "epoch02_incomplete_best_validation.pt"


class Phase6V2PreviewController:
    """Explicitly-labelled incomplete-preview live adapter for the 8h Phase 6 checkpoint.

    In Live 3D, all 24 signal states (0..23) are exposed via feasible_phases()
    rather than locking out 0..7. Note that the Epoch-2 weights were trained with
    0..7 masked, so only 8..23 logits received policy gradient updates.
    """

    def __init__(self, net: V2NetworkRegistry, ckpt_path: Path = PHASE6_PREVIEW_CKPT) -> None:
        import numpy as np
        import torch
        from phase6_v2.features import encode
        from phase6_v2.policy import WIDTH, CooperativeMAPPO, choose, configure_precision

        configure_precision()
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Missing Phase 6 preview checkpoint: {ckpt_path}")
        saved = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        spec = saved["spec"]
        if int(spec["features"]) <= 0:
            raise ValueError("Unexpected Phase 6 checkpoint spec")
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.net = net
        self.spec = spec
        self.device = device
        self.ckpt_info = {
            "run_id": saved.get("run_id"),
            "decisions": int(saved.get("decision_count", 0)),
            "updates": int(saved.get("optimizer_update_count", 0)),
            "epochs": int(saved.get("epoch_count", 0)),
        }
        self.model = CooperativeMAPPO(spec["features"], spec["adjacency"])
        self.model.load_state_dict(saved["model"], strict=True)
        self.model.to(device).eval()
        self._choose = choose
        self._encode = encode
        self._np = np
        self._width = WIDTH
        self._torch = torch
        self.sensors: ZeroLeakageSensorEngine | None = None
        self.world: WorldStateEngineV2 | None = None
        self.hidden: Any = None
        self.last_world_state: dict[str, Any] | None = None
        self._last_t: float | None = None

    def reset(self, env: IndianTrafficEnvV2 | None = None) -> None:
        self.sensors = ZeroLeakageSensorEngine(env.net, seed=env.seed) if env is not None else None
        self.world = WorldStateEngineV2(env.net, self.sensors) if (env is not None and self.sensors is not None) else None
        self.hidden = self._torch.zeros(1, 6, self._width, device=self.device)
        self.last_world_state = None
        self._last_t = None

    def select_actions(
        self, env: IndianTrafficEnvV2, _readings: dict[str, dict[str, Any]]
    ) -> tuple[dict[str, int | None], dict[str, bool]]:
        if self.sensors is None or self.world is None:
            self.reset(env)
        assert self.sensors is not None and self.world is not None
        dt = 0.0 if self._last_t is None else max(0.0, env.sim_time - self._last_t)
        self._last_t = env.sim_time
        readings = self.sensors.observe_all_approaches(env._latest_vehicles, env.sim_time)
        flags, _, _ = compute_authorized_emergency_requests(env, env.net, readings, priority_enabled=True)
        state = self.world.update(env, dt, preempt_flags=flags, readings=readings)
        self.last_world_state = state
        obs, records = self._encode(state, readings, env.net, flags)
        mask = self._np.zeros((len(JUNCTION_IDS), 24), dtype=bool)
        for k, j in enumerate(JUNCTION_IDS):
            feasible, _ = env.feasible_phases(j, preempt_urgent=flags[j], check_exit_spillback=True)
            mask[k, feasible] = True
        frame = (obs, records, mask)
        commands, _, _, self.hidden = self._choose(self.model, [frame], self.hidden, True)
        actions: dict[str, int | None] = {}
        for k, j in enumerate(JUNCTION_IDS):
            p = int(commands[0][k])
            if p == -1 and not mask[k].any():
                actions[j] = None
            elif 0 <= p < 24 and mask[k, p]:
                actions[j] = p
            else:
                feasible, _ = env.feasible_phases(j, preempt_urgent=flags[j], check_exit_spillback=True)
                actions[j] = feasible[0] if feasible else None
        return actions, flags


def _make_v2_controller(name: str, net: V2NetworkRegistry) -> tuple[str, str, Any, str | None]:
    """Resolve v2 controller honestly: no silent IPPO/MAPPO heuristic aliases (F01)."""
    n = str(name).strip()
    if n in ("actuated",):
        return "actuated", "comb_24p", ActuatedV2Controller("comb_24p", net), None
    if n in ("fixed", "fixed_time", "fixed_time_hist_staggered"):
        return "fixed", "hist_4p", FixedTimeV2Controller("hist_4p", net, staggered=True), None
    if n in ("max_pressure_16p",):
        return "max_pressure_16p", "new_16p", MaxPressureV2Controller("new_16p", net), None
    if n in ("blocker_aware_16p",):
        return "blocker_aware_16p", "new_16p", BlockerAwareNew16pController(net, priority_enabled=True), None
    if n in ("cond_prot_24p",):
        return "cond_prot_24p", "comb_24p", CondProtComb24pController(net, priority_enabled=True), None
    if n in ("maxpressure", "max_pressure"):
        return "maxpressure", "comb_24p", MaxPressureV2Controller("comb_24p", net), None
    if n in ("phase6_v2_preview", "phase6_v2") and PHASE6_PREVIEW_CKPT.is_file():
        ctrl = Phase6V2PreviewController(net, PHASE6_PREVIEW_CKPT)
        reason = (
            f"INCOMPLETE PREVIEW (Ep {ctrl.ckpt_info['epochs']}, "
            f"{ctrl.ckpt_info['decisions']:,} decisions; 0..23 unmasked in Live 3D)"
        )
        return "phase6_v2_preview", "comb_24p", ctrl, reason

    # Learned policy identifiers must verify checkpoints_v2_24p/metadata.json before loading
    meta_path = ROOT / "checkpoints_v2_24p" / "metadata.json"
    trained = False
    if meta_path.exists():
        try:
            trained = bool(json.loads(meta_path.read_text(encoding="utf-8")).get("training_started", False))
        except Exception:
            trained = False
    reason = (
        f"Requested controller '{n}' requires trained v2 checkpoint (training_started={trained}); "
        "using explicitly labelled baseline 'cond_prot_24p'"
    )
    return "cond_prot_24p", "comb_24p", CondProtComb24pController(net, priority_enabled=True), reason


@dataclass
class _V2LiveState:
    controller_name: str = "cond_prot_24p"
    action_mode: str = "comb_24p"
    vtypes_profile: str = "damped_balanced"
    fallback_reason: str | None = None
    control_epoch: int = 1
    scenario: str = "peak"
    seed: int = 0
    speed: float = 1.0
    paused: bool = False
    shutdown: bool = False
    pending_controller: tuple[str, int] | None = None
    pending_reset: tuple[str, int, int] | None = None
    pending_switch_scenario: str | None = None
    pending_spawn_ambulance: int = 0
    director_banner: dict[str, Any] = field(default_factory=dict)


def _compute_v2_stress_and_occ(
    env: IndianTrafficEnvV2,
    vehicles: list[dict[str, Any]],
) -> tuple[dict[str, dict[str, Any]], dict[str, float], list[str]]:
    pcu_w = {"two_wheeler": 0.4, "auto_rickshaw": 0.75, "car": 1.0, "bus": 2.5, "ambulance": 1.2}
    in_by_j: dict[str, list[dict[str, Any]]] = {jid: [] for jid in JUNCTION_IDS}
    edge_pcu: dict[str, float] = {}
    for v in vehicles:
        rid = str(v["road_id"])
        edge_pcu[rid] = edge_pcu.get(rid, 0.0) + pcu_w.get(str(v["type"]), 1.0)
        for jid in JUNCTION_IDS:
            if rid in env.net.incoming_edges[jid].values():
                in_by_j[jid].append(v)
                break

    outgoing_occ: dict[str, float] = {}
    spillback_edges: list[str] = []
    for eid, elen in env.net.edge_lengths.items():
        if eid.startswith(":"):
            continue
        cap_pcu = max(8.0, float(elen) / 6.0 * 2.4)
        occ = min(1.0, round(edge_pcu.get(eid, 0.0) / cap_pcu, 3))
        outgoing_occ[eid] = occ
        if occ >= 0.85:
            spillback_edges.append(eid)

    out: dict[str, dict[str, Any]] = {}
    for jid in JUNCTION_IDS:
        vehs = in_by_j[jid]
        halted = sum(1 for v in vehs if float(v["speed"]) < 0.8)
        worst_edge = ""
        max_out = 0.0
        for e in env.net.outgoing_edges[jid].values():
            occ = outgoing_occ.get(e, 0.0)
            if occ > max_out:
                max_out = occ
                worst_edge = e
        pct = min(100.0, round(max(100.0 * halted / 25.0, max_out * 100.0), 1))
        out[jid] = {
            "junction_id": jid,
            "stress_pct": pct,
            "halted_count": halted,
            "active_count": len(vehs),
            "max_out_occ": round(max_out, 3),
            "spillback": bool(max_out >= 0.85 or pct >= 65.0),
            "worst_edge": worst_edge,
        }
    return out, outgoing_occ, sorted(spillback_edges)


def _v2_worker_main(
    cmd_queue: mp.Queue,
    frame_queue: mp.Queue,
    initial_scenario: str,
    initial_seed: int,
    initial_controller: str,
    initial_vtypes_profile: str = "damped_balanced",
) -> None:
    tmp_net = V2NetworkRegistry(V2_NET_XML, V2_TLS_PHASES_JSON)
    cname, amode, ctrl, fb_reason = _make_v2_controller(initial_controller, tmp_net)
    st = _V2LiveState(
        controller_name=cname,
        action_mode=amode,
        vtypes_profile=initial_vtypes_profile,
        fallback_reason=fb_reason,
        scenario=initial_scenario,
        seed=int(initial_seed),
    )
    rou = _resolve_v2_route(st.scenario)
    env = IndianTrafficEnvV2(
        rou,
        action_mode=st.action_mode,
        dt=1.0,
        seed=st.seed,
        scenario=st.scenario,
        vtypes_profile=st.vtypes_profile,
        protect_unsafe_legacy=False,
    )
    env.reset(seed=st.seed)
    sensors = ZeroLeakageSensorEngine(env.net, seed=st.seed)
    ws = WorldStateEngineV2(env.net, sensors)
    ctrl.net = env.net
    if isinstance(ctrl, Phase6V2PreviewController):
        ctrl.reset(env)
    else:
        ctrl.reset()
    director = ScenarioDirector(st.scenario, st.seed)
    director.reset(st.scenario, st.seed, dynamic_mode=(st.scenario == "spillback_stress"))
    ui_transition_seq = 1
    pax_wait_by_veh: dict[str, float] = {}
    amb_wait_by_veh: dict[str, float] = {}
    amb_first_seen: dict[str, float] = {}

    def _emit(item: dict[str, Any]) -> None:
        try:
            frame_queue.put_nowait(item)
        except queue.Full:
            if item.get("type") == "tick":
                return
            try:
                frame_queue.get_nowait()
                frame_queue.put_nowait(item)
            except Exception:
                pass

    def _drain() -> bool:
        changed = False
        while True:
            try:
                msg = cmd_queue.get_nowait()
            except queue.Empty:
                break
            c = msg.get("cmd")
            if c == "shutdown":
                st.shutdown = True
            elif c == "pause":
                st.paused = bool(msg.get("value", not st.paused))
                changed = True
            elif c == "set_speed":
                st.speed = max(MIN_SPEED, min(MAX_SPEED, float(msg.get("value", 1.0))))
                changed = True
            elif c == "set_controller":
                st.pending_controller = (str(msg.get("value", "maxpressure")), int(msg.get("epoch", st.control_epoch + 1)))
                changed = True
            elif c == "switch_scenario":
                st.pending_switch_scenario = str(msg.get("scenario", st.scenario))
                changed = True
            elif c == "reset":
                st.pending_reset = (str(msg.get("scenario", st.scenario)), int(msg.get("seed", 0)), int(msg.get("epoch", st.control_epoch + 1)))
                st.paused = False
                changed = True
            elif c == "spawn_ambulance":
                st.pending_spawn_ambulance += 1
        return changed

    def _freeze_static_v2(include_dyn: bool = False) -> None:
        try:
            for vid in list(libsumo.simulation.getPendingVehicles()):
                if include_dyn or not str(vid).startswith(("dyn_", "v2_amb_dyn_")):
                    try:
                        libsumo.vehicle.remove(vid)
                    except Exception:
                        pass
        except Exception:
            pass

    def _enforce_cap_on_vehicles(
        vehs: list[dict[str, Any]],
        prev_ids: set[str],
        cap: int,
    ) -> list[dict[str, Any]]:
        if len(vehs) <= cap:
            return vehs
        new_vehs = [v for v in vehs if str(v["id"]) not in prev_ids and str(v["type"]) != "ambulance"]
        keep_n = max(0, len(vehs) - cap)
        to_drop = {str(v["id"]) for v in new_vehs[-keep_n:]} if keep_n > 0 and new_vehs else set()
        if not to_drop:
            return vehs
        for vid in to_drop:
            try:
                libsumo.vehicle.remove(vid)
            except Exception:
                pass
        return [v for v in vehs if str(v["id"]) not in to_drop]

    def _build_tick(
        sim_t: float,
        vehs: list[dict[str, Any]],
        peds: list[dict[str, Any]],
        sigs: dict[str, dict[str, Any]],
        crossings: dict[str, Any],
        teleports: int,
        ws_out: dict[str, Any] | None,
        req_acts: dict[str, int | None],
        pflags: dict[str, bool],
        preempt_details: list[dict[str, Any]],
        corridor_info: dict[str, Any],
        amb_routes: dict[str, list[str]],
    ) -> dict[str, Any]:
        preempt_on = is_preemption_controller(st.controller_name)
        eff_pflags = pflags if preempt_on else {j: False for j in JUNCTION_IDS}
        eff_preempted = preempt_details if preempt_on else []
        eff_corridor = corridor_info if preempt_on else {}
        eff_routes = amb_routes if preempt_on else {}
        halted = sum(1 for v in vehs if float(v["speed"]) < 0.8)
        ambs = [v for v in vehs if v["type"] == "ambulance"]
        amb_items = []
        for a in ambs:
            aid = str(a["id"])
            if aid not in amb_first_seen:
                amb_first_seen[aid] = float(sim_t)
            w_s = round(amb_wait_by_veh.get(aid, 0.0), 1)
            tr_s = round(max(0.0, float(sim_t) - amb_first_seen[aid]), 1)
            is_stalled = float(a["speed"]) < 0.8 and w_s >= 5.0
            amb_items.append({
                "id": aid,
                "edge_id": a["road_id"],
                "lane_id": a["lane_id"],
                "speed": a["speed"],
                "wait_sec": w_s,
                "travel_sec": tr_s,
                "is_preempted": any(eff_pflags.values()),
                "is_stalled": is_stalled,
                "status": "PREEMPTED" if any(eff_pflags.values()) else "ACTIVE",
            })
        stress_map, outgoing_occ, spill_edges = _compute_v2_stress_and_occ(env, vehs)
        banner = director.banner_payload(len(vehs))
        banner["transition_seq"] = ui_transition_seq
        return {
            "type": "tick",
            "v2_mode": True,
            "control_epoch": st.control_epoch,
            "t": round(float(sim_t), 2),
            "controller": st.controller_name,
            "active_controller": st.controller_name,
            "action_mode": env.action_mode,
            "allowed_phases": list(env.allowed_phases),
            "vtypes_profile": env.vtypes_profile,
            "fallback_reason": st.fallback_reason,
            "preemption_enabled": preempt_on,
            "preempted_junctions": eff_preempted,
            "corridor": eff_corridor,
            "clearances": {},
            "ambulance_routes": eff_routes,
            "ambulances": amb_items,
            "vehicles": vehs,
            "pedestrians": peds,
            "pedestrian_crossings": crossings,
            "signals": {j: {"phase": s["phase"], "requested_phase": req_acts.get(j), "stage": s["stage"], "state": s["state"]} for j, s in sigs.items()},
            "kpis": {
                "avg_passenger_wait": round(sum(pax_wait_by_veh.values()) / max(1, len(pax_wait_by_veh)), 1),
                "ambulance_delay": round(sum(amb_wait_by_veh.values()) / max(1, len(amb_wait_by_veh)), 1),
                "queue": halted,
                "throughput": int(libsumo.simulation.getArrivedNumber()),
                "backlog": max(0, int(libsumo.simulation.getLoadedNumber()) - int(libsumo.simulation.getDepartedNumber())),
                "teleports": teleports,
            },
            "outgoing_occ": outgoing_occ,
            "spillback_edges": spill_edges,
            "junction_stress": stress_map,
            "active_vehicles": len(vehs),
            "scenario_director": banner,
            "scenario": st.scenario,
            "world_state_summary": (
                {"feature_count": ws_out["feature_count"], "network": ws_out["network"]}
                if ws_out
                else None
            ),
        }

    def _compute_corridor_and_routes(
        vehs: list[dict[str, Any]],
        pflags: dict[str, bool],
    ) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, list[str]]]:
        preempt_details: list[dict[str, Any]] = []
        corridor_info: dict[str, Any] = {}
        amb_routes: dict[str, list[str]] = {}
        preempted_jids = {j for j, flg in pflags.items() if flg}
        for jid in JUNCTION_IDS:
            in_edges = set(env.net.incoming_edges[jid].values())
            approaching_ambs = [v for v in vehs if v["type"] == "ambulance" and str(v["road_id"]) in in_edges]
            if jid in preempted_jids:
                preempt_details.append({
                    "junction_id": jid,
                    "fsm_state": "PRIORITY",
                    "compatible_amb_ids": [str(a["id"]) for a in approaching_ambs],
                })
                for a in approaching_ambs:
                    amb_routes[str(a["id"])] = [str(a["road_id"])]
            if approaching_ambs or jid in preempted_jids:
                corridor_info[jid] = {
                    "direct": jid in preempted_jids,
                    "forced": None,
                    "requests": [
                        {
                            "id": str(a["id"]),
                            "hop": 0,
                            "phase": int(env._signals[jid].current_phase),
                            "eta": round(max(0.0, (env.net.edge_lengths.get(str(a["road_id"]), 260.0) - float(a["lane_pos"])) / max(4.0, float(a["speed"]))), 1),
                            "clear": 0.0,
                            "slack": 0.0,
                            "blocked": float(a["speed"]) < 0.8,
                            "rank": idx + 1,
                        }
                        for idx, a in enumerate(approaching_ambs)
                    ],
                }
        return preempt_details, corridor_info, amb_routes

    if director.dynamic_mode:
        _freeze_static_v2()

    try:
        route_keys = [("W1_to_J1", "J3_to_E3"), ("N1_to_J1", "J4_to_S4"), ("E3_to_J3", "J1_to_W1"), ("S5_to_J5", "J2_to_N2")]
        v2_route_table = {
            f"{s}_{d}": [e.getID() for e in env.net.net.getShortestPath(env.net.net.getEdge(s), env.net.net.getEdge(d), vClass="passenger")[0]]
            for s, d in route_keys
        }
        while not st.shutdown:
            t0 = time.monotonic()
            _drain()
            if st.shutdown:
                break
            if st.pending_controller is not None:
                cname, ep = st.pending_controller
                st.pending_controller = None
                st.control_epoch = max(st.control_epoch, ep)
                st.controller_name, st.action_mode, ctrl, st.fallback_reason = _make_v2_controller(cname, env.net)
                env.set_action_mode(st.action_mode, protect_unsafe_legacy=False)
                if isinstance(ctrl, Phase6V2PreviewController):
                    ctrl.reset(env)
                else:
                    ctrl.reset()
                ack = build_controller_ack_message(st.control_epoch, st.controller_name)
                if st.fallback_reason:
                    ack["fallback_reason"] = st.fallback_reason
                _emit(ack)

            if st.pending_switch_scenario is not None:
                st.scenario = st.pending_switch_scenario
                st.pending_switch_scenario = None
                ui_transition_seq += 1
                env.scenario = st.scenario
                env.set_action_mode(st.action_mode, protect_unsafe_legacy=False)
                env.reset(route_file=_resolve_v2_route(st.scenario), seed=st.seed)
                sensors.reset(st.seed)
                ws.reset()
                pax_wait_by_veh.clear()
                amb_wait_by_veh.clear()
                amb_first_seen.clear()
                if isinstance(ctrl, Phase6V2PreviewController):
                    ctrl.reset(env)
                else:
                    ctrl.reset()
                director.reset(st.scenario, st.seed, dynamic_mode=(st.scenario == "spillback_stress"))
                if director.dynamic_mode:
                    _freeze_static_v2()
                banner = director.banner_payload(0)
                banner["transition_seq"] = ui_transition_seq
                _emit({"type": "scenario_switched", "scenario": st.scenario, "control_epoch": st.control_epoch, "scenario_director": banner})

            if st.pending_reset is not None:
                sc, sd, ep = st.pending_reset
                st.pending_reset = None
                st.scenario = sc
                st.seed = sd
                st.control_epoch = max(st.control_epoch, ep)
                ui_transition_seq += 1
                env.set_action_mode(st.action_mode, protect_unsafe_legacy=False)
                env.reset(route_file=_resolve_v2_route(st.scenario), seed=st.seed)
                sensors.reset(st.seed)
                ws.reset()
                pax_wait_by_veh.clear()
                amb_wait_by_veh.clear()
                amb_first_seen.clear()
                if isinstance(ctrl, Phase6V2PreviewController):
                    ctrl.reset(env)
                else:
                    ctrl.reset()
                director.reset(st.scenario, st.seed, dynamic_mode=(st.scenario == "spillback_stress"))
                if director.dynamic_mode:
                    _freeze_static_v2()
                _emit(build_reset_done_message(st.scenario, st.seed, control_epoch=st.control_epoch, controller=st.controller_name))

            active_cap = int(director.banner_payload(0)["active_cap"])
            if director.dynamic_mode:
                _freeze_static_v2(include_dyn=False)
                try:
                    pending_dyn = sum(
                        1 for vid in libsumo.simulation.getPendingVehicles()
                        if str(vid).startswith("dyn_")
                    )
                except Exception:
                    pending_dyn = 0
                spawns, _, _ = director.plan_step(
                    env.sim_time,
                    len(env._latest_vehicles),
                    v2_route_table,
                    pending_insertions=pending_dyn,
                )
                if director.spillback_stage in ("clearing", "cleared") or len(env._latest_vehicles) >= active_cap:
                    _freeze_static_v2(include_dyn=True)
                elif spawns:
                    for sp in spawns:
                        try:
                            rid = f"rv2_dyn_{sp['id']}"
                            libsumo.route.add(rid, sp["route"])
                            libsumo.vehicle.add(sp["id"], rid, typeID=sp["type"], depart="now", departLane="1", departSpeed="max")
                        except Exception:
                            pass
            elif len(env._latest_vehicles) >= active_cap:
                # Respect scenario active_cap (Peak 300, Mixed 200, Light 100, etc.)
                _freeze_static_v2(include_dyn=True)

            while st.pending_spawn_ambulance > 0:
                st.pending_spawn_ambulance -= 1
                try:
                    aid = f"v2_amb_dyn_{int(env.sim_time)}_{st.pending_spawn_ambulance}"
                    src, dst = route_keys[int(env.sim_time) % len(route_keys)]
                    path = [src, dst]
                    rid = f"rv2_amb_{int(env.sim_time)}"
                    if rid not in libsumo.route.getIDList():
                        edges = [e.getID() for e in env.net.net.getShortestPath(env.net.net.getEdge(src), env.net.net.getEdge(dst), vClass="passenger")[0]]
                        libsumo.route.add(rid, edges)
                    libsumo.vehicle.add(aid, rid, typeID="ambulance", depart="now", departLane="1", departSpeed="max")
                except Exception:
                    pass

            if st.paused:
                time.sleep(0.05)
                continue

            prev_active_ids = {str(v["id"]) for v in env._latest_vehicles}
            if isinstance(ctrl, Phase6V2PreviewController):
                acts, pflags = ctrl.select_actions(env, {})
                ws_out = ctrl.last_world_state
            else:
                rd = sensors.observe_all_approaches(env._latest_vehicles, env.sim_time)
                acts, pflags = ctrl.select_actions(env, rd)
                ws_out = ws.update(env, DECISION_INTERVAL_SEC, preempt_flags=pflags, readings=rd)
            env._substep_history.clear()
            snap = env.step(acts, preempt_flags=pflags, duration_sec=DECISION_INTERVAL_SEC, record_substeps=True)
            substeps = list(env._substep_history) or [
                {
                    "t": snap["t"],
                    "signals": snap["signals"],
                    "vehicles": snap["vehicles"],
                    "pedestrians": snap["pedestrians"],
                }
            ]
            # Enforce active_cap strictly on boundary admissions without breaking existing traffic
            final_vehs = _enforce_cap_on_vehicles(list(snap["vehicles"]), prev_active_ids, active_cap)
            kept_ids = {str(v["id"]) for v in final_vehs}
            env._latest_vehicles = final_vehs

            # Emit smooth 1-second substeps (t=1, 2, 3, 4, 5...) instead of 5-5s discrete jumps
            for sub in substeps:
                sub_start = time.monotonic()
                _drain()
                if st.shutdown or st.pending_reset is not None or st.pending_switch_scenario is not None:
                    break
                while st.paused and not st.shutdown and st.pending_reset is None and st.pending_switch_scenario is None:
                    time.sleep(0.03)
                    _drain()
                    sub_start = time.monotonic()
                if st.shutdown or st.pending_reset is not None or st.pending_switch_scenario is not None:
                    break

                sub_vehs = [
                    v for v in sub["vehicles"]
                    if len(sub["vehicles"]) <= active_cap or str(v["id"]) in kept_ids
                ]
                for v in sub_vehs:
                    if float(v["speed"]) < 0.8:
                        target_map = amb_wait_by_veh if v["type"] == "ambulance" else pax_wait_by_veh
                        target_map[v["id"]] = target_map.get(v["id"], 0.0) + env.dt
                p_det, c_info, a_routes = _compute_corridor_and_routes(sub_vehs, pflags)
                _emit(
                    _build_tick(
                        sim_t=sub["t"],
                        vehs=sub_vehs,
                        peds=sub["pedestrians"],
                        sigs=sub["signals"],
                        crossings=snap["pedestrian_crossings"],
                        teleports=snap["safety"]["teleports"],
                        ws_out=ws_out,
                        req_acts=acts,
                        pflags=pflags,
                        preempt_details=p_det,
                        corridor_info=c_info,
                        amb_routes=a_routes,
                    )
                )
                target_dt = 1.0 / max(MIN_SPEED, st.speed)
                deadline = sub_start + target_dt
                while time.monotonic() < deadline:
                    _drain()
                    if st.shutdown or st.paused or st.pending_reset is not None or st.pending_switch_scenario is not None or st.pending_controller is not None:
                        break
                    target_dt = 1.0 / max(MIN_SPEED, st.speed)
                    deadline = sub_start + target_dt
                    time.sleep(min(0.025, max(0.0, deadline - time.monotonic())))
    finally:
        env.close()


class V2SimManager:
    def __init__(self, initial_scenario: str = "peak", initial_seed: int = 0, initial_controller: str = "maxpressure") -> None:
        self._ctx = mp.get_context("spawn")
        self.cmd_queue: mp.Queue = self._ctx.Queue(maxsize=128)
        self.frame_queue: mp.Queue = self._ctx.Queue(maxsize=64)
        self._initial_scenario = initial_scenario
        self._initial_seed = int(initial_seed)
        self._initial_controller = initial_controller
        self._proc: mp.Process | None = None

    def start(self) -> None:
        if self._proc is not None and self._proc.is_alive():
            return
        self._proc = self._ctx.Process(
            target=_v2_worker_main,
            args=(self.cmd_queue, self.frame_queue, self._initial_scenario, self._initial_seed, self._initial_controller),
            daemon=False,
            name="aicuxora-sumo-v2",
        )
        self._proc.start()

    def send_command(self, cmd: dict[str, Any]) -> None:
        try:
            self.cmd_queue.put_nowait(cmd)
        except queue.Full:
            pass

    def is_alive(self) -> bool:
        return bool(self._proc is not None and self._proc.is_alive())

    @property
    def pid(self) -> int | None:
        return self._proc.pid if self._proc is not None else None

    def restart(self, scenario: str, seed: int, controller: str) -> None:
        self.stop(timeout=2.0)
        self._initial_scenario = scenario
        self._initial_seed = int(seed)
        self._initial_controller = controller
        self.start()

    def stop(self, timeout: float = 5.0) -> None:
        if self._proc is None:
            return
        if self._proc.is_alive():
            try:
                self.cmd_queue.put_nowait({"cmd": "shutdown"})
            except Exception:
                pass
            self._proc.join(timeout=timeout)
            if self._proc.is_alive():
                self._proc.terminate()
                self._proc.join(timeout=2.0)
