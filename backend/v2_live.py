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
)
from backend.scenario_director import ScenarioDirector  # noqa: E402
from env.v2_baselines import (  # noqa: E402
    ActuatedV2Controller,
    BlockerAwareNew16pController,
    CondProtComb24pController,
    FixedTimeV2Controller,
    MaxPressureV2Controller,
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


def _make_v2_controller(name: str, net: V2NetworkRegistry) -> tuple[str, str, Any, str | None]:
    """Resolve v2 controller honestly: no silent IPPO/MAPPO heuristic aliases (F01)."""
    n = str(name).strip()
    if n in ("actuated",):
        return "actuated", "comb_24p", ActuatedV2Controller("comb_24p", net), None
    if n in ("fixed", "fixed_time", "fixed_time_hist_staggered"):
        return "fixed_time_hist_staggered", "hist_4p", FixedTimeV2Controller("hist_4p", net, staggered=True), None
    if n in ("max_pressure_16p",):
        return "max_pressure_16p", "new_16p", MaxPressureV2Controller("new_16p", net), None
    if n in ("blocker_aware_16p",):
        return "blocker_aware_16p", "new_16p", BlockerAwareNew16pController(net, priority_enabled=True), None
    if n in ("cond_prot_24p",):
        return "cond_prot_24p", "comb_24p", CondProtComb24pController(net, priority_enabled=True), None
    if n in ("maxpressure", "max_pressure"):
        return "max_pressure", "comb_24p", MaxPressureV2Controller("comb_24p", net), None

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


def _compute_v2_stress(env: IndianTrafficEnvV2) -> dict[str, dict[str, Any]]:
    out = {}
    by_j: dict[str, list[dict[str, Any]]] = {jid: [] for jid in JUNCTION_IDS}
    for v in env._latest_vehicles:
        rid = v["road_id"]
        for jid in JUNCTION_IDS:
            if rid in env.net.incoming_edges[jid].values():
                by_j[jid].append(v)
                break
    for jid in JUNCTION_IDS:
        vehs = by_j[jid]
        halted = sum(1 for v in vehs if float(v["speed"]) < 0.8)
        pct = min(100.0, round(100.0 * halted / 25.0, 1))
        out[jid] = {
            "junction_id": jid,
            "stress_pct": pct,
            "halted_count": halted,
            "active_count": len(vehs),
            "max_out_occ": 0.0,
            "spillback": pct >= 70.0,
            "worst_edge": "",
        }
    return out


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
        protect_unsafe_legacy=True,
    )
    env.reset(seed=st.seed)
    sensors = ZeroLeakageSensorEngine(env.net, seed=st.seed)
    ws = WorldStateEngineV2(env.net, sensors)
    ctrl.net = env.net
    ctrl.reset()
    director = ScenarioDirector(st.scenario, st.seed)
    director.reset(st.scenario, st.seed, dynamic_mode=(st.scenario == "spillback_stress"))

    def _emit(item: dict[str, Any]) -> None:
        try:
            frame_queue.put_nowait(item)
        except queue.Full:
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

    def _build_tick(
        snap: dict[str, Any],
        ws_out: dict[str, Any],
        req_acts: dict[str, int | None],
        pflags: dict[str, bool],
    ) -> dict[str, Any]:
        halted = sum(1 for v in snap["vehicles"] if float(v["speed"]) < 0.8)
        ambs = [v for v in snap["vehicles"] if v["type"] == "ambulance"]
        return {
            "type": "tick",
            "v2_mode": True,
            "control_epoch": st.control_epoch,
            "t": snap["t"],
            "controller": st.controller_name,
            "active_controller": st.controller_name,
            "action_mode": env.action_mode,
            "allowed_phases": list(env.allowed_phases),
            "vtypes_profile": env.vtypes_profile,
            "fallback_reason": st.fallback_reason,
            "preemption_enabled": any(pflags.values()),
            "preempted_junctions": sorted(j for j, flg in pflags.items() if flg),
            "ambulances": [{"id": a["id"], "edge_id": a["road_id"], "lane_id": a["lane_id"], "speed": a["speed"], "wait_sec": 0.0, "travel_sec": 0.0, "is_preempted": any(pflags.values()), "is_stalled": False, "status": "ACTIVE"} for a in ambs],
            "vehicles": snap["vehicles"],
            "pedestrians": snap["pedestrians"],
            "pedestrian_crossings": snap["pedestrian_crossings"],
            "signals": {j: {"phase": s["phase"], "requested_phase": req_acts.get(j), "stage": s["stage"], "state": s["state"]} for j, s in snap["signals"].items()},
            "kpis": {
                "avg_passenger_wait": 0.0,
                "ambulance_delay": 0.0,
                "queue": halted,
                "throughput": int(libsumo.simulation.getArrivedNumber()),
                "backlog": max(0, int(libsumo.simulation.getLoadedNumber()) - int(libsumo.simulation.getDepartedNumber())),
                "teleports": snap["safety"]["teleports"],
            },
            "junction_stress": _compute_v2_stress(env),
            "active_vehicles": len(snap["vehicles"]),
            "scenario_director": director.banner_payload(len(snap["vehicles"])),
            "scenario": st.scenario,
            "world_state_summary": {
                "feature_count": ws_out["feature_count"],
                "network": ws_out["network"],
            },
        }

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
                env.set_action_mode(st.action_mode, protect_unsafe_legacy=True)
                ack = build_controller_ack_message(st.control_epoch, st.controller_name, st.controller_name, False, [])
                if st.fallback_reason:
                    ack["fallback_reason"] = st.fallback_reason
                _emit(ack)

            if st.pending_switch_scenario is not None:
                st.scenario = st.pending_switch_scenario
                st.pending_switch_scenario = None
                env.scenario = st.scenario
                banner = director.switch(st.scenario, env.sim_time)
                _freeze_static_v2()
                _emit({"type": "scenario_switched", "scenario": st.scenario, "control_epoch": st.control_epoch, "scenario_director": banner})

            if st.pending_reset is not None:
                sc, sd, ep = st.pending_reset
                st.pending_reset = None
                st.scenario = sc
                st.seed = sd
                st.control_epoch = max(st.control_epoch, ep)
                env.set_action_mode(st.action_mode, protect_unsafe_legacy=True)
                env.reset(route_file=_resolve_v2_route(st.scenario), seed=st.seed)
                sensors.reset(st.seed)
                ws.reset()
                ctrl.reset()
                director.reset(st.scenario, st.seed, dynamic_mode=(st.scenario == "spillback_stress"))
                if director.dynamic_mode:
                    _freeze_static_v2()
                _emit(build_reset_done_message(st.scenario, st.seed, control_epoch=st.control_epoch, controller=st.controller_name))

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
                if director.spillback_stage in ("clearing", "cleared") or len(env._latest_vehicles) >= director.banner_payload(0)["active_cap"]:
                    _freeze_static_v2(include_dyn=True)
                elif spawns:
                    for sp in spawns:
                        try:
                            rid = f"rv2_dyn_{sp['id']}"
                            libsumo.route.add(rid, sp["route"])
                            libsumo.vehicle.add(sp["id"], rid, typeID=sp["type"], depart="now", departLane="1", departSpeed="max")
                        except Exception:
                            pass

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

            rd = sensors.observe_all_approaches(env._latest_vehicles, env.sim_time)
            acts, pflags = ctrl.select_actions(env, rd)
            ws_out = ws.update(env, DECISION_INTERVAL_SEC, preempt_flags=pflags, readings=rd)
            snap = env.step(acts, preempt_flags=pflags, duration_sec=DECISION_INTERVAL_SEC)
            _emit(_build_tick(snap, ws_out, acts, pflags))
            wait_s = max(0.02, 0.25 / max(0.5, st.speed) - (time.monotonic() - t0))
            time.sleep(wait_s)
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
