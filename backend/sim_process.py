from __future__ import annotations

import ctypes
import multiprocessing as mp
import os
import queue
import sys
import time
from dataclasses import dataclass, field
from typing import Any

from env.config import ROOT

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.controllers import (
    LiveExtendedController,
    create_controller,
    extract_clearance_telemetry,
)
from backend.preemption import AmbulanceTracker, LivePreemptionWrapper
from backend.protocol import (
    MAX_SPEED,
    MIN_SPEED,
    build_error_message,
    build_reset_done_message,
    is_preemption_controller,
    resolve_controller_id,
    to_active_controller,
)
from backend.scenario_director import ScenarioDirector, compute_junction_stress
from baselines.base import BaseController
from env.config import DEFAULT_HORIZON, JUNCTIONS
from env.traffic_env import TrafficEnv


@dataclass
class _WorkerState:
    controller_name: str = "fixed"
    control_epoch: int = 1
    scenario: str = "peak"
    seed: int = 0
    speed: float = 1.0
    paused: bool = False
    shutdown: bool = False
    warming_up: bool = False
    pending_controller: tuple[str, int] | None = None
    pending_reset: tuple[str, int, int] | None = None
    pending_spawn_ambulance: int = 0
    parent_pid: int = 0
    last_parent_check: float = 0.0
    amb_route_cache: dict[str, list[str]] | None = None
    amb_tracker: AmbulanceTracker = field(default_factory=AmbulanceTracker)
    pending_switch_scenario: str | None = None
    director_banner: dict[str, Any] = field(default_factory=dict)
    junction_stress: dict[str, dict[str, Any]] = field(default_factory=dict)


def _is_parent_alive(parent_pid: int) -> bool:
    if parent_pid <= 0:
        return True
    if os.name == "nt":
        k32 = ctypes.windll.kernel32
        SYNCHRONIZE = 0x00100000
        WAIT_TIMEOUT = 0x00000102
        handle = k32.OpenProcess(SYNCHRONIZE, False, int(parent_pid))
        if not handle:
            return False
        try:
            return k32.WaitForSingleObject(handle, 0) == WAIT_TIMEOUT
        finally:
            k32.CloseHandle(handle)
    return os.getppid() == parent_pid


def _create_controller(name: str, env: TrafficEnv | None = None) -> BaseController:
    return create_controller(name, env=env, live_mode=True)


def _get_live_preempt(ctrl: BaseController | None) -> LivePreemptionWrapper | None:
    if isinstance(ctrl, LivePreemptionWrapper):
        return ctrl
    if isinstance(ctrl, LiveExtendedController):
        return ctrl.live_preempt
    live = getattr(ctrl, "live_preempt", None)
    if isinstance(live, LivePreemptionWrapper):
        return live
    planner = getattr(ctrl, "planner", None)
    if planner is not None and hasattr(planner, "live"):
        return planner.live
    return None


def _preemption_state(
    state: _WorkerState,
    ctrl: BaseController | None,
) -> tuple[bool, list[dict[str, Any]]]:
    if not is_preemption_controller(state.controller_name):
        return False, []
    live_preempt = _get_live_preempt(ctrl)
    if live_preempt is not None:
        return True, list(live_preempt.preempted_junctions_details)
    return True, []


def _collect_ambulance_routes(
    env: TrafficEnv,
    state: _WorkerState,
    vehicles: list[dict[str, Any]],
    preempted: list[dict[str, Any]] | None = None,
) -> dict[str, list[str]]:
    if state.amb_route_cache is None:
        state.amb_route_cache = {}
    active_ambs = [v["id"] for v in vehicles if v.get("type") == "ambulance"]
    active_set = set(active_ambs)
    for vid in list(state.amb_route_cache.keys()):
        if vid not in active_set:
            state.amb_route_cache.pop(vid, None)
    preempt_jids: set[str] | None = None
    preempt_ambs: set[str] | None = None
    if preempted is not None:
        preempt_jids = set()
        preempt_ambs = set()
        for p in preempted:
            if not isinstance(p, dict):
                continue
            jid = str(p.get("junction_id", ""))
            if jid:
                preempt_jids.add(jid)
            if p.get("target_amb_id"):
                preempt_ambs.add(str(p["target_amb_id"]))
            for cid in p.get("compatible_amb_ids", []):
                if cid:
                    preempt_ambs.add(str(cid))
    edge_map = getattr(env, "_edge_to_approach", {})
    routes_out: dict[str, list[str]] = {}
    for vid in active_ambs:
        if preempt_ambs is not None and vid not in preempt_ambs:
            continue
        cur_edge = ""
        try:
            if env._traci is not None:
                raw_edge = str(env._traci.vehicle.getRoadID(vid))
                if raw_edge and not raw_edge.startswith(":"):
                    cur_edge = raw_edge
        except Exception:
            cur_edge = ""
        if not cur_edge:
            continue
        if preempt_jids is not None:
            mapped = edge_map.get(cur_edge)
            if mapped is None or mapped[0] not in preempt_jids:
                continue
        routes_out[vid] = [cur_edge]
    return routes_out


def _build_ambulance_telemetry(
    env: TrafficEnv,
    state: _WorkerState,
    ctrl: BaseController | None,
    preempted: list[dict[str, Any]],
    last_info: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    preempted_ids: set[str] = set()
    for p in preempted:
        if p.get("target_amb_id"):
            preempted_ids.add(str(p["target_amb_id"]))
        for cid in p.get("compatible_amb_ids", []):
            if cid:
                preempted_ids.add(str(cid))
    ambulances_info = last_info.get("ambulances", []) if last_info else []
    live_preempt = (
        _get_live_preempt(ctrl) if is_preemption_controller(state.controller_name) else None
    )
    if live_preempt is not None and hasattr(live_preempt, "tracker"):
        telemetry, _, _ = live_preempt.tracker.update_from_env(
            env,
            float(env.sim_time),
            ambulances_info,
            preempted_ids,
        )
        return telemetry
    telemetry, _, _ = state.amb_tracker.update_from_env(
        env,
        float(env.sim_time),
        ambulances_info,
        set(),
    )
    return telemetry


def _build_status_payload(
    env: TrafficEnv,
    state: _WorkerState,
    ctrl: BaseController | None = None,
    last_info: dict[str, Any] | None = None,
) -> dict[str, Any]:
    preemption_enabled, preempted = _preemption_state(state, ctrl)
    ambulances = _build_ambulance_telemetry(env, state, ctrl, preempted, last_info)
    stress = state.junction_stress or compute_junction_stress(env)
    return {
        "type": "status",
        "control_epoch": int(state.control_epoch),
        "controller": state.controller_name,
        "active_controller": to_active_controller(state.controller_name),
        "preemption_enabled": preemption_enabled,
        "preempted_junctions": preempted,
        "ambulances": ambulances,
        "junction_stress": stress,
        "scenario_director": dict(state.director_banner),
        "scenario": env.scenario,
        "seed": env.seed,
        "speed": state.speed,
        "paused": state.paused,
        "sim_time": env.sim_time,
    }


def _build_tick_payload(
    env: TrafficEnv,
    state: _WorkerState,
    ctrl: BaseController | None = None,
    last_info: dict[str, Any] | None = None,
) -> dict[str, Any]:
    snap = env.snapshot()
    kpis = env.get_metrics()
    preemption_enabled, preempted = _preemption_state(state, ctrl)
    amb_routes = _collect_ambulance_routes(
        env, state, snap["vehicles"], preempted if preemption_enabled else []
    )
    ambulances = _build_ambulance_telemetry(env, state, ctrl, preempted, last_info)
    corridor_details = getattr(ctrl, "corridor_details", None)
    if corridor_details is None:
        planner = getattr(ctrl, "planner", None)
        corridor_details = getattr(planner, "details", {}) if planner is not None else {}
    clearance_details = getattr(ctrl, "clearance_details", None)
    if not clearance_details and isinstance(ctrl, LiveExtendedController):
        clearance_details = extract_clearance_telemetry(env, ctrl.weights)
    elif clearance_details is None:
        clearance_details = {}
    out_occ = dict(getattr(env, "_last_outgoing_occ", {}))
    spillback_edges = [e for e, occ in out_occ.items() if occ >= 0.85]
    stress = compute_junction_stress(env)
    state.junction_stress = stress
    return {
        "type": "tick",
        "corridor": corridor_details,
        "clearances": clearance_details,
        "control_epoch": int(state.control_epoch),
        "t": snap["t"],
        "controller": state.controller_name,
        "active_controller": to_active_controller(state.controller_name),
        "preemption_enabled": preemption_enabled,
        "preempted_junctions": preempted,
        "ambulances": ambulances,
        "vehicles": snap["vehicles"],
        "signals": snap["signals"],
        "kpis": kpis,
        "outgoing_occ": out_occ,
        "spillback_edges": spillback_edges,
        "junction_stress": stress,
        "active_vehicles": len(snap["vehicles"]),
        "scenario_director": dict(state.director_banner),
        "ambulance_routes": amb_routes,
        "paused": state.paused,
        "speed": state.speed,
        "scenario": env.scenario,
        "seed": env.seed,
    }


def _emit_frame(frame_queue: mp.Queue, payload: dict[str, Any]) -> None:
    try:
        frame_queue.put_nowait(payload)
    except queue.Full:
        try:
            frame_queue.get_nowait()
        except queue.Empty:
            pass
        try:
            frame_queue.put_nowait(payload)
        except queue.Full:
            pass


def _drain_commands(cmd_queue: mp.Queue, state: _WorkerState, frame_queue: mp.Queue) -> bool:
    now = time.monotonic()
    if state.parent_pid > 0 and (now - state.last_parent_check) >= 0.25:
        state.last_parent_check = now
        if not _is_parent_alive(state.parent_pid):
            state.shutdown = True
            return True

    changed = False
    while True:
        try:
            msg = cmd_queue.get_nowait()
        except queue.Empty:
            break
        if not isinstance(msg, dict):
            continue
        cmd = msg.get("cmd")
        if cmd == "shutdown":
            state.shutdown = True
            changed = True
        elif cmd == "pause":
            new_paused = bool(msg.get("value", False))
            if new_paused != state.paused:
                state.paused = new_paused
                changed = True
        elif cmd == "set_speed":
            val = float(msg.get("value", 1.0))
            val = max(MIN_SPEED, min(MAX_SPEED, val))
            if abs(val - state.speed) > 1e-6:
                state.speed = val
                changed = True
        elif cmd == "set_controller":
            target = str(msg.get("value"))
            canonical = resolve_controller_id(target) or target
            epoch = int(msg.get("epoch", state.control_epoch + 1))
            state.pending_controller = (canonical, epoch)
            changed = True
        elif cmd == "reset":
            sc = str(msg.get("scenario", state.scenario))
            sd = int(msg.get("seed", 0))
            epoch = int(msg.get("epoch", state.control_epoch + 1))
            state.pending_switch_scenario = None
            state.pending_reset = (sc, sd, epoch)
            state.paused = False
            changed = True
        elif cmd == "switch_scenario":
            state.pending_switch_scenario = str(msg.get("scenario", state.scenario))
            changed = True
        elif cmd == "spawn_ambulance":
            state.pending_spawn_ambulance += 1
        else:
            _emit_frame(frame_queue, build_error_message(f"Unhandled command '{cmd}'."))
    return changed


def _apply_controller_switch(
    env: TrafficEnv,
    state: _WorkerState,
    current_ctrl: BaseController,
    new_name: str,
    new_epoch: int,
    frame_queue: mp.Queue,
) -> BaseController:
    if hasattr(current_ctrl, "reset_preemption_state"):
        current_ctrl.reset_preemption_state()
    for jid in JUNCTIONS:
        env.set_preemption(jid, False)
    state.amb_tracker.reset()

    canonical = resolve_controller_id(new_name) or new_name
    state.control_epoch = max(state.control_epoch, int(new_epoch))

    if canonical == state.controller_name:
        return current_ctrl

    try:
        new_ctrl = _create_controller(canonical, env=env)
    except (ValueError, FileNotFoundError) as exc:
        _emit_frame(frame_queue, build_error_message(str(exc)))
        return current_ctrl

    use_actuated = bool(getattr(new_ctrl, "uses_sumo_actuated", False))
    env.set_sumo_actuated(use_actuated)
    new_ctrl.reset()
    state.controller_name = canonical
    return new_ctrl


def _sim_worker_main(
    cmd_queue: mp.Queue,
    frame_queue: mp.Queue,
    initial_scenario: str = "peak",
    initial_seed: int = 0,
    initial_controller: str = "fixed",
    parent_pid: int = 0,
) -> None:
    state = _WorkerState(
        controller_name=resolve_controller_id(initial_controller) or initial_controller,
        control_epoch=1,
        scenario=initial_scenario,
        seed=int(initial_seed),
        parent_pid=int(parent_pid),
    )

    env = TrafficEnv(
        scenario=state.scenario,
        seed=state.seed,
        gui=False,
        horizon=None,
        split="train",
    )
    ctrl = _create_controller(state.controller_name, env=env)
    director = ScenarioDirector(state.scenario, state.seed)
    state.director_banner = director.banner_payload(0)
    last_info: dict[str, Any] = {}

    def _run_fast_warmup(
        cur_obs: dict[str, Any],
        cur_info: dict[str, Any],
        warmup_sec: int = 120,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        if state.scenario != "peak" or warmup_sec <= 0:
            return cur_obs, cur_info
        state.warming_up = True
        try:
            steps = max(1, warmup_sec // 5)
            for _ in range(steps):
                _drain_commands(cmd_queue, state, frame_queue)
                if state.shutdown or state.pending_reset is not None:
                    break
                if state.pending_controller is not None:
                    t_ctrl, t_epoch = state.pending_controller
                    state.pending_controller = None
                    ctrl_ref[0] = _apply_controller_switch(
                        env, state, ctrl_ref[0], t_ctrl, t_epoch, frame_queue
                    )
                acts = ctrl_ref[0].act(cur_obs, cur_info)
                cur_obs, _, _, cur_info = env.step(acts)
        finally:
            state.warming_up = False
        return cur_obs, cur_info

    ctrl_ref: list[BaseController] = [ctrl]

    def on_tick(cur_env: TrafficEnv) -> None:
        if state.warming_up:
            return
        step_start = time.monotonic()
        _drain_commands(cmd_queue, state, frame_queue)
        if state.shutdown or state.pending_reset is not None:
            return
        if state.pending_controller is not None:
            return
        _emit_frame(frame_queue, _build_tick_payload(cur_env, state, ctrl_ref[0], last_info))

        if state.paused and not state.shutdown and state.pending_reset is None:
            _emit_frame(frame_queue, _build_status_payload(cur_env, state, ctrl_ref[0], last_info))
        while state.paused and not state.shutdown and state.pending_reset is None:
            time.sleep(0.03)
            if _drain_commands(cmd_queue, state, frame_queue):
                if state.pending_controller is None:
                    _emit_frame(frame_queue, _build_status_payload(cur_env, state, ctrl_ref[0], last_info))
                step_start = time.monotonic()

        if state.shutdown or state.pending_reset is not None:
            return

        while not state.shutdown and state.pending_reset is None:
            if state.pending_switch_scenario is not None:
                break
            if state.paused:
                _emit_frame(frame_queue, _build_status_payload(cur_env, state, ctrl_ref[0], last_info))
                while state.paused and not state.shutdown and state.pending_reset is None:
                    time.sleep(0.03)
                    if _drain_commands(cmd_queue, state, frame_queue):
                        if state.pending_controller is None:
                            _emit_frame(frame_queue, _build_status_payload(cur_env, state, ctrl_ref[0], last_info))
                        step_start = time.monotonic()
                break

            target_dt = 1.0 / max(MIN_SPEED, state.speed)
            elapsed = time.monotonic() - step_start
            remaining = target_dt - elapsed
            if remaining <= 0.0:
                break
            time.sleep(min(0.02, remaining))
            _drain_commands(cmd_queue, state, frame_queue)

    env.set_tick_callback(on_tick)

    def _resolve_split_and_seed(scenario: str, seed: int) -> tuple[str, int]:
        if scenario in ("bus_stop", "surge", "motorcycles", "rain"):
            return "stress", (300 if int(seed) == 0 else int(seed))
        if scenario.startswith("amb_"):
            return "multi_amb", int(seed)
        return "train", int(seed)

    def _apply_live_scenario_switch(target_sc: str) -> None:
        state.scenario = target_sc
        env.scenario = target_sc
        env._spawns_frozen = False
        env.horizon_hold = False
        if hasattr(env, "freeze_static_spawns"):
            env.freeze_static_spawns()
        elif hasattr(env, "cancel_scheduled_spawns"):
            env.cancel_scheduled_spawns()
        banner = director.switch(target_sc, env.sim_time)
        spawns, weather, banner = director.plan_step(
            env.sim_time,
            len(env._last_vehicles),
            env._route_table,
        )
        env.set_weather_profile(*weather)
        if spawns:
            env.apply_spawn_batch(spawns)
        state.junction_stress = compute_junction_stress(env)
        state.director_banner = director.banner_payload(len(env._last_vehicles), banner.get("recommended_focus"))
        _emit_frame(
            frame_queue,
            {
                "type": "scenario_switched",
                "scenario": state.scenario,
                "control_epoch": int(state.control_epoch),
                "scenario_director": dict(state.director_banner),
            },
        )
        _emit_frame(frame_queue, _build_status_payload(env, state, ctrl_ref[0], last_info))

    def _reset_simulation(scenario: str, seed: int, warmup_sec: int) -> tuple[dict[str, Any], dict[str, Any]]:
        state.pending_spawn_ambulance = 0
        state.pending_switch_scenario = None
        state.amb_route_cache = {}
        state.amb_tracker.reset()
        resolved_split, resolved_seed = _resolve_split_and_seed(scenario, seed)
        state.scenario = scenario
        state.seed = resolved_seed
        env.split = resolved_split
        next_obs, next_info = env.reset(scenario=state.scenario, seed=state.seed)
        director.reset(state.scenario, state.seed, dynamic_mode=(state.scenario == "spillback_stress"))
        if director.dynamic_mode:
            env._spawns_frozen = False
            env.horizon_hold = False
            if hasattr(env, "freeze_static_spawns"):
                env.freeze_static_spawns()
        state.junction_stress = compute_junction_stress(env)
        state.director_banner = director.banner_payload(0)
        if hasattr(ctrl_ref[0], "reset_preemption_state"):
            ctrl_ref[0].reset_preemption_state()
        for jid in JUNCTIONS:
            env.set_preemption(jid, False)
        ctrl_ref[0].reset()
        env.set_sumo_actuated(bool(getattr(ctrl_ref[0], "uses_sumo_actuated", False)))
        next_obs, next_info = _run_fast_warmup(next_obs, next_info, warmup_sec=warmup_sec)
        state.junction_stress = compute_junction_stress(env)
        state.director_banner = director.banner_payload(len(env._last_vehicles))
        return next_obs, next_info

    try:
        obs, info = env.reset(scenario=state.scenario, seed=state.seed)
        if director.dynamic_mode and hasattr(env, "freeze_static_spawns"):
            env.freeze_static_spawns()
        last_info = info
        ctrl_ref[0].reset()
        env.set_sumo_actuated(bool(getattr(ctrl_ref[0], "uses_sumo_actuated", False)))
        obs, info = _run_fast_warmup(obs, info, warmup_sec=120)
        last_info = info
        _emit_frame(frame_queue, _build_tick_payload(env, state, ctrl_ref[0], last_info))

        def _switch_and_refresh(target_ctrl: str, target_epoch: int) -> None:
            nonlocal info, last_info
            prev_actuated = env._actuated_mode
            ctrl_ref[0] = _apply_controller_switch(
                env, state, ctrl_ref[0], target_ctrl, target_epoch, frame_queue
            )
            if prev_actuated and not env._actuated_mode:
                info["current_phase"] = dict(env._current_phase)
                info["time_in_phase"] = dict(env._time_in_phase)
                info["action_mask"] = {j: env._compute_action_mask(j) for j in JUNCTIONS}
                last_info = info

        while not state.shutdown:
            _drain_commands(cmd_queue, state, frame_queue)
            if state.shutdown:
                break

            if state.pending_controller is not None:
                target_ctrl, target_epoch = state.pending_controller
                state.pending_controller = None
                _switch_and_refresh(target_ctrl, target_epoch)
                _emit_frame(frame_queue, _build_status_payload(env, state, ctrl_ref[0], last_info))
                _emit_frame(frame_queue, _build_tick_payload(env, state, ctrl_ref[0], last_info))

            if state.pending_switch_scenario is not None:
                target_sc = state.pending_switch_scenario
                state.pending_switch_scenario = None
                _apply_live_scenario_switch(target_sc)

            if state.paused and not state.shutdown and state.pending_reset is None:
                _emit_frame(frame_queue, _build_status_payload(env, state, ctrl_ref[0], last_info))
            while state.paused and not state.shutdown and state.pending_reset is None:
                time.sleep(0.03)
                if _drain_commands(cmd_queue, state, frame_queue):
                    if state.pending_controller is not None:
                        target_ctrl, target_epoch = state.pending_controller
                        state.pending_controller = None
                        _switch_and_refresh(target_ctrl, target_epoch)
                        _emit_frame(frame_queue, _build_tick_payload(env, state, ctrl_ref[0], last_info))
                    if state.pending_switch_scenario is not None:
                        target_sc = state.pending_switch_scenario
                        state.pending_switch_scenario = None
                        _apply_live_scenario_switch(target_sc)
                    _emit_frame(frame_queue, _build_status_payload(env, state, ctrl_ref[0], last_info))

            if state.shutdown:
                break

            if state.pending_reset is not None:
                sc, sd, epoch = state.pending_reset
                state.pending_reset = None
                state.control_epoch = max(state.control_epoch, int(epoch))
                obs, info = _reset_simulation(sc, sd, warmup_sec=120)
                last_info = info
                _emit_frame(
                    frame_queue,
                    build_reset_done_message(
                        state.scenario,
                        state.seed,
                        control_epoch=state.control_epoch,
                        controller=state.controller_name,
                    ),
                )
                _emit_frame(frame_queue, _build_tick_payload(env, state, ctrl_ref[0], last_info))
                continue

            while state.pending_spawn_ambulance > 0:
                state.pending_spawn_ambulance -= 1
                try:
                    env.spawn_ambulance()
                except Exception as exc:
                    _emit_frame(frame_queue, build_error_message(f"Failed to spawn ambulance: {exc}"))

            if director.dynamic_mode:
                pending_q = len(getattr(env, "_pending_spawns", []))
                spawns, weather, _ = director.plan_step(
                    env.sim_time,
                    len(env._last_vehicles),
                    env._route_table,
                    pending_insertions=pending_q,
                )
                env.set_weather_profile(*weather)
                if director.spillback_stage == "clearing":
                    env.stop_all_spawns()
                    env.horizon_hold = True
                elif director.spillback_stage == "cleared":
                    obs, info = _reset_simulation(state.scenario, state.seed, warmup_sec=0)
                    last_info = info
                    _emit_frame(
                        frame_queue,
                        build_reset_done_message(
                            state.scenario,
                            state.seed,
                            control_epoch=state.control_epoch,
                            controller=state.controller_name,
                        ),
                    )
                    _emit_frame(frame_queue, _build_tick_payload(env, state, ctrl_ref[0], last_info))
                    continue
                elif len(env._last_vehicles) >= director.banner_payload(0)["active_cap"]:
                    env.cancel_scheduled_spawns()
                elif spawns:
                    env.apply_spawn_batch(spawns)

            actions = ctrl_ref[0].act(obs, info)
            obs, _, _, info = env.step(actions)
            last_info = info
            state.junction_stress = compute_junction_stress(env)
            state.director_banner = director.banner_payload(len(env._last_vehicles))

            if state.pending_reset is not None or state.shutdown:
                continue

            if (not env.horizon_hold) and env.sim_time >= float(DEFAULT_HORIZON):
                obs, info = _reset_simulation(
                    state.scenario,
                    state.seed,
                    warmup_sec=120 if state.scenario == "peak" else 0,
                )
                last_info = info
                _emit_frame(
                    frame_queue,
                    build_reset_done_message(
                        state.scenario,
                        state.seed,
                        control_epoch=state.control_epoch,
                        controller=state.controller_name,
                    ),
                )
                _emit_frame(frame_queue, _build_tick_payload(env, state, ctrl_ref[0], last_info))
                continue

            if env._traci is not None:
                try:
                    min_expected = int(env._traci.simulation.getMinExpectedNumber())
                except Exception:
                    min_expected = 1
                if min_expected <= 0:
                    obs, info = _reset_simulation(state.scenario, state.seed, warmup_sec=0)
                    last_info = info
                    _emit_frame(
                        frame_queue,
                        build_reset_done_message(
                            state.scenario,
                            state.seed,
                            control_epoch=state.control_epoch,
                            controller=state.controller_name,
                        ),
                    )
                    _emit_frame(frame_queue, _build_tick_payload(env, state, ctrl_ref[0], last_info))
    except Exception as exc:
        _emit_frame(frame_queue, build_error_message(f"Simulation worker error: {exc}"))
        raise
    finally:
        env.close()


class SimManager:
    def __init__(
        self,
        initial_scenario: str = "peak",
        initial_seed: int = 0,
        initial_controller: str = "fixed",
    ) -> None:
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
            target=_sim_worker_main,
            args=(
                self.cmd_queue,
                self.frame_queue,
                self._initial_scenario,
                self._initial_seed,
                self._initial_controller,
                os.getpid(),
            ),
            daemon=False,
            name="aicuxora-sumo-sim",
        )
        self._proc.start()

    def send_command(self, cmd: dict[str, Any]) -> None:
        try:
            self.cmd_queue.put_nowait(cmd)
        except queue.Full:
            pass

    def is_alive(self) -> bool:
        return bool(self._proc is not None and self._proc.is_alive())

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
        self._proc = None

    @property
    def pid(self) -> int | None:
        if self._proc is not None and self._proc.is_alive():
            return self._proc.pid
        return None
