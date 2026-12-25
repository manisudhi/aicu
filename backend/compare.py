"""Two independent libsumo processes running in 1 s-subframe lockstep for Live 3D Duel."""

from __future__ import annotations

import asyncio
import json
import multiprocessing as mp
from functools import lru_cache
from typing import Any
from urllib.parse import urlparse

from fastapi import WebSocket, WebSocketDisconnect

from backend.controllers import (
    LiveExtendedController,
    create_controller,
    extract_clearance_telemetry,
)
from backend.protocol import (
    build_error_message,
    controller_assets_ready,
    get_controller_spec,
    resolve_controller_id,
)
from backend.scenario_director import ScenarioDirector, compute_junction_stress
from backend.sim_process import (
    _WorkerState,
    _build_ambulance_telemetry,
    _collect_ambulance_routes,
    _preemption_state,
)
from env.config import NET_PATH
from env.traffic_env import TrafficEnv
from scripts.make_demand import _build_route_table
from scripts.sumo_setup import ensure_sumo_tools_on_path

ensure_sumo_tools_on_path()
import sumolib  # type: ignore  # noqa: E402


@lru_cache(maxsize=1)
def _get_route_table() -> dict[tuple[str, str], list[str]]:
    net = sumolib.net.readNet(str(NET_PATH))
    return _build_route_table(net)

DUEL_SCENARIOS: dict[str, dict[str, Any]] = {
    "amb_multi_junction": {"split": "multi_amb", "seed": 0, "horizon": 600},
    "amb_conflicting": {"split": "multi_amb", "seed": 0, "horizon": 600},
    "amb_compatible": {"split": "multi_amb", "seed": 0, "horizon": 600},
    "amb_three_plus": {"split": "multi_amb", "seed": 0, "horizon": 600},
    "amb_spillback": {"split": "multi_amb", "seed": 0, "horizon": 600},
    "amb_bus_blocked": {"split": "multi_amb", "seed": 0, "horizon": 600},
    "peak": {"split": "peak", "seed": 200, "horizon": 1800},
    "cars_light": {"split": "test", "seed": 100, "horizon": 1800},
    "mixed": {"split": "test", "seed": 100, "horizon": 1800},
    "rush_asymmetric": {"split": "test", "seed": 100, "horizon": 1800},
    "spillback_stress": {"split": "test", "seed": 100, "horizon": 1800},
    "ambulance_frequent": {"split": "test", "seed": 100, "horizon": 1800},
    "bus_stop": {"split": "stress", "seed": 300, "horizon": 900},
    "surge": {"split": "stress", "seed": 300, "horizon": 900},
    "motorcycles": {"split": "stress", "seed": 300, "horizon": 900},
    "rain": {"split": "stress", "seed": 300, "horizon": 900},
}

MAX_SESSION_SEC: float = 900.0
INIT_TIMEOUT_SEC: float = 15.0
CMD_TIMEOUT_SEC: float = 180.0
WORKER_STARTUP_TIMEOUT_SEC: float = 30.0
WORKER_STEP_TIMEOUT_SEC: float = 45.0

lock = asyncio.Lock()
_active_cancel: asyncio.Event | None = None


def _is_allowed_origin(ws: WebSocket) -> bool:
    origin = (ws.headers.get("origin") or "").strip()
    if not origin:
        return True
    parsed = urlparse(origin)
    return parsed.scheme in ("http", "https") and parsed.hostname in ("localhost", "127.0.0.1")


def _extract_prediction_telemetry(
    env: TrafficEnv,
    ctrl: Any,
) -> tuple[dict[str, Any], dict[str, Any]]:
    corridor_details = getattr(ctrl, "corridor_details", None)
    if corridor_details is None:
        planner = getattr(ctrl, "planner", None)
        corridor_details = getattr(planner, "details", {}) if planner is not None else {}
    clearance_details = getattr(ctrl, "clearance_details", None)
    if not clearance_details and isinstance(ctrl, LiveExtendedController):
        clearance_details = extract_clearance_telemetry(env, ctrl.weights)
    elif clearance_details is None:
        clearance_details = {}
    return dict(corridor_details or {}), dict(clearance_details or {})


def _build_subframe(
    env: TrafficEnv,
    state: _WorkerState,
    ctrl: Any,
    last_info: dict[str, Any],
) -> dict[str, Any]:
    snap = env.snapshot()
    kpis = env.get_metrics()
    preemption_enabled, preempted = _preemption_state(state, ctrl)
    amb_routes = _collect_ambulance_routes(
        env, state, snap["vehicles"], preempted if preemption_enabled else []
    )
    ambulances = _build_ambulance_telemetry(env, state, ctrl, preempted, last_info)
    corridor_details, clearance_details = _extract_prediction_telemetry(env, ctrl)
    out_occ = dict(getattr(env, "_last_outgoing_occ", {}))
    spillback_edges = [e for e, occ in out_occ.items() if occ >= 0.85]
    stress = compute_junction_stress(env)
    return {
        "t": snap["t"],
        "vehicles": snap["vehicles"],
        "signals": snap["signals"],
        "kpis": kpis,
        "outgoing_occ": out_occ,
        "spillback_edges": spillback_edges,
        "junction_stress": stress,
        "active_vehicles": len(snap["vehicles"]),
        "ambulances": ambulances,
        "ambulance_routes": amb_routes,
        "preemption_enabled": preemption_enabled,
        "preempted_junctions": preempted,
        "corridor": corridor_details,
        "clearances": clearance_details,
    }


def _build_duel_frame(
    env: TrafficEnv,
    state: _WorkerState,
    ctrl: Any,
    last_info: dict[str, Any],
    canonical: str,
    label: str,
    label_short: str,
    subframes: list[dict[str, Any]],
    done: bool,
) -> dict[str, Any]:
    snap = env.snapshot()
    metrics = env.get_metrics()
    m = env._metrics
    total_pax = max(1.0, float(sum(m.veh_pax.values())))
    wait = sum(m.veh_pax[k] * v for k, v in m.veh_stopped.items()) / total_pax
    preemption_enabled, preempted = _preemption_state(state, ctrl)
    amb_routes = _collect_ambulance_routes(
        env, state, snap["vehicles"], preempted if preemption_enabled else []
    )
    ambulances = _build_ambulance_telemetry(env, state, ctrl, preempted, last_info)
    corridor_details, clearance_details = _extract_prediction_telemetry(env, ctrl)
    out_occ = dict(getattr(env, "_last_outgoing_occ", {}))
    spillback_edges = [e for e, occ in out_occ.items() if occ >= 0.85]
    stress = compute_junction_stress(env)
    return {
        "t": env.sim_time,
        "controller": canonical,
        "label": label,
        "label_short": label_short,
        "vehicles": snap["vehicles"],
        "signals": snap["signals"],
        "metrics": metrics,
        "wait": wait,
        "outgoing_occ": out_occ,
        "spillback_edges": spillback_edges,
        "junction_stress": stress,
        "active_vehicles": len(snap["vehicles"]),
        "preemption_enabled": preemption_enabled,
        "preempted_junctions": preempted,
        "ambulances": ambulances,
        "ambulance_routes": amb_routes,
        "corridor": corridor_details,
        "clearances": clearance_details,
        "subframes": list(subframes),
        "done": bool(done),
    }


def side(
    pipe: Any,
    name: str,
    scenario: str,
    seed: int = 0,
    split: str = "multi_amb",
    horizon: int = 600,
) -> None:
    import torch

    torch.set_num_threads(1)
    canonical = resolve_controller_id(name) or name
    spec = get_controller_spec(canonical)
    label = spec.label if spec is not None else canonical
    label_short = label

    env = TrafficEnv(
        scenario=scenario,
        seed=int(seed),
        split=split,
        horizon=int(horizon),
        sublane=False,
    )
    state = _WorkerState(controller_name=canonical, scenario=scenario, seed=int(seed))
    ctrl: Any = None
    subframes: list[dict[str, Any]] = []
    last_info: dict[str, Any] = {}

    def on_tick(cur_env: TrafficEnv) -> None:
        subframes.append(_build_subframe(cur_env, state, ctrl, last_info))

    try:
        env.set_tick_callback(on_tick)
        obs, info = env.reset()
        last_info = info
        ctrl = create_controller(canonical, env=env, live_mode=True)
        ctrl.reset()
        env.set_sumo_actuated(bool(getattr(ctrl, "uses_sumo_actuated", False)))
        pipe.send({"type": "ready"})

        while True:
            cmd = pipe.recv()
            if cmd == "end" or (isinstance(cmd, dict) and cmd.get("cmd") == "end"):
                break
            if cmd == "reset" or (isinstance(cmd, dict) and cmd.get("cmd") == "reset"):
                state.amb_route_cache = {}
                state.amb_tracker.reset()
                if hasattr(ctrl, "reset_preemption_state"):
                    ctrl.reset_preemption_state()
                obs, info = env.reset()
                last_info = info
                ctrl.reset()
                env.set_sumo_actuated(bool(getattr(ctrl, "uses_sumo_actuated", False)))
                pipe.send({"type": "ready"})
                continue
            if isinstance(cmd, dict):
                if cmd.get("scenario"):
                    sc_str = str(cmd["scenario"])
                    env.scenario = sc_str
                    state.scenario = sc_str
                if cmd.get("freeze_static_spawns") and hasattr(env, "freeze_static_spawns"):
                    env._spawns_frozen = False
                    env.freeze_static_spawns()
                if cmd.get("stop_all_spawns") and hasattr(env, "stop_all_spawns"):
                    env.stop_all_spawns()
                weather = cmd.get("weather")
                if isinstance(weather, (list, tuple)) and len(weather) >= 2:
                    env.set_weather_profile(float(weather[0]), float(weather[1]))
                spawns = cmd.get("spawns")
                if isinstance(spawns, list) and spawns and not cmd.get("stop_all_spawns"):
                    env.apply_spawn_batch(spawns)
            elif cmd == "dispatch":
                try:
                    route = env._route_table.get(("W1_to_J1", "J3_to_E3"))
                    env.spawn_ambulance(route)
                except Exception:
                    pass
            elif cmd == "pair":
                for _ in range(2):
                    try:
                        env.spawn_ambulance()
                    except Exception:
                        pass

            acts = ctrl.act(obs, info)
            subframes.clear()
            obs, _, done, info = env.step(acts)
            last_info = info
            payload = _build_duel_frame(
                env,
                state,
                ctrl,
                last_info,
                canonical,
                label,
                label_short,
                subframes,
                done,
            )
            pipe.send(payload)
            if done:
                break
    except (EOFError, BrokenPipeError):
        pass
    except Exception as exc:
        try:
            pipe.send(build_error_message(str(exc)))
        except Exception:
            pass
    finally:
        env.close()
        try:
            pipe.close()
        except Exception:
            pass


def _parse_seed(raw_seed: Any, default_seed: int) -> tuple[int | None, str | None]:
    if raw_seed is None:
        return int(default_seed), None
    if isinstance(raw_seed, bool):
        return None, "Seed must be a non-negative integer."
    if isinstance(raw_seed, float) and not raw_seed.is_integer():
        return None, f"Invalid seed '{raw_seed}'."
    try:
        seed = int(raw_seed)
    except (TypeError, ValueError):
        return None, f"Invalid seed '{raw_seed}'."
    if seed < 0:
        return None, "Seed must be non-negative."
    return seed, None


def _parse_init_config(config: Any) -> tuple[dict[str, Any] | None, str | None]:
    if not isinstance(config, dict):
        return None, "Duel configuration must be a JSON object."

    raw_scenario = config.get("scenario") if "scenario" in config else config.get("case")
    if not isinstance(raw_scenario, str) or raw_scenario not in DUEL_SCENARIOS:
        return None, f"Unknown or missing scenario '{raw_scenario}'."

    raw_left = config.get("left") if "left" in config else config.get("base")
    if "right" in config:
        raw_right = config.get("right")
    elif "base" in config:
        raw_right = "corridor"
    else:
        raw_right = None

    left = resolve_controller_id(raw_left) if isinstance(raw_left, str) else None
    right = resolve_controller_id(raw_right) if isinstance(raw_right, str) else None
    if left is None:
        return None, f"Unknown left controller '{raw_left}'."
    if right is None:
        return None, f"Unknown right controller '{raw_right}'."
    if left == right:
        return None, f"Left and right controllers must differ (both resolved to '{left}')."

    for side_label, cid in (("left", left), ("right", right)):
        if not controller_assets_ready(cid):
            spec = get_controller_spec(cid)
            missing = [p.name for p in spec.required_paths if not p.exists()] if spec else []
            return None, f"Controller '{cid}' ({side_label}) requires missing assets: {', '.join(missing)}."

    sc_meta = DUEL_SCENARIOS[raw_scenario]
    seed, seed_err = _parse_seed(config.get("seed"), sc_meta["seed"])
    if seed_err is not None or seed is None:
        return None, seed_err or "Invalid seed."

    return {
        "left": left,
        "right": right,
        "scenario": raw_scenario,
        "seed": seed,
        "split": str(sc_meta["split"]),
        "horizon": int(sc_meta["horizon"]),
    }, None


def _merge_reset_config(
    reset_payload: dict[str, Any],
    current_cfg: dict[str, Any],
) -> dict[str, Any]:
    next_left = (
        reset_payload.get("left")
        if "left" in reset_payload
        else reset_payload.get("base", current_cfg["left"])
    )
    next_right = (
        reset_payload.get("right")
        if "right" in reset_payload
        else current_cfg["right"]
    )
    next_scenario = (
        reset_payload.get("scenario")
        if "scenario" in reset_payload
        else reset_payload.get("case", current_cfg["scenario"])
    )
    if "seed" in reset_payload:
        next_seed = reset_payload.get("seed")
    elif next_scenario == current_cfg["scenario"]:
        next_seed = current_cfg["seed"]
    else:
        next_seed = None
    return {
        "left": next_left,
        "right": next_right,
        "scenario": next_scenario,
        "seed": next_seed,
    }


def _check_route_file_exists(
    scenario: str,
    seed: int,
    split: str,
    horizon: int,
) -> tuple[bool, str]:
    probe_env = TrafficEnv(
        scenario=scenario,
        seed=seed,
        split=split,
        horizon=horizon,
        sublane=False,
    )
    try:
        route_path = probe_env._resolve_route_file(scenario, seed, split)
        if not route_path.exists():
            return (
                False,
                f"Missing route file for scenario '{scenario}' (seed={seed}, split='{split}'): {route_path.name}.",
            )
        return True, ""
    except (OSError, ValueError) as exc:
        return False, f"Failed to resolve route file for '{scenario}': {exc}"
    finally:
        probe_env.close()


async def _send_error(ws: WebSocket, message: str) -> None:
    try:
        await ws.send_json(build_error_message(message))
    except Exception:
        pass


async def _cleanup_workers(workers: list[tuple[Any, mp.Process]]) -> None:
    for pipe, proc in workers:
        if proc.is_alive():
            try:
                pipe.send("end")
            except (OSError, BrokenPipeError, EOFError, ValueError):
                pass
    for pipe, proc in workers:
        try:
            if proc.is_alive():
                proc.terminate()
                await asyncio.to_thread(proc.join, 2.0)
            if proc.is_alive():
                proc.kill()
                await asyncio.to_thread(proc.join, 1.0)
        except Exception:
            pass
        finally:
            try:
                pipe.close()
            except Exception:
                pass


async def _spawn_workers(
    ctx: mp.context.SpawnContext,
    cfg: dict[str, Any],
) -> list[tuple[Any, mp.Process]]:
    workers: list[tuple[Any, mp.Process]] = []
    try:
        for cname in (cfg["left"], cfg["right"]):
            pipe, child = ctx.Pipe()
            proc = ctx.Process(
                target=side,
                args=(child, cname, cfg["scenario"], cfg["seed"], cfg["split"], cfg["horizon"]),
                daemon=True,
            )
            try:
                proc.start()
            except Exception:
                try:
                    child.close()
                except Exception:
                    pass
                try:
                    pipe.close()
                except Exception:
                    pass
                raise
            child.close()
            workers.append((pipe, proc))

        ready_msgs = await asyncio.wait_for(
            asyncio.gather(*(asyncio.to_thread(p.recv) for p, _ in workers)),
            WORKER_STARTUP_TIMEOUT_SEC,
        )
        for msg in ready_msgs:
            if isinstance(msg, dict) and msg.get("type") == "error":
                raise RuntimeError(str(msg.get("message", "Duel worker failed to start.")))
        return workers
    except Exception:
        await _cleanup_workers(workers)
        raise


async def _recv_or_cancel(
    ws: WebSocket,
    timeout_sec: float,
    cancel_ev: asyncio.Event,
) -> str | None:
    recv_task = asyncio.create_task(ws.receive_text())
    cancel_task = asyncio.create_task(cancel_ev.wait())
    try:
        done, pending = await asyncio.wait(
            {recv_task, cancel_task},
            timeout=timeout_sec,
            return_when=asyncio.FIRST_COMPLETED,
        )
        for task in pending:
            task.cancel()
        if cancel_task in done and cancel_ev.is_set():
            return None
        if recv_task in done:
            return recv_task.result()
        raise asyncio.TimeoutError()
    except BaseException:
        recv_task.cancel()
        cancel_task.cancel()
        raise


async def compare(ws: WebSocket) -> None:
    global _active_cancel
    if not _is_allowed_origin(ws):
        await ws.close(code=1008)
        return
    if lock.locked():
        if _active_cancel is not None:
            _active_cancel.set()
        try:
            await asyncio.wait_for(lock.acquire(), timeout=4.0)
        except asyncio.TimeoutError:
            await ws.accept()
            await ws.close(code=1013)
            return
    else:
        await lock.acquire()

    cancel_ev = asyncio.Event()
    _active_cancel = cancel_ev
    try:
        await ws.accept()
        ctx = mp.get_context("spawn")
        workers: list[tuple[Any, mp.Process]] = []
        try:
            raw_init = await asyncio.wait_for(ws.receive_text(), INIT_TIMEOUT_SEC)
            config = json.loads(raw_init)
            cfg, err = _parse_init_config(config)
            if err is not None or cfg is None:
                await _send_error(ws, err or "Invalid duel configuration.")
                return

            ok, route_err = await asyncio.to_thread(
                _check_route_file_exists,
                cfg["scenario"],
                cfg["seed"],
                cfg["split"],
                cfg["horizon"],
            )
            if not ok:
                await _send_error(ws, route_err)
                return

            workers = await _spawn_workers(ctx, cfg)
            route_table = await asyncio.to_thread(_get_route_table)
            route_keys = sorted(route_table.keys())
            director = ScenarioDirector(cfg["scenario"], seed=cfg["seed"])
            queued_spawns: list[dict[str, Any]] = []
            last_sim_time = 0.0
            last_active_vehicles = 0
            manual_seq = 0
            loop = asyncio.get_running_loop()
            session_deadline = loop.time() + MAX_SESSION_SEC

            while True:
                remaining = session_deadline - loop.time()
                if remaining <= 0.0:
                    await _send_error(ws, f"Duel session reached {int(MAX_SESSION_SEC)} s limit.")
                    break

                raw_cmd = await _recv_or_cancel(
                    ws,
                    min(CMD_TIMEOUT_SEC, remaining),
                    cancel_ev,
                )
                if raw_cmd is None:
                    break
                cmd = raw_cmd.strip()
                if cmd == "end":
                    break

                if cmd.startswith("{"):
                    payload = json.loads(cmd)
                    if not isinstance(payload, dict):
                        await _send_error(ws, "Unsupported JSON command in duel session.")
                        break
                    json_cmd = payload.get("cmd")
                    if json_cmd == "switch_scenario":
                        next_sc = str(payload.get("scenario", payload.get("value", "")))
                        if next_sc not in DUEL_SCENARIOS:
                            await _send_error(ws, f"Unknown scenario '{next_sc}'.")
                            break
                        cfg["scenario"] = next_sc
                        banner = director.switch(next_sc, sim_time=last_sim_time)
                        spawns, weather, banner = director.plan_step(
                            last_sim_time,
                            last_active_vehicles,
                            route_table,
                            pending_insertions=len(queued_spawns),
                        )
                        if spawns:
                            queued_spawns.extend(spawns)
                        await ws.send_json(
                            {
                                "type": "scenario_switched",
                                "scenario": next_sc,
                                "scenario_director": banner,
                            }
                        )
                        continue
                    if json_cmd != "reset":
                        await _send_error(ws, "Unsupported JSON command in duel session.")
                        break
                    merged = _merge_reset_config(payload, cfg)
                    new_cfg, new_err = _parse_init_config(merged)
                    if new_err is not None or new_cfg is None:
                        await _send_error(ws, new_err or "Invalid duel reset configuration.")
                        break
                    ok, route_err = await asyncio.to_thread(
                        _check_route_file_exists,
                        new_cfg["scenario"],
                        new_cfg["seed"],
                        new_cfg["split"],
                        new_cfg["horizon"],
                    )
                    if not ok:
                        await _send_error(ws, route_err)
                        break
                    await _cleanup_workers(workers)
                    workers = []
                    cfg = new_cfg
                    director.reset(cfg["scenario"], cfg["seed"], dynamic_mode=(cfg["scenario"] == "spillback_stress"))
                    queued_spawns.clear()
                    last_sim_time = 0.0
                    last_active_vehicles = 0
                    workers = await _spawn_workers(ctx, cfg)
                    continue

                if cmd == "reset":
                    director.reset(cfg["scenario"], cfg["seed"], dynamic_mode=(cfg["scenario"] == "spillback_stress"))
                    queued_spawns.clear()
                    last_sim_time = 0.0
                    last_active_vehicles = 0
                    for pipe, _ in workers:
                        pipe.send("reset")
                    ready_msgs = await asyncio.wait_for(
                        asyncio.gather(*(asyncio.to_thread(p.recv) for p, _ in workers)),
                        WORKER_STARTUP_TIMEOUT_SEC,
                    )
                    for msg in ready_msgs:
                        if isinstance(msg, dict) and msg.get("type") == "error":
                            raise RuntimeError(str(msg.get("message", "Duel worker reset failed.")))
                    continue

                if cmd not in ("step", "pair", "dispatch"):
                    await _send_error(ws, f"Unsupported duel command '{cmd}'.")
                    break

                step_spawns: list[dict[str, Any]] = list(queued_spawns)
                queued_spawns.clear()
                if cmd == "dispatch" and route_keys:
                    manual_seq += 1
                    w_route = route_table.get(("W1_to_J1", "J3_to_E3")) or route_table[route_keys[0]]
                    step_spawns.append(
                        {
                            "id": f"duel_dispatch_{manual_seq}",
                            "type": "ambulance",
                            "route": list(w_route),
                            "depart_lane": "best",
                            "depart_speed": "desired",
                        }
                    )
                elif cmd == "pair" and route_keys:
                    manual_seq += 1
                    picks = (
                        director._rng.sample(route_keys, min(2, len(route_keys)))
                        if len(route_keys) >= 2
                        else [route_keys[0], route_keys[0]]
                    )
                    for idx_p, key in enumerate(picks, 1):
                        step_spawns.append(
                            {
                                "id": f"duel_pair_{manual_seq}_{idx_p}",
                                "type": "ambulance",
                                "route": list(route_table[key]),
                                "depart_lane": "best",
                                "depart_speed": "desired",
                            }
                        )

                dir_spawns, weather, banner = director.plan_step(
                    last_sim_time,
                    last_active_vehicles,
                    route_table,
                    pending_insertions=len(queued_spawns),
                )
                step_spawns.extend(dir_spawns)

                worker_cmd: dict[str, Any] = {
                    "cmd": "step",
                    "scenario": cfg["scenario"],
                    "freeze_static_spawns": bool(director.dynamic_mode),
                    "stop_all_spawns": director.spillback_stage in ("clearing", "cleared"),
                    "spawns": step_spawns,
                    "weather": [weather[0], weather[1]],
                }
                for pipe, _ in workers:
                    pipe.send(worker_cmd)
                frames = await asyncio.wait_for(
                    asyncio.gather(*(asyncio.to_thread(p.recv) for p, _ in workers)),
                    WORKER_STEP_TIMEOUT_SEC,
                )
                for frame in frames:
                    if isinstance(frame, dict) and frame.get("type") == "error":
                        raise RuntimeError(str(frame.get("message", "Duel worker failed.")))
                if frames[0]["t"] != frames[1]["t"]:
                    raise RuntimeError("Clocks diverged between left and right simulations.")
                last_sim_time = float(frames[0]["t"])
                last_active_vehicles = min(
                    len(frames[0].get("vehicles", [])),
                    len(frames[1].get("vehicles", [])),
                )
                for frame in frames:
                    frame["scenario_director"] = banner
                    for sf in frame.get("subframes", []):
                        sf["scenario_director"] = banner
                await ws.send_json(frames)
                if any(f["done"] for f in frames):
                    break
        except (
            asyncio.TimeoutError,
            TimeoutError,
            json.JSONDecodeError,
            KeyError,
            TypeError,
        ) as exc:
            await _send_error(ws, f"Duel protocol error: {exc}")
        except (WebSocketDisconnect, EOFError, BrokenPipeError):
            pass
        except (RuntimeError, ValueError, OSError) as exc:
            await _send_error(ws, str(exc))
        finally:
            if _active_cancel is cancel_ev:
                _active_cancel = None
            await _cleanup_workers(workers)
            try:
                await ws.close()
            except Exception:
                pass
    finally:
        if lock.locked():
            lock.release()
