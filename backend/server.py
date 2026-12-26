from __future__ import annotations

import asyncio
import gzip
import html
import json
import os
from pathlib import Path
import queue
import sys
from contextlib import asynccontextmanager
from functools import lru_cache
from typing import Any

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from fastapi.staticfiles import StaticFiles

from env.config import ALL_SCENARIOS, ROOT

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.eval_loader import load_evaluation_payload
from backend.network import get_network_payload
from backend.protocol import (
    ALL_CONTROLLERS,
    available_controllers,
    build_controller_ack_message,
    build_error_message,
    checkpoint_exists,
    controller_catalog,
    is_preemption_controller,
    parse_client_command,
    to_active_controller,
)
from backend.scenario_director import ALL_LIVE_SCENARIOS
from backend.sim_process import SimManager
from backend.v2_live import V2SimManager
from env.v2_network import V2NetworkRegistry

USE_V2_LIVE = os.environ.get("AICUXORA_V2", "0").strip() in ("1", "true", "yes")
DEFAULT_V2_CTRL = "cond_prot_24p"


class _ClientHub:
    def __init__(self) -> None:
        self._clients: dict[WebSocket, asyncio.Queue[str]] = {}
        self._tasks: dict[WebSocket, asyncio.Task[None]] = {}

    async def _sender_loop(self, ws: WebSocket, q: asyncio.Queue[str]) -> None:
        try:
            while True:
                payload = await q.get()
                await ws.send_text(payload)
        except Exception:
            pass

    def register(self, ws: WebSocket, initial_tick_json: str | None = None) -> None:
        q: asyncio.Queue[str] = asyncio.Queue(maxsize=4)
        if initial_tick_json is not None:
            try:
                q.put_nowait(initial_tick_json)
            except asyncio.QueueFull:
                pass
        self._clients[ws] = q
        self._tasks[ws] = asyncio.create_task(self._sender_loop(ws, q))

    def unregister(self, ws: WebSocket) -> None:
        self._clients.pop(ws, None)
        task = self._tasks.pop(ws, None)
        if task is not None:
            task.cancel()

    def broadcast(self, msg_text: str, is_tick: bool) -> None:
        for ws, q in list(self._clients.items()):
            if is_tick and q.full():
                try:
                    q.get_nowait()
                except asyncio.QueueEmpty:
                    pass
            try:
                q.put_nowait(msg_text)
            except asyncio.QueueFull:
                if not is_tick:
                    try:
                        q.get_nowait()
                        q.put_nowait(msg_text)
                    except Exception:
                        pass


class _ServerState:
    def __init__(self) -> None:
        self.sim: SimManager | None = None
        self.hub = _ClientHub()
        self.pump_task: asyncio.Task[None] | None = None
        self.latest_tick_json: str | None = None
        self.control_epoch: int = 1
        self.status: dict[str, Any] = {
            "control_epoch": 1,
            "controller": DEFAULT_V2_CTRL if USE_V2_LIVE else "fixed",
            "active_controller": to_active_controller(DEFAULT_V2_CTRL) if USE_V2_LIVE else "fixed_time",
            "preemption_enabled": is_preemption_controller(DEFAULT_V2_CTRL) if USE_V2_LIVE else False,
            "preempted_junctions": [],
            "ambulances": [],
            "corridor": {},
            "clearances": {},
            "outgoing_occ": {},
            "spillback_edges": [],
            "junction_stress": {},
            "active_vehicles": 0,
            "scenario_director": {},
            "scenario": "mixed" if USE_V2_LIVE else "peak",
            "seed": 0,
            "speed": 1.0,
            "paused": False,
            "sim_time": 0.0,
        }


_state = _ServerState()


def _sanitize_preemption(item: dict[str, Any]) -> tuple[bool, list[dict[str, Any]]]:
    ctrl_name = str(item.get("controller", _state.status["controller"]))
    enabled = is_preemption_controller(ctrl_name)
    preempted = list(item.get("preempted_junctions", [])) if enabled else []
    return enabled, preempted


async def _pump_frames() -> None:
    try:
        while True:
            sim = _state.sim
            if sim is None:
                await asyncio.sleep(0.05)
                continue

            batch: list[dict[str, Any]] = []
            while True:
                try:
                    batch.append(sim.frame_queue.get_nowait())
                except queue.Empty:
                    break

            if not batch:
                await asyncio.sleep(0.01)
                continue

            non_ticks: list[dict[str, Any]] = []
            latest_tick: dict[str, Any] | None = None
            for item in batch:
                item_epoch = int(item.get("control_epoch", _state.control_epoch))
                if item_epoch < _state.control_epoch:
                    continue
                if item.get("type") == "tick":
                    latest_tick = item
                else:
                    non_ticks.append(item)

            for item in non_ticks:
                msg_type = item.get("type")
                if msg_type == "reset_done":
                    ctrl_name = str(item.get("controller", _state.status["controller"]))
                    enabled = is_preemption_controller(ctrl_name)
                    _state.status["scenario"] = item.get("scenario", _state.status["scenario"])
                    _state.status["seed"] = item.get("seed", _state.status["seed"])
                    _state.status["paused"] = False
                    _state.status["sim_time"] = 0.0
                    _state.status["preemption_enabled"] = enabled
                    _state.status["preempted_junctions"] = []
                    _state.status["ambulances"] = []
                    _state.status["corridor"] = {}
                    _state.status["clearances"] = {}
                elif msg_type == "scenario_switched":
                    _state.status["scenario"] = item.get("scenario", _state.status["scenario"])
                    _state.status["scenario_director"] = item.get("scenario_director", {})
                elif msg_type == "status":
                    enabled, preempted = _sanitize_preemption(item)
                    item["preemption_enabled"] = enabled
                    item["preempted_junctions"] = preempted
                    item["active_controller"] = to_active_controller(str(item.get("controller", _state.status["controller"])))
                    for k in (
                        "control_epoch",
                        "controller",
                        "active_controller",
                        "scenario",
                        "seed",
                        "speed",
                        "paused",
                        "sim_time",
                        "ambulances",
                        "junction_stress",
                        "scenario_director",
                    ):
                        if k in item:
                            _state.status[k] = item[k]
                    _state.status["preemption_enabled"] = enabled
                    _state.status["preempted_junctions"] = preempted
                _state.hub.broadcast(json.dumps(item), is_tick=False)

            if latest_tick is not None:
                enabled, preempted = _sanitize_preemption(latest_tick)
                ctrl_name = str(latest_tick["controller"])
                active_ctrl = to_active_controller(ctrl_name)
                _state.status["control_epoch"] = int(latest_tick.get("control_epoch", _state.control_epoch))
                _state.status["controller"] = ctrl_name
                _state.status["active_controller"] = active_ctrl
                _state.status["scenario"] = latest_tick.get("scenario", _state.status["scenario"])
                _state.status["seed"] = latest_tick.get("seed", _state.status["seed"])
                _state.status["speed"] = latest_tick.get("speed", _state.status["speed"])
                _state.status["paused"] = latest_tick.get("paused", _state.status["paused"])
                _state.status["sim_time"] = latest_tick["t"]
                _state.status["preemption_enabled"] = enabled
                _state.status["preempted_junctions"] = preempted
                _state.status["ambulances"] = latest_tick.get("ambulances", [])
                corridor_data = latest_tick.get("corridor", {})
                clearances_data = latest_tick.get("clearances", {})
                outgoing_occ = latest_tick.get("outgoing_occ", {})
                spillback_edges = latest_tick.get("spillback_edges", [])
                junction_stress = latest_tick.get("junction_stress", {})
                active_vehicles = int(latest_tick.get("active_vehicles", len(latest_tick.get("vehicles", []))))
                scenario_director = latest_tick.get("scenario_director", {})
                _state.status["corridor"] = corridor_data
                _state.status["clearances"] = clearances_data
                _state.status["outgoing_occ"] = outgoing_occ
                _state.status["spillback_edges"] = spillback_edges
                _state.status["junction_stress"] = junction_stress
                _state.status["active_vehicles"] = active_vehicles
                _state.status["scenario_director"] = scenario_director
                wire_tick = {
                    "type": "tick",
                    "control_epoch": _state.status["control_epoch"],
                    "t": latest_tick["t"],
                    "controller": ctrl_name,
                    "active_controller": active_ctrl,
                    "preemption_enabled": enabled,
                    "preempted_junctions": preempted,
                    "ambulances": latest_tick.get("ambulances", []),
                    "vehicles": latest_tick["vehicles"],
                    "pedestrians": latest_tick.get("pedestrians", []),
                    "pedestrian_crossings": latest_tick.get("pedestrian_crossings", {}),
                    "signals": latest_tick["signals"],
                    "world_state_summary": latest_tick.get("world_state_summary"),
                    "kpis": latest_tick["kpis"],
                    "outgoing_occ": outgoing_occ,
                    "spillback_edges": spillback_edges,
                    "junction_stress": junction_stress,
                    "active_vehicles": active_vehicles,
                    "scenario_director": scenario_director,
                    "ambulance_routes": latest_tick.get("ambulance_routes", {}),
                    "corridor": corridor_data,
                    "clearances": clearances_data,
                    "scenario": _state.status["scenario"],
                }
                tick_json = json.dumps(wire_tick)
                _state.latest_tick_json = tick_json
                _state.hub.broadcast(tick_json, is_tick=True)
    except asyncio.CancelledError:
        pass


@asynccontextmanager
async def lifespan(app: FastAPI):
    if USE_V2_LIVE:
        sim: Any = V2SimManager(initial_scenario="mixed", initial_seed=0, initial_controller=DEFAULT_V2_CTRL)
        _state.status["scenario"] = "mixed"
    else:
        get_network_payload()
        sim = SimManager(initial_scenario="peak", initial_seed=0, initial_controller="fixed")
    sim.start()
    _state.sim = sim
    _state.pump_task = asyncio.create_task(_pump_frames())
    try:
        yield
    finally:
        if _state.pump_task is not None:
            _state.pump_task.cancel()
            try:
                await _state.pump_task
            except asyncio.CancelledError:
                pass
            _state.pump_task = None
        if _state.sim is not None:
            _state.sim.stop(timeout=5.0)
            _state.sim = None


app = FastAPI(title="AICUXORA Traffic Control Server", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
async def get_health() -> dict[str, Any]:
    return {"ok": True, "sim_pid": _state.sim.pid if _state.sim else None}


@app.get("/network")
async def get_network() -> dict[str, Any]:
    if USE_V2_LIVE:
        return V2NetworkRegistry().export_viewer_network_payload()
    return get_network_payload()


@app.get("/status")
async def get_status() -> dict[str, Any]:
    return {
        "controllers": list(ALL_CONTROLLERS),
        "available_controllers": available_controllers(),
        "controller_catalog": controller_catalog(),
        "scenarios": list(ALL_LIVE_SCENARIOS),
        "checkpoint_exists": checkpoint_exists(),
        "control_epoch": _state.status["control_epoch"],
        "controller": _state.status["controller"],
        "active_controller": _state.status["active_controller"],
        "preemption_enabled": _state.status["preemption_enabled"],
        "preempted_junctions": _state.status["preempted_junctions"],
        "ambulances": _state.status["ambulances"],
        "corridor": _state.status["corridor"],
        "clearances": _state.status["clearances"],
        "outgoing_occ": _state.status["outgoing_occ"],
        "spillback_edges": _state.status["spillback_edges"],
        "junction_stress": _state.status["junction_stress"],
        "active_vehicles": _state.status["active_vehicles"],
        "scenario_director": _state.status["scenario_director"],
        "scenario": _state.status["scenario"],
        "seed": _state.status["seed"],
        "speed": _state.status["speed"],
        "paused": _state.status["paused"],
        "sim_time": _state.status["sim_time"],
    }


@app.get("/evaluation")
def get_evaluation() -> dict[str, Any]:
    return load_evaluation_payload()


@lru_cache(maxsize=2)
def _load_replay_bytes(mtime_ns: int) -> bytes:
    replay_path = ROOT / "results" / "replay" / "comparison.json.gz"
    with gzip.open(replay_path, "rb") as fh:
        return fh.read()


@app.get("/replay")
def get_replay() -> Response:
    replay_path = ROOT / "results" / "replay" / "comparison.json.gz"
    if not replay_path.exists():
        raise HTTPException(status_code=404, detail=f"Replay file not found: {replay_path}")
    raw = _load_replay_bytes(replay_path.stat().st_mtime_ns)
    return Response(content=raw, media_type="application/json")


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket) -> None:
    await websocket.accept()
    _state.hub.register(websocket, _state.latest_tick_json)
    try:
        while True:
            raw = await websocket.receive_text()
            cmd, err = parse_client_command(raw)
            if err is not None or cmd is None:
                await websocket.send_text(json.dumps(build_error_message(err or "Invalid command.")))
                continue
            if cmd["cmd"] == "set_controller":
                _state.control_epoch += 1
                new_ctrl = str(cmd["value"])
                _state.status["control_epoch"] = _state.control_epoch
                _state.status["controller"] = new_ctrl
                _state.status["active_controller"] = to_active_controller(new_ctrl)
                _state.status["preemption_enabled"] = is_preemption_controller(new_ctrl)
                _state.status["preempted_junctions"] = []
                _state.status["corridor"] = {}
                _state.status["clearances"] = {}
                _state.latest_tick_json = None
                cmd["epoch"] = _state.control_epoch
                if _state.sim is not None:
                    _state.sim.send_command(cmd)
                ack = build_controller_ack_message(_state.control_epoch, new_ctrl)
                _state.hub.broadcast(json.dumps(ack), is_tick=False)
                continue
            if cmd["cmd"] == "reset":
                _state.control_epoch += 1
                _state.status["control_epoch"] = _state.control_epoch
                _state.status["preempted_junctions"] = []
                _state.status["ambulances"] = []
                _state.status["corridor"] = {}
                _state.status["clearances"] = {}
                _state.latest_tick_json = None
                cmd["epoch"] = _state.control_epoch
                if _state.sim is not None and not _state.sim.is_alive():
                    _state.sim.restart(
                        str(cmd["scenario"]),
                        int(cmd["seed"]),
                        str(_state.status.get("controller", "fixed")),
                    )
                    continue
            if cmd["cmd"] == "switch_scenario":
                _state.status["scenario"] = cmd["scenario"]
            if _state.sim is not None:
                if not _state.sim.is_alive():
                    _state.sim.restart(
                        str(_state.status.get("scenario", "peak")),
                        int(_state.status.get("seed", 0)),
                        str(_state.status.get("controller", "fixed")),
                    )
                _state.sim.send_command(cmd)
    except WebSocketDisconnect:
        pass
    except Exception:
        pass
    finally:
        _state.hub.unregister(websocket)


from backend.compare import compare
app.websocket("/ws/compare")(compare)


def _compare_redirect_target() -> str:
    frontend_url = os.environ.get("AICUXORA_FRONTEND_URL", "").strip().rstrip("/")
    if frontend_url:
        return f"{frontend_url}/?duel=1"
    return "/?duel=1"


@app.get("/compare")
def compare_page() -> Response:
    target = _compare_redirect_target()
    escaped_target = html.escape(target, quote=True)
    js_target = json.dumps(target)
    doc = (
        "<!doctype html>"
        '<html lang="en">'
        "<head>"
        '<meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        f'<meta http-equiv="refresh" content="0; url={escaped_target}">'
        "<title>AICUXORA Live 3D Duel</title>"
        "</head>"
        '<body style="background:#091522;color:#ebf3ff;font-family:system-ui,sans-serif;padding:2rem;">'
        f'<p>Redirecting to <a href="{escaped_target}" style="color:#53ead3;">Live 3D Duel</a>...</p>'
        f"<script>window.location.replace({js_target});</script>"
        "</body>"
        "</html>"
    )
    return Response(content=doc, media_type="text/html", status_code=200)


_FRONTEND_DIST = ROOT / "frontend" / "dist"
if not os.environ.get("AICUXORA_FRONTEND_URL", "").strip() and (_FRONTEND_DIST / "index.html").exists():
    app.mount("/", StaticFiles(directory=str(_FRONTEND_DIST), html=True), name="frontend")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("backend.server:app", host="0.0.0.0", port=8000, log_level="info")
