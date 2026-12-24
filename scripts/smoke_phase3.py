"""Phase 3 smoke test: backend REST/WebSocket schema, live switching, pause, reset, clean exit."""

from __future__ import annotations

import asyncio
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import httpx
import websockets

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from env.config import ALL_SCENARIOS, JUNCTIONS  # noqa: E402

HOST = "127.0.0.1"
PORT = 8000
BASE_HTTP = f"http://{HOST}:{PORT}"
BASE_WS = f"ws://{HOST}:{PORT}/ws"


def _is_pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
        res = subprocess.run(
            ["tasklist", "/FI", f"PID eq {pid}", "/NH"],
            capture_output=True,
            text=True,
            check=False,
        )
        return str(pid) in res.stdout
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


async def _wait_for_server(timeout_sec: float = 20.0) -> dict:
    deadline = time.monotonic() + timeout_sec
    async with httpx.AsyncClient(timeout=2.0) as client:
        while time.monotonic() < deadline:
            try:
                r = await client.get(f"{BASE_HTTP}/health")
                if r.status_code == 200 and r.json().get("ok"):
                    return r.json()
            except Exception:
                pass
            await asyncio.sleep(0.25)
    raise TimeoutError("Backend server did not become healthy in time.")


def _assert_tick_schema(msg: dict) -> None:
    assert msg["type"] == "tick"
    assert isinstance(msg["t"], (int, float))
    assert isinstance(msg["controller"], str)
    assert isinstance(msg["vehicles"], list)
    for v in msg["vehicles"][:5]:
        for key in ("id", "type", "x", "y", "angle", "length"):
            assert key in v, f"Missing vehicle key {key}"
    assert set(msg["signals"].keys()) == set(JUNCTIONS)
    for jid, sig in msg["signals"].items():
        assert isinstance(sig["phase"], int)
        assert isinstance(sig["state"], str) and len(sig["state"]) > 0, f"Bad state at {jid}"
    kpis = msg["kpis"]
    for key in (
        "avg_passenger_wait",
        "ambulance_delay",
        "corridor_time",
        "avg_queue",
        "max_queue",
        "queue",
        "throughput",
        "backlog",
        "teleports",
    ):
        assert key in kpis, f"Missing KPI key {key}"


async def _recv_until(ws, predicate, timeout_sec: float = 15.0) -> dict:
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        remaining = max(0.1, deadline - time.monotonic())
        raw = await asyncio.wait_for(ws.recv(), timeout=remaining)
        msg = json.loads(raw)
        if predicate(msg):
            return msg
    raise TimeoutError("Timed out waiting for matching WebSocket message.")


async def run_checks() -> int:
    health = await _wait_for_server()
    sim_pid = int(health["sim_pid"])
    assert sim_pid > 0, f"Expected spawned sim_pid > 0, got {sim_pid}"
    print(f"[HTTP OK] /health sim_pid={sim_pid}")

    async with httpx.AsyncClient(timeout=5.0) as client:
        net_res = await client.get(f"{BASE_HTTP}/network")
        assert net_res.status_code == 200
        net = net_res.json()
        assert len(net["lanes"]) > 0
        assert len(net["junctions"]) >= 6
        assert set(net["tls_links"].keys()) == set(JUNCTIONS)
        assert "bounds" in net and "center" in net["bounds"]
        print(
            f"[HTTP OK] /network lanes={len(net['lanes'])}, junctions={len(net['junctions'])}, "
            f"bounds={net['bounds']['min_x']}..{net['bounds']['max_x']}"
        )

        st_res = await client.get(f"{BASE_HTTP}/status")
        assert st_res.status_code == 200
        st = st_res.json()
        assert set(st["scenarios"]) == set(ALL_SCENARIOS)
        assert "fixed" in st["available_controllers"]
        assert "actuated" in st["available_controllers"]
        assert "maxpressure" in st["available_controllers"]
        print(f"[HTTP OK] /status controller={st['controller']}, checkpoint={st['checkpoint_exists']}")

    # Speed up simulation to 8x for crisp test turnaround
    async with websockets.connect(BASE_WS) as ws:
        # 1. Check bad message handling
        await ws.send("{not valid json")
        err_msg = await _recv_until(ws, lambda m: m.get("type") == "error")
        assert "Invalid JSON" in err_msg["message"]
        print("[WS OK] Bad JSON survived with error response.")

        # 2. Speed up and verify time advances
        await ws.send(json.dumps({"cmd": "set_speed", "value": 8.0}))
        t0_msg = await _recv_until(ws, lambda m: m.get("type") == "tick")
        _assert_tick_schema(t0_msg)
        t0 = t0_msg["t"]
        t1_msg = await _recv_until(ws, lambda m: m.get("type") == "tick" and m["t"] >= t0 + 3.0)
        _assert_tick_schema(t1_msg)
        print(f"[WS OK] Time advances: {t0} -> {t1_msg['t']} (vehicles={len(t1_msg['vehicles'])})")

        # 3. Switch fixed -> actuated -> maxpressure
        await ws.send(json.dumps({"cmd": "set_controller", "value": "actuated"}))
        act_msg = await _recv_until(
            ws, lambda m: m.get("type") == "tick" and m.get("controller") == "actuated"
        )
        print(f"[WS OK] Switched to actuated at t={act_msg['t']}")

        await ws.send(json.dumps({"cmd": "set_controller", "value": "maxpressure"}))
        mp_msg = await _recv_until(
            ws, lambda m: m.get("type") == "tick" and m.get("controller") == "maxpressure"
        )
        print(f"[WS OK] Switched to maxpressure at t={mp_msg['t']}")

        # 4. Spawn ambulance and verify an ambulance appears in vehicles
        await ws.send(json.dumps({"cmd": "spawn_ambulance"}))
        amb_msg = await _recv_until(
            ws,
            lambda m: m.get("type") == "tick"
            and any(v["id"].startswith("amb_dyn_") for v in m.get("vehicles", [])),
        )
        amb_ids = [v["id"] for v in amb_msg["vehicles"] if v["id"].startswith("amb_dyn_")]
        print(f"[WS OK] Spawned ambulance visible in tick: {amb_ids[0]} at t={amb_msg['t']}")

        # 5. Pause stops time
        await ws.send(json.dumps({"cmd": "pause", "value": True}))
        paused_status = await _recv_until(
            ws, lambda m: m.get("type") == "status" and m.get("paused") is True
        )
        t_paused = paused_status["sim_time"]
        # Drain any in-flight tick from just before pause engaged
        latest_t = t_paused
        while True:
            try:
                raw = await asyncio.wait_for(ws.recv(), timeout=0.2)
                msg = json.loads(raw)
                if msg.get("type") == "tick":
                    latest_t = msg["t"]
            except asyncio.TimeoutError:
                break
        # Wait 1.0 s at 8x speed (would normally advance ~8 sim seconds) and assert no ticks arrive
        await asyncio.sleep(1.0)
        try:
            raw = await asyncio.wait_for(ws.recv(), timeout=0.2)
            msg = json.loads(raw)
            if msg.get("type") == "tick":
                assert msg["t"] == latest_t, f"Time advanced while paused: {latest_t} -> {msg['t']}"
        except asyncio.TimeoutError:
            pass
        print(f"[WS OK] Pause stopped time cleanly at t={latest_t}")

        # 6. Reset restarts simulation cleanly from paused state
        await ws.send(json.dumps({"cmd": "reset", "scenario": "cars_light", "seed": 1}))
        await _recv_until(ws, lambda m: m.get("type") == "reset_done")
        r_tick = await _recv_until(
            ws, lambda m: m.get("type") == "tick" and m["t"] >= 2.0
        )
        _assert_tick_schema(r_tick)
        print(f"[WS OK] Reset restarted simulation cleanly (t={r_tick['t']}).")

    # 7. Check multiple simultaneous clients & refresh survival
    async with websockets.connect(BASE_WS) as ws1, websockets.connect(BASE_WS) as ws2:
        m1 = await _recv_until(ws1, lambda m: m.get("type") == "tick")
        m2 = await _recv_until(ws2, lambda m: m.get("type") == "tick")
        _assert_tick_schema(m1)
        _assert_tick_schema(m2)
        print("[WS OK] Multiple simultaneous clients received valid ticks.")

    return sim_pid


def main() -> None:
    popen_kwargs: dict = {
        "cwd": ROOT,
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
        "text": True,
    }
    if os.name == "nt":
        popen_kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP

    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "backend.server:app",
            "--host",
            HOST,
            "--port",
            str(PORT),
            "--log-level",
            "warning",
        ],
        **popen_kwargs,
    )
    sim_pid = 0
    try:
        sim_pid = asyncio.run(run_checks())
    finally:
        if os.name == "nt":
            proc.send_signal(signal.CTRL_BREAK_EVENT)
        else:
            proc.send_signal(signal.SIGINT)
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)

    # Give spawned child up to 2s to finish libsumo.close() if parent was terminated
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline and _is_pid_alive(sim_pid):
        time.sleep(0.1)
    assert not _is_pid_alive(sim_pid), f"Orphan SUMO sim process still alive: pid={sim_pid}"
    print(f"[EXIT OK] Server and spawned SUMO sim_pid={sim_pid} shut down with no orphans.")
    print("Phase 3 backend smoke test PASSED.")


if __name__ == "__main__":
    main()
