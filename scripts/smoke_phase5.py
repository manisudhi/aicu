"""Phase 5 smoke test: all 5 WS modes, ambulance lifecycle, preemption release, replay parity."""

from __future__ import annotations

import asyncio
import gzip
import json
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx
import numpy as np
import websockets

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from env.config import JUNCTIONS, NUM_PHASES, OBS_DIM  # noqa: E402
from marl.infer import MARLController  # noqa: E402
from marl.model import load_policy_checkpoint, select_policy_actions  # noqa: E402

HOST = "127.0.0.1"
ALL_MODES = ("fixed", "actuated", "maxpressure", "mappo", "mappo_preempt")


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind((HOST, 0))
        return int(s.getsockname()[1])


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


async def _wait_for_server(
    base_http: str,
    proc: subprocess.Popen,
    timeout_sec: float = 25.0,
) -> dict:
    deadline = time.monotonic() + timeout_sec
    async with httpx.AsyncClient(timeout=2.0) as client:
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                raise RuntimeError(f"Backend process exited prematurely with code {proc.returncode}.")
            try:
                r = await client.get(f"{base_http}/health")
                if r.status_code == 200 and r.json().get("ok"):
                    return r.json()
            except Exception:
                pass
            await asyncio.sleep(0.25)
    raise TimeoutError("Backend server did not become healthy in time.")


async def _recv_until(ws, predicate, timeout_sec: float = 45.0) -> dict:
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        remaining = max(0.1, deadline - time.monotonic())
        raw = await asyncio.wait_for(ws.recv(), timeout=remaining)
        msg = json.loads(raw)
        if predicate(msg):
            return msg
    raise TimeoutError("Timed out waiting for matching WebSocket message.")


def verify_inference_parity() -> None:
    ckpt_path = ROOT / "checkpoints" / "mappo_best.pt"
    actor, obs_norm, _ = load_policy_checkpoint(ckpt_path, device="cpu")
    ctrl = MARLController(checkpoint_path=ckpt_path, name="mappo")
    rng = np.random.default_rng(2026)
    for _ in range(20):
        obs = {j: rng.normal(0.0, 2.0, size=(OBS_DIM,)).astype(np.float32) for j in JUNCTIONS}
        masks = {}
        for j in JUNCTIONS:
            m = [bool(rng.random() < 0.5) for _ in range(NUM_PHASES)]
            m[int(rng.integers(0, NUM_PHASES))] = True
            masks[j] = m
        a_ref = select_policy_actions(actor, obs_norm, obs, masks, device="cpu", deterministic=True)
        a_inf = ctrl.act(obs, {"action_mask": masks})
        assert a_ref == a_inf, f"MARLController parity mismatch: {a_ref} vs {a_inf}"
    print("[INF OK] MARLController matches marl.model.select_policy_actions across 20 masks.")


def verify_replay_identical_demand() -> None:
    gz_path = ROOT / "results" / "replay" / "comparison.json.gz"
    manifest_path = ROOT / "results" / "replay" / "manifest.json"
    assert gz_path.exists(), f"Missing replay file: {gz_path}"
    assert manifest_path.exists(), f"Missing replay manifest: {manifest_path}"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    with gzip.open(gz_path, "rb") as fh:
        replay = json.loads(fh.read().decode("utf-8"))
    assert replay["route_sha256"] == manifest["route_sha256"]
    assert len(replay["fixed"]["frames"]) == len(replay["mappo"]["frames"])
    assert len(replay["fixed"]["frames"]) > 100
    assert (ROOT / replay["route_file"]).exists()
    print(
        f"[REPLAY OK] {replay['scenario']} ({replay['split']} seed={replay['seed']}, "
        f"{len(replay['fixed']['frames'])} frames, sha256={replay['route_sha256'][:12]}...)"
    )


async def run_ws_checks(base_http: str, base_ws: str, proc: subprocess.Popen) -> int:
    health = await _wait_for_server(base_http, proc)
    sim_pid = int(health["sim_pid"])

    async with httpx.AsyncClient(timeout=5.0) as client:
        st = (await client.get(f"{base_http}/status")).json()
        assert st["checkpoint_exists"] is True
        assert set(st["available_controllers"]) == set(ALL_MODES)
        rep = await client.get(f"{base_http}/replay")
        assert rep.status_code == 200
        print(f"[HTTP OK] /status all 5 modes available; /replay OK.")

    async with websockets.connect(base_ws) as ws:
        # Reset to cars_light seed=0 at 10x speed for crisp ambulance lifecycle tests
        await ws.send(json.dumps({"cmd": "reset", "scenario": "cars_light", "seed": 0}))
        await _recv_until(ws, lambda m: m.get("type") == "reset_done")
        await ws.send(json.dumps({"cmd": "set_speed", "value": 10.0}))

        seen_dyn_ids: set[str] = set()
        for mode in ALL_MODES:
            await ws.send(json.dumps({"cmd": "set_controller", "value": mode}))
            await _recv_until(
                ws, lambda m, target=mode: m.get("type") == "tick" and m.get("controller") == target
            )

            await ws.send(json.dumps({"cmd": "spawn_ambulance"}))
            spawn_msg = await _recv_until(
                ws,
                lambda m: m.get("type") == "tick"
                and any(
                    v["id"].startswith("amb_dyn_") and v["id"] not in seen_dyn_ids
                    for v in m.get("vehicles", [])
                ),
            )
            amb_id = next(
                v["id"]
                for v in spawn_msg["vehicles"]
                if v["id"].startswith("amb_dyn_") and v["id"] not in seen_dyn_ids
            )
            seen_dyn_ids.add(amb_id)
            assert amb_id in spawn_msg.get("ambulance_routes", {}), (
                f"Missing ambulance_routes entry for {amb_id}"
            )

            # Wait until ambulance completes its route and verify preemption (if active) releases
            preempt_activated = False
            preempt_released = False
            deadline = time.monotonic() + 50.0
            finished = False
            while time.monotonic() < deadline:
                raw = await asyncio.wait_for(ws.recv(), timeout=15.0)
                msg = json.loads(raw)
                if msg.get("type") != "tick":
                    continue
                preempted = msg.get("preempted_junctions", [])
                if mode == "mappo_preempt" and preempted:
                    preempt_activated = True
                present = any(v["id"] == amb_id for v in msg.get("vehicles", []))
                if not present:
                    finished = True
                    # Check no override remains stuck once all ambulances clear
                    if mode == "mappo_preempt":
                        for _ in range(8):
                            raw2 = await asyncio.wait_for(ws.recv(), timeout=5.0)
                            msg2 = json.loads(raw2)
                            if msg2.get("type") != "tick":
                                continue
                            if not msg2.get("preempted_junctions"):
                                preempt_released = True
                                break
                    break

            assert finished, f"[{mode}] Spawned ambulance {amb_id} did not finish in time."
            if mode == "mappo_preempt":
                assert preempt_activated, "Preemption did not activate for approaching ambulance."
                assert preempt_released, "Preemption remained stuck after ambulance passed."
                print(f"[WS OK] mode={mode:14s} | {amb_id} appeared, preempted & released, finished.")
            else:
                print(f"[WS OK] mode={mode:14s} | {amb_id} appeared and finished cleanly.")

        # Switch away from mappo_preempt and verify preempted_junctions is empty
        await ws.send(json.dumps({"cmd": "set_controller", "value": "fixed"}))
        back_msg = await _recv_until(
            ws, lambda m: m.get("type") == "tick" and m.get("controller") == "fixed"
        )
        assert back_msg.get("preempted_junctions", []) == []
        print("[WS OK] Switched back to fixed with 0 stuck preemptions.")

    return sim_pid


def main() -> None:
    verify_inference_parity()
    verify_replay_identical_demand()

    port = _pick_free_port()
    base_http = f"http://{HOST}:{port}"
    base_ws = f"ws://{HOST}:{port}/ws"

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
            str(port),
            "--log-level",
            "warning",
        ],
        **popen_kwargs,
    )
    sim_pid = 0
    try:
        sim_pid = asyncio.run(run_ws_checks(base_http, base_ws, proc))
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

    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline and _is_pid_alive(sim_pid):
        time.sleep(0.1)
    assert not _is_pid_alive(sim_pid), f"Orphan SUMO sim process still alive: pid={sim_pid}"
    print(f"[EXIT OK] Server and spawned SUMO sim_pid={sim_pid} shut down cleanly.")
    print("Phase 5 smoke test PASSED.")


if __name__ == "__main__":
    main()
