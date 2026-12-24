"""Tests for Task 3: Live server, worker telemetry, and /compare redirect."""

from __future__ import annotations

import asyncio
import json
import os
import queue
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

import backend.server as server_mod
from backend.controllers import create_controller
from backend.server import _sanitize_preemption, app
from backend.sim_process import (
    _WorkerState,
    _apply_controller_switch,
    _build_ambulance_telemetry,
    _build_tick_payload,
    _create_controller,
    _preemption_state,
)
from env.config import APPROACH_ORDER, JUNCTIONS
from env.traffic_env import TrafficEnv


class ServerCorridorTests(unittest.TestCase):
    def test_sanitize_preemption_allows_corridor_and_sublane_live(self) -> None:
        for cid in (
            "corridor",
            "p2_ippo_live",
            "p2_ippo_coop_live",
            "p2_mappo_live",
            "p3_ippo_coop",
            "p3_mappo",
            "p4_mappo",
            "p5_ippo",
            "ippo_live",
            "ippo_coop_live",
            "mappo_preempt",
        ):
            enabled, jns = _sanitize_preemption(
                {"controller": cid, "preempted_junctions": [{"junction_id": "J1"}]}
            )
            self.assertTrue(enabled, f"Expected preemption enabled for {cid}")
            self.assertEqual(len(jns), 1)

        for cid in ("fixed", "actuated", "maxpressure", "ippo", "ippo_coop", "mappo"):
            enabled, jns = _sanitize_preemption(
                {"controller": cid, "preempted_junctions": [{"junction_id": "J1"}]}
            )
            self.assertFalse(enabled, f"Expected preemption disabled for {cid}")
            self.assertEqual(jns, [])

    def test_status_and_compare_redirect(self) -> None:
        with TestClient(app) as client:
            st = client.get("/status").json()
            self.assertIn("controller_catalog", st)
            self.assertIn("corridor", st)
            self.assertIn("clearances", st)
            self.assertIsInstance(st["corridor"], dict)
            self.assertIsInstance(st["clearances"], dict)
            self.assertEqual(len(st["controller_catalog"]), 17)
            for item in st["controller_catalog"]:
                self.assertNotIn("phase", item["label"].lower())
                self.assertNotIn("phase", item["category"].lower())

            with patch.dict(os.environ, {}, clear=False):
                os.environ.pop("AICUXORA_FRONTEND_URL", None)
                self.assertTrue(client.get("/health").json()["ok"])
                self.assertEqual(client.get("/network").status_code, 200)
                resp = client.get("/compare")
                self.assertEqual(resp.status_code, 200)
                self.assertIn("?duel=1", resp.text)
                self.assertNotIn("Corridor lab", resp.text)
                self.assertNotIn("phase", resp.text.lower())

            with patch.dict(os.environ, {"AICUXORA_FRONTEND_URL": "http://127.0.0.1:5173/"}):
                resp_env = client.get("/compare")
                self.assertEqual(resp_env.status_code, 200)
                self.assertIn("http://127.0.0.1:5173/?duel=1", resp_env.text)
                self.assertNotIn("Corridor lab", resp_env.text)

    def test_worker_preemption_telemetry_and_tick_payload(self) -> None:
        env = TrafficEnv(scenario="amb_multi_junction", seed=0, split="multi_amb", horizon=60)
        try:
            obs, info = env.reset()
            for cid in ("p2_ippo_live", "corridor", "mappo_preempt"):
                ctrl = _create_controller(cid, env=env)
                ctrl.reset()
                state = _WorkerState(controller_name=cid)
                acts = ctrl.act(obs, info)
                obs, _, _, info = env.step(acts)

                enabled, preempted = _preemption_state(state, ctrl)
                self.assertTrue(enabled)
                self.assertIsInstance(preempted, list)

                tick = _build_tick_payload(env, state, ctrl, info)
                self.assertIn("corridor", tick)
                self.assertIn("clearances", tick)
                self.assertTrue(tick["preemption_enabled"])
                if cid == "corridor":
                    self.assertEqual(set(tick["corridor"].keys()), set(JUNCTIONS))
                    self.assertEqual(set(tick["clearances"].keys()), set(JUNCTIONS))
                elif cid == "p2_ippo_live":
                    self.assertEqual(tick["corridor"], {})
                    self.assertEqual(set(tick["clearances"].keys()), set(JUNCTIONS))
                    for jid in JUNCTIONS:
                        self.assertEqual(set(tick["clearances"][jid].keys()), set(APPROACH_ORDER))
                else:
                    self.assertEqual(tick["corridor"], {})
                    self.assertEqual(tick["clearances"], {})
        finally:
            env.close()

    def test_ambulance_telemetry_flags_received_priority_for_corridor_and_sublane(self) -> None:
        env = TrafficEnv(scenario="amb_multi_junction", seed=0, split="multi_amb", horizon=60)
        try:
            obs, info = env.reset()
            env.spawn_ambulance()
            obs, _, _, info = env.step({j: 0 for j in JUNCTIONS})
            amb_list = info.get("ambulances", [])
            for _ in range(10):
                if amb_list:
                    break
                obs, _, _, info = env.step({j: 0 for j in JUNCTIONS})
                amb_list = info.get("ambulances", [])

            self.assertTrue(len(amb_list) > 0, "Expected an active ambulance in amb_multi_junction")
            amb_id = str(amb_list[0]["id"])

            for cid in ("p2_ippo_live", "corridor", "mappo_preempt"):
                ctrl = create_controller(cid, env=env)
                ctrl.reset()
                state = _WorkerState(controller_name=cid)
                preempted = [{"junction_id": "J1", "target_amb_id": amb_id, "compatible_amb_ids": []}]
                telemetry = _build_ambulance_telemetry(env, state, ctrl, preempted, info)
                row = next((r for r in telemetry if r["id"] == amb_id), None)
                self.assertIsNotNone(row, f"Expected telemetry row for {amb_id} under {cid}")
                assert row is not None
                if not row.get("blocked", False):
                    self.assertTrue(row["is_preempted"], f"Expected is_preempted=True for {cid}")
                    self.assertEqual(row["status"], "preempted")
                if hasattr(ctrl, "reset_preemption_state"):
                    ctrl.reset_preemption_state()
        finally:
            env.close()

    def test_apply_controller_switch_resets_and_handles_missing_assets(self) -> None:
        env = TrafficEnv(scenario="amb_multi_junction", seed=0, split="multi_amb", horizon=30)
        try:
            env.reset()
            ctrl = _create_controller("corridor", env=env)
            ctrl.reset()
            state = _WorkerState(controller_name="corridor", control_epoch=1)
            env.set_preemption("J1", True)
            fq: queue.Queue = queue.Queue()

            # Missing asset during switch should emit error and keep current controller
            with patch("backend.sim_process._create_controller", side_effect=FileNotFoundError("missing ckpt")):
                kept = _apply_controller_switch(env, state, ctrl, "p4_mappo", 2, fq)
            self.assertIs(kept, ctrl)
            self.assertEqual(state.controller_name, "corridor")
            err_msg = fq.get_nowait()
            self.assertEqual(err_msg["type"], "error")
            self.assertIn("missing ckpt", err_msg["message"])

            # Valid switch should reset preemption, env._preemption, and amb_tracker
            env.set_preemption("J2", True)
            with patch.object(ctrl, "reset_preemption_state", wraps=ctrl.reset_preemption_state) as spy_reset, patch.object(
                state.amb_tracker, "reset", wraps=state.amb_tracker.reset
            ) as spy_amb:
                switched = _apply_controller_switch(env, state, ctrl, "fixed", 3, fq)
            spy_reset.assert_called_once()
            spy_amb.assert_called_once()
            self.assertFalse(any(env._preemption.values()))
            self.assertEqual(state.controller_name, "fixed")
            self.assertEqual(switched.name, "fixed")
        finally:
            env.close()

    def test_pump_frames_forwards_corridor_and_clearances(self) -> None:
        async def _run() -> list[tuple[str, bool]]:
            sent: list[tuple[str, bool]] = []
            fq: queue.Queue = queue.Queue()
            fq.put(
                {
                    "type": "tick",
                    "control_epoch": 5,
                    "t": 10.0,
                    "controller": "corridor",
                    "preemption_enabled": True,
                    "preempted_junctions": [{"junction_id": "J1"}],
                    "ambulances": [],
                    "vehicles": [],
                    "signals": {},
                    "kpis": {},
                    "ambulance_routes": {},
                    "corridor": {"J1": {"mode": "PRE-CLEAR"}},
                    "clearances": {"J1": {"N": {"through_left_s": 2.5, "right_s": 1.0}}},
                }
            )
            fake_sim = SimpleNamespace(frame_queue=fq)
            fake_hub = MagicMock()
            fake_hub.broadcast.side_effect = lambda text, is_tick: sent.append((text, is_tick))

            saved_status = dict(server_mod._state.status)
            saved_tick_json = server_mod._state.latest_tick_json
            try:
                with patch.object(server_mod._state, "sim", fake_sim), patch.object(
                    server_mod._state, "hub", fake_hub
                ), patch.object(server_mod._state, "control_epoch", 5):
                    task = asyncio.create_task(server_mod._pump_frames())
                    await asyncio.sleep(0.05)
                    task.cancel()
                    try:
                        await task
                    except asyncio.CancelledError:
                        pass
            finally:
                server_mod._state.status.clear()
                server_mod._state.status.update(saved_status)
                server_mod._state.latest_tick_json = saved_tick_json
            return sent

        sent = asyncio.run(_run())
        self.assertEqual(len(sent), 1)
        payload = json.loads(sent[0][0])
        self.assertTrue(payload["preemption_enabled"])
        self.assertEqual(payload["corridor"], {"J1": {"mode": "PRE-CLEAR"}})
        self.assertEqual(payload["clearances"], {"J1": {"N": {"through_left_s": 2.5, "right_s": 1.0}}})

    def test_status_endpoint_includes_corridor_and_clearances_keys(self) -> None:
        st = asyncio.run(server_mod.get_status())
        self.assertIn("corridor", st)
        self.assertIn("clearances", st)
        self.assertIn("junction_stress", st)
        self.assertIn("scenario_director", st)
        self.assertIsInstance(st["corridor"], dict)
        self.assertIsInstance(st["clearances"], dict)

    def test_evaluation_endpoint_and_switch_scenario_command(self) -> None:
        from backend.protocol import parse_client_command

        payload = server_mod.get_evaluation()
        self.assertEqual(payload["default_suite_id"], "held_out_baseline")
        self.assertGreaterEqual(len(payload["suites"]), 2)
        cmd, err = parse_client_command(json.dumps({"cmd": "switch_scenario", "scenario": "spillback_stress"}))
        self.assertIsNone(err)
        self.assertEqual(cmd, {"cmd": "switch_scenario", "scenario": "spillback_stress"})


if __name__ == "__main__":
    unittest.main()
