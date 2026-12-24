"""End-to-end tests for live 3D duel WebSocket, telemetry schema, and hardening."""

from __future__ import annotations

import asyncio
import json
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

import backend.compare as compare_mod
from backend.server import app
from backend.sim_process import _create_controller
from env.config import JUNCTIONS
from env.traffic_env import TrafficEnv

_FRAME_KEYS = {
    "t",
    "controller",
    "label",
    "label_short",
    "vehicles",
    "signals",
    "metrics",
    "wait",
    "preemption_enabled",
    "preempted_junctions",
    "ambulances",
    "ambulance_routes",
    "corridor",
    "clearances",
    "subframes",
    "done",
}

_SUBFRAME_KEYS = {
    "t",
    "vehicles",
    "signals",
    "kpis",
    "ambulances",
    "ambulance_routes",
    "preempted_junctions",
    "corridor",
    "clearances",
}


class LiveDuelTests(unittest.TestCase):
    def _assert_frame_schema(self, frame: dict, expected_ctrl: str, expected_t: float) -> None:
        self.assertTrue(_FRAME_KEYS.issubset(frame.keys()), f"Missing keys: {_FRAME_KEYS - frame.keys()}")
        self.assertEqual(frame["controller"], expected_ctrl)
        self.assertEqual(frame["t"], expected_t)
        self.assertNotIn("phase", str(frame["label"]).lower())
        self.assertNotIn("phase", str(frame["label_short"]).lower())
        self.assertIsInstance(frame["vehicles"], list)
        self.assertIsInstance(frame["signals"], dict)
        self.assertIsInstance(frame["metrics"], dict)
        self.assertIsInstance(frame["wait"], (int, float))
        self.assertIsInstance(frame["preempted_junctions"], list)
        self.assertIsInstance(frame["ambulances"], list)
        self.assertIsInstance(frame["ambulance_routes"], dict)
        self.assertIsInstance(frame["corridor"], dict)
        self.assertIsInstance(frame["clearances"], dict)
        subframes = frame["subframes"]
        self.assertEqual(len(subframes), 5)
        for idx, sf in enumerate(subframes, 1):
            self.assertTrue(
                _SUBFRAME_KEYS.issubset(sf.keys()),
                f"Missing subframe keys: {_SUBFRAME_KEYS - sf.keys()}",
            )
            self.assertEqual(sf["t"], expected_t - 5 + idx)
            self.assertIsInstance(sf["vehicles"], list)
            self.assertIsInstance(sf["signals"], dict)
            self.assertIsInstance(sf["kpis"], dict)

    def test_corridor_controller_direct_step(self) -> None:
        env = TrafficEnv(scenario="ambulance_frequent", split="test", seed=100, horizon=300)
        try:
            obs, info = env.reset()
            ctrl = _create_controller("corridor", env)
            ctrl.reset()
            while True:
                actions = ctrl.act(obs, info)
                json.dumps(ctrl.corridor_details)
                obs, _, done, info = env.step(actions)
                self.assertEqual(info["invalid_actions"], 0)
                if done:
                    break
            self.assertGreater(ctrl.planner.reservations, 0)
        finally:
            env.close()

    def test_duel_p2_ippo_live_vs_corridor(self) -> None:
        client = TestClient(app)
        self.assertEqual(client.get("/compare").status_code, 200)
        with client.websocket_connect("/ws/compare") as ws:
            ws.send_json(
                {
                    "left": "p2_ippo_live",
                    "right": "corridor",
                    "case": "amb_multi_junction",
                }
            )
            cmds = ["step", "dispatch", "pair"] + ["step"] * 8
            for i, cmd in enumerate(cmds, 1):
                ws.send_text(cmd)
                left, right = ws.receive_json()
                self._assert_frame_schema(left, "p2_ippo_live", 5 * i)
                self._assert_frame_schema(right, "corridor", 5 * i)
                self.assertTrue(left["preemption_enabled"])
                self.assertTrue(right["preemption_enabled"])
                self.assertEqual(set(left["clearances"].keys()), set(JUNCTIONS))
                self.assertEqual(set(right["clearances"].keys()), set(JUNCTIONS))
                self.assertEqual(set(right["corridor"].keys()), set(JUNCTIONS))
                for sf in right["subframes"]:
                    self.assertEqual(set(sf["corridor"].keys()), set(JUNCTIONS))
                    self.assertEqual(set(sf["clearances"].keys()), set(JUNCTIONS))

    def test_duel_mappo_preempt_vs_p4_mappo(self) -> None:
        client = TestClient(app)
        with client.websocket_connect("/ws/compare") as ws:
            ws.send_json(
                {
                    "left": "mappo_preempt",
                    "right": "p4_mappo",
                    "case": "amb_conflicting",
                }
            )
            for i, cmd in enumerate(["step", "dispatch", "pair", "step", "step"], 1):
                ws.send_text(cmd)
                left, right = ws.receive_json()
                self._assert_frame_schema(left, "mappo_preempt", 5 * i)
                self._assert_frame_schema(right, "p4_mappo", 5 * i)
                self.assertTrue(left["preemption_enabled"])
                self.assertTrue(right["preemption_enabled"])
                self.assertEqual(set(right["corridor"].keys()), set(JUNCTIONS))
                self.assertEqual(set(right["clearances"].keys()), set(JUNCTIONS))

    def test_duel_rejects_canonical_duplicate(self) -> None:
        client = TestClient(app)
        with client.websocket_connect("/ws/compare") as ws:
            ws.send_json(
                {
                    "left": "corridor",
                    "right": "p3_ippo",
                    "scenario": "amb_multi_junction",
                }
            )
            err = ws.receive_json()
            self.assertEqual(err["type"], "error")
            self.assertIn("corridor", err["message"].lower())
            with self.assertRaises(WebSocketDisconnect):
                ws.receive_json()

    def test_duel_rejects_missing_stress_route(self) -> None:
        client = TestClient(app)
        with client.websocket_connect("/ws/compare") as ws:
            ws.send_json(
                {
                    "left": "fixed",
                    "right": "actuated",
                    "scenario": "bus_stop",
                    "seed": 999,
                }
            )
            err = ws.receive_json()
            self.assertEqual(err["type"], "error")
            self.assertIn("route", err["message"].lower())
            with self.assertRaises(WebSocketDisconnect):
                ws.receive_json()

        orig_exists = Path.exists

        def fake_exists(path_obj: Path) -> bool:
            if path_obj.as_posix().endswith("stress/bus_stop_300.rou.xml"):
                return False
            return orig_exists(path_obj)

        with patch.object(Path, "exists", fake_exists):
            with client.websocket_connect("/ws/compare") as ws:
                ws.send_json(
                    {
                        "left": "fixed",
                        "right": "actuated",
                        "scenario": "bus_stop",
                    }
                )
                err = ws.receive_json()
                self.assertEqual(err["type"], "error")
                self.assertIn("route", err["message"].lower())
                with self.assertRaises(WebSocketDisconnect):
                    ws.receive_json()

    def test_duel_origin_validation_and_legacy_aliases(self) -> None:
        client = TestClient(app)
        with self.assertRaises(WebSocketDisconnect) as ctx:
            with client.websocket_connect(
                "/ws/compare",
                headers={"Origin": "https://evil.example.com"},
            ):
                pass
        self.assertEqual(ctx.exception.code, 1008)

        with client.websocket_connect(
            "/ws/compare",
            headers={"Origin": "http://localhost:5173"},
        ) as ws:
            ws.send_text("[1, 2, 3]")
            err = ws.receive_json()
            self.assertEqual(err["type"], "error")
            with self.assertRaises(WebSocketDisconnect):
                ws.receive_json()

        with client.websocket_connect(
            "/ws/compare",
            headers={"Origin": "http://127.0.0.1:8000"},
        ) as ws:
            ws.send_json({"base": "actuated", "case": "amb_multi_junction"})
            ws.send_text("step")
            left, right = ws.receive_json()
            self._assert_frame_schema(left, "actuated", 5)
            self._assert_frame_schema(right, "corridor", 5)

    def test_duel_scenarios_and_hardening_helpers(self) -> None:
        expected_multi = {
            "amb_multi_junction",
            "amb_conflicting",
            "amb_compatible",
            "amb_three_plus",
            "amb_spillback",
            "amb_bus_blocked",
        }
        expected_test = {
            "cars_light",
            "mixed",
            "rush_asymmetric",
            "spillback_stress",
            "ambulance_frequent",
        }
        expected_stress = {"bus_stop", "surge", "motorcycles", "rain"}
        self.assertEqual(
            set(compare_mod.DUEL_SCENARIOS.keys()),
            expected_multi | {"peak"} | expected_test | expected_stress,
        )
        for name in expected_multi:
            self.assertEqual(compare_mod.DUEL_SCENARIOS[name], {"split": "multi_amb", "seed": 0, "horizon": 600})
        self.assertEqual(compare_mod.DUEL_SCENARIOS["peak"], {"split": "peak", "seed": 200, "horizon": 1800})
        for name in expected_test:
            self.assertEqual(compare_mod.DUEL_SCENARIOS[name], {"split": "test", "seed": 100, "horizon": 1800})
        for name in expected_stress:
            self.assertEqual(compare_mod.DUEL_SCENARIOS[name], {"split": "stress", "seed": 300, "horizon": 900})
        self.assertEqual(compare_mod.MAX_SESSION_SEC, 900.0)

        for sample in ("amb_multi_junction", "peak", "cars_light", "bus_stop"):
            meta = compare_mod.DUEL_SCENARIOS[sample]
            ok, msg = compare_mod._check_route_file_exists(
                sample, meta["seed"], meta["split"], meta["horizon"]
            )
            self.assertTrue(ok, msg)

        events: list[str] = []
        pipe = MagicMock()
        pipe.send.side_effect = lambda x: events.append(f"send:{x}")
        pipe.close.side_effect = lambda: events.append("pipe.close")
        proc = MagicMock()
        proc.is_alive.return_value = True
        proc.terminate.side_effect = lambda: events.append("proc.terminate")
        proc.kill.side_effect = lambda: events.append("proc.kill")
        proc.join.side_effect = lambda t=None: events.append(f"proc.join({t})")

        asyncio.run(compare_mod._cleanup_workers([(pipe, proc)]))
        self.assertEqual(
            events,
            ["send:end", "proc.terminate", "proc.join(2.0)", "proc.kill", "proc.join(1.0)", "pipe.close"],
        )

        parent_pipe = MagicMock()
        child_pipe = MagicMock()
        bad_proc = MagicMock()
        bad_proc.start.side_effect = RuntimeError("spawn failed")
        fake_ctx = MagicMock()
        fake_ctx.Pipe.return_value = (parent_pipe, child_pipe)
        fake_ctx.Process.return_value = bad_proc
        cfg = {
            "left": "fixed",
            "right": "actuated",
            "scenario": "amb_multi_junction",
            "seed": 0,
            "split": "multi_amb",
            "horizon": 600,
        }
        with self.assertRaises(RuntimeError):
            asyncio.run(compare_mod._spawn_workers(fake_ctx, cfg))
        child_pipe.close.assert_called_once()
        parent_pipe.close.assert_called_once()

    def test_duel_json_reset_across_splits_uses_target_default_seed(self) -> None:
        client = TestClient(app)
        with client.websocket_connect("/ws/compare") as ws:
            ws.send_json({"left": "fixed", "right": "actuated", "scenario": "amb_multi_junction"})
            ws.send_text("step")
            left, right = ws.receive_json()
            self._assert_frame_schema(left, "fixed", 5)
            self._assert_frame_schema(right, "actuated", 5)

            # Switch split multi_amb (seed=0) -> peak (seed=200) without specifying seed
            ws.send_json({"cmd": "reset", "scenario": "peak"})
            ws.send_text("step")
            left, right = ws.receive_json()
            self._assert_frame_schema(left, "fixed", 5)
            self._assert_frame_schema(right, "actuated", 5)

            # Switch split peak (seed=200) -> stress (seed=300) using legacy aliases without seed
            ws.send_json({"cmd": "reset", "base": "maxpressure", "case": "bus_stop"})
            ws.send_text("step")
            left, right = ws.receive_json()
            self._assert_frame_schema(left, "maxpressure", 5)
            self._assert_frame_schema(right, "actuated", 5)

    def test_duel_live_switch_scenario_and_identical_dynamic_spawns(self) -> None:
        client = TestClient(app)
        with client.websocket_connect("/ws/compare") as ws:
            ws.send_json({"left": "fixed", "right": "actuated", "scenario": "mixed"})
            ws.send_text("step")
            left1, right1 = ws.receive_json()
            self._assert_frame_schema(left1, "fixed", 5)
            self._assert_frame_schema(right1, "actuated", 5)

            ws.send_json({"cmd": "switch_scenario", "scenario": "spillback_stress"})
            switched = ws.receive_json()
            self.assertEqual(switched["type"], "scenario_switched")
            self.assertEqual(switched["scenario"], "spillback_stress")

            ws.send_text("pair")
            left2, right2 = ws.receive_json()
            self._assert_frame_schema(left2, "fixed", 10)
            self._assert_frame_schema(right2, "actuated", 10)
            self.assertIn("junction_stress", left2)
            self.assertIn("outgoing_occ", left2)
            self.assertEqual(left2["scenario_director"]["scenario"], "spillback_stress")
            dyn_left = {(v["id"], v["type"]) for v in left2["vehicles"] if v["id"].startswith(("dyn_", "duel_pair_"))}
            dyn_right = {(v["id"], v["type"]) for v in right2["vehicles"] if v["id"].startswith(("dyn_", "duel_pair_"))}
            self.assertTrue(len(dyn_left) > 0)
            self.assertEqual(dyn_left, dyn_right)


if __name__ == "__main__":
    unittest.main()
