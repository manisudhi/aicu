"""Regression tests for Task 1 core environment, MARL, and script bugfixes."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import torch

from env.config import JUNCTIONS, NUM_PHASES, OBS_DIM, STATE_DIM
from env.corridor import GRAPH, P3, Corridor, dimensions
from env.sublane import DIM
from marl.model import Actor, load_policy_checkpoint
from marl.normalize import RunningMeanStd


class BugfixRegressionTests(unittest.TestCase):
    def test_dimensions_false_returns_base_dims(self) -> None:
        self.assertEqual(dimensions(False), (OBS_DIM, STATE_DIM))
        self.assertEqual(dimensions(True), (DIM, DIM * 6 + 14))
        self.assertEqual(dimensions("p3"), (P3, P3 * 6 + 14))
        self.assertEqual(dimensions("graph"), (GRAPH, GRAPH * 6 + 14))

    def test_corridor_direct_flag_only_marks_forced_phase(self) -> None:
        e = SimpleNamespace(
            mode="p3",
            _last_state=np.zeros(14, dtype=np.float32),
            _edge_to_approach={
                "e0": ("J2", "E", False, 0.0, 200.0),
                "n0": ("J2", "N", False, 0.0, 200.0),
                "next": ("J3", "E", False, 0.0, 200.0),
            },
            _edge_free_speed={"e0": 10.0, "n0": 10.0, "next": 10.0},
            _turn_dir_map={},
            _last_outgoing_occ={},
            _compute_action_mask=lambda j: [True] * NUM_PHASES,
        )

        def make_veh(vid: str, edge: str) -> SimpleNamespace:
            return SimpleNamespace(
                id=vid,
                next_junction="J1",
                route_index=0,
                route=("start", edge, "next", "exit"),
                eta=3.0,
                waiting_time=0.0,
            )

        planner = Corridor.__new__(Corridor)
        planner.flushes = planner.reservations = planner.contested = 0
        planner.history = []
        planner.live = SimpleNamespace(
            act=lambda o, i: {j: 0 for j in JUNCTIONS},
            active_junctions=["J2"],
            scheduler=SimpleNamespace(
                registry=SimpleNamespace(
                    records={"v0": make_veh("v0", "e0"), "v1": make_veh("v1", "n0")}
                )
            ),
        )

        obs = {j: np.ones(DIM, dtype=np.float32) for j in JUNCTIONS}
        info: dict = {"action_mask": {}}
        planner.plan(e, obs, info)

        x = obs["J2"][DIM:P3].reshape(4, 4)
        self.assertEqual(float(x[0, 3]), 1.0)
        self.assertEqual(float(x[1, 3]), 0.0)
        self.assertEqual(float(x[2, 3]), 0.0)
        self.assertEqual(float(x[3, 3]), 0.0)

    def test_graph_actor_all_absent_mask_returns_finite(self) -> None:
        actor = Actor(obs_dim=GRAPH, hidden_dim=64, num_layers=2, num_actions=NUM_PHASES)
        obs = torch.zeros((2, GRAPH), dtype=torch.float32)
        all_absent = torch.ones((2, NUM_PHASES), dtype=torch.bool)
        logits = actor(obs, neighbor_mask=all_absent)
        self.assertTrue(torch.isfinite(logits).all())

    def test_graph_actor_rejects_non_2d_obs(self) -> None:
        actor = Actor(obs_dim=GRAPH, hidden_dim=64, num_layers=2, num_actions=NUM_PHASES)
        with self.assertRaises(AssertionError):
            actor(torch.zeros((GRAPH,), dtype=torch.float32))

    def test_marl_controller_graph_uses_raw_neighbor_mask(self) -> None:
        from marl.infer import MARLController

        actor = Actor(obs_dim=GRAPH, hidden_dim=32, num_layers=2, num_actions=NUM_PHASES)
        norm = RunningMeanStd(shape=(GRAPH,))
        # Force normalized neighbor mask slot values positive even when raw is 0.0
        norm.mean[82:107:8] = -10.0
        with tempfile.TemporaryDirectory() as tmp:
            ckpt_path = Path(tmp) / "graph_test.pt"
            torch.save(
                {
                    "actor": actor.state_dict(),
                    "obs_norm": norm.state_dict(),
                    "obs_dim": GRAPH,
                    "config": {"actor_hidden": 32, "actor_layers": 2, "num_actions": NUM_PHASES},
                },
                ckpt_path,
            )
            loaded_actor, _, _ = load_policy_checkpoint(ckpt_path, device="cpu")
            self.assertEqual(loaded_actor.obs_dim, GRAPH)
            ctrl = MARLController(ckpt_path, name="graph_test")
            obs = {j: np.zeros(GRAPH, dtype=np.float32) for j in JUNCTIONS}
            masks = {j: [True] * NUM_PHASES for j in JUNCTIONS}
            seen_masks: list[torch.Tensor | None] = []
            orig_forward = ctrl.actor.forward

            def spy_forward(x, mask=None, neighbor_mask=None):
                seen_masks.append(neighbor_mask)
                return orig_forward(x, mask=mask, neighbor_mask=neighbor_mask)

            with patch.object(ctrl.actor, "forward", side_effect=spy_forward):
                actions = ctrl.act(obs, {"action_mask": masks})
            self.assertEqual(set(actions.keys()), set(JUNCTIONS))
            self.assertEqual(len(seen_masks), 1)
            self.assertIsNotNone(seen_masks[0])
            self.assertTrue(bool(seen_masks[0].all()))

    def test_fit_clearance_prunes_per_approach_only(self) -> None:
        from scripts.fit_clearance import prune_active_by_approach

        active = {
            ("J1", "E"): ({"v1"}, [1.0, 2.0], 10.0),
            ("J2", "E"): ({"v2"}, [3.0, 4.0], 10.0),
        }
        # v1 left ("J1", "E") and entered ("J2", "E")
        incoming_by_app = {
            ("J1", "E"): set(),
            ("J2", "E"): {"v1", "v2"},
        }
        data: list = []
        prune_active_by_approach(active, incoming_by_app, 12.5, data)
        self.assertNotIn(("J1", "E"), active)
        self.assertIn(("J2", "E"), active)
        self.assertEqual(data, [([1.0, 2.0], 2.5)])

    def test_live_corridor_rejects_none_env(self) -> None:
        from backend.corridor import LiveCorridor

        with self.assertRaises(ValueError):
            LiveCorridor(None)

    def test_traffic_env_restores_actuated_phase_from_tls_data(self) -> None:
        from env.traffic_env import TrafficEnv

        env = TrafficEnv.__new__(TrafficEnv)
        env._started = True
        env._actuated_mode = True
        env._preemption = {j: False for j in JUNCTIONS}
        env._manual_priority = {"J1"}
        env._current_phase = {j: (2 if j == "J1" else 0) for j in JUNCTIONS}
        env._tls_data = {j: {"sumo_phase_indices": {"0": 0, "1": 3, "2": 7, "3": 10}} for j in JUNCTIONS}
        env._tls_states = {j: "G" for j in JUNCTIONS}
        env._state_to_phase = {j: {} for j in JUNCTIONS}
        env._last_outgoing_occ = {}
        env._last_link_pax = {}
        env._compute_action_mask = lambda j: [True] * NUM_PHASES
        tls_mock = MagicMock()
        env._traci = SimpleNamespace(
            trafficlight=tls_mock,
            simulationStep=MagicMock(side_effect=StopIteration),
        )
        env._metrics = MagicMock()
        with self.assertRaises(StopIteration):
            env.step({})
        tls_mock.setProgram.assert_called_once_with("J1", "actuated")
        tls_mock.setPhase.assert_called_once_with("J1", 7)

    def test_walkthrough_escapes_script_tag_without_compare_html(self) -> None:
        from scripts.walkthrough import render_walkthrough_html

        frame = {
            "t": 1,
            "nodes": {j: [0.0, 0.0] for j in JUNCTIONS},
            "frame": {"vehicles": []},
            "metrics": {"ambulance_delay": 0.0, "throughput": 0, "avg_passenger_wait": 0.0, "queue": 0},
            "wait": 0.0,
            "decision": {},
            "actions": {j: 0 for j in JUNCTIONS},
            "note": "</script><script>alert(1)</script>",
        }
        with patch.object(Path, "read_text", side_effect=AssertionError("Must not read compare.html")):
            html = render_walkthrough_html([[frame, frame]])
        self.assertNotIn("</script><script>", html)
        self.assertIn(r"<\/script>", html)

    def test_export_walkthrough_mux_and_chrome_guards(self) -> None:
        from scripts.export_walkthrough import find_chrome, mux

        with self.assertRaises(ValueError):
            mux(b"")
        with patch("shutil.which", return_value="/usr/bin/google-chrome"):
            self.assertEqual(find_chrome(), "/usr/bin/google-chrome")


if __name__ == "__main__":
    unittest.main()
