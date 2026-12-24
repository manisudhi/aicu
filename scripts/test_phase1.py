"""Run with python -m unittest scripts.test_phase1."""
import unittest

from env.config import JUNCTIONS
from env.metrics import MetricsTracker
from scripts.evaluate_v2 import TrafficEnv, _make_controller


class PhaseOneTests(unittest.TestCase):
    def test_wait_and_delay(self):
        tracker = MetricsTracker()
        tracker.record_step(1, 1, {"a": ("car", 5, 10), "b": ("bus", 0, 10)}, ["c"], [], 0)
        self.assertEqual(tracker.veh_stopped, {"a": 0, "b": 1, "c": 1})
        self.assertEqual(tracker.veh_delay, {"a": 0.5, "b": 1, "c": 1})
        tracker.reset()
        self.assertFalse(tracker.veh_stopped)

    def test_actuated_handoff(self):
        env = TrafficEnv(scenario="amb_conflicting", seed=0, split="multi_amb", horizon=600)
        try:
            ctrl, _ = _make_controller("actuated_live", env)
            self.assertTrue(ctrl.uses_sumo_actuated)
            obs, info = env.reset()
            ctrl.reset()
            env.set_sumo_actuated(True)
            taken, released = set(), set()
            while True:
                previous = env._manual_priority.copy()
                actions = ctrl.act(obs, info)
                obs, _, done, info = env.step(actions)
                taken.update(env._manual_priority)
                released.update(previous - env._manual_priority)
                for jid in JUNCTIONS:
                    program = env._traci.trafficlight.getProgram(jid)
                    if jid in env._manual_priority:
                        self.assertEqual(program, "online")
                        self.assertEqual(env._current_phase[jid], actions[jid])
                    else:
                        self.assertEqual(program, "actuated")
                if done:
                    break
            self.assertTrue(taken)
            self.assertEqual(taken, released)
            self.assertFalse(env._manual_priority)
        finally:
            env.close()
