import unittest
from types import SimpleNamespace

import numpy as np

from env.config import JUNCTIONS, OBS_DIM, STATE_DIM
from env.sublane import DIM, GLOBAL, features, cohort
from scripts.evaluate_v2 import TrafficEnv, _make_controller


class PhaseTwoTests(unittest.TestCase):
    def test_width_and_zone_overlap(self):
        bus = SimpleNamespace(vid="b", vtype="bus", speed=0, pcu=3)
        rows = [(bus,20,0.125,0.375,10,True)]
        f = features(rows)
        np.testing.assert_allclose(f[:8], [.1,.1,0,0,.05,.05,0,0])
        self.assertEqual(f[17],.25)
        self.assertEqual(cohort(rows,True), {"b":20})
        self.assertFalse(cohort(rows,False))

    def test_lateral_movement(self):
        bike = SimpleNamespace(vid="m", vtype="two_wheeler", speed=4, pcu=.5)
        left = features([(bike,5,.8,.9,2,False)])
        right = features([(bike,5,.1,.2,2,False)])
        self.assertGreater(left[3], right[3])
        self.assertEqual(left[12:],right[12:])
        self.assertEqual(left[16],.1)

    def test_priority_inference(self):
        env = TrafficEnv(scenario="amb_conflicting",seed=1,split="multi_amb",sublane=True,horizon=200)
        try:
            ctrl,_ = _make_controller("p2_ippo_live",env)
            obs,info = env.reset()
            ctrl.reset()
            saw_forecast = False
            while True:
                state = env.global_state()
                self.assertEqual(state.shape,(GLOBAL,))
                self.assertTrue(np.isfinite(state).all())
                for i,j in enumerate(JUNCTIONS):
                    np.testing.assert_array_equal(state[i*DIM:(i+1)*DIM],obs[j])
                    extra = obs[j][OBS_DIM:].reshape(4,22)
                    self.assertTrue(((extra>=0)&(extra<=1)).all())
                    saw_forecast |= bool(extra[:,-2:].any())
                obs,_,done,info = env.step(ctrl.act(obs,info))
                if done:
                    break
            self.assertTrue(saw_forecast)
        finally:
            env.close()

    def test_original_observation(self):
        env = TrafficEnv()
        try:
            obs,_ = env.reset()
            self.assertEqual(len(obs[JUNCTIONS[0]]),OBS_DIM)
            self.assertEqual(len(env.global_state()),STATE_DIM)
        finally:
            env.close()
