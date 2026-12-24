"""Use the trained corridor policy when switching a running 107-input demo."""
import json
import numpy as np
from env.config import ROOT
from env.corridor import Corridor
from env.sublane import MODEL, augment
from marl.infer import MARLController


class LiveCorridor:
    uses_sumo_actuated = False
    name = "corridor"

    def __init__(self, env):
        if env is None:
            raise ValueError("LiveCorridor requires a TrafficEnv instance.")
        self.env = env
        self.policy = MARLController(ROOT / "checkpoints/phase3/ippo_best.pt", name=self.name)
        self.weights = np.array(json.loads(MODEL.read_text())["weights"])
        self.reset()

    def reset(self):
        self.planner = Corridor(self.env)
        self.planner.details = {}

    def act(self,obs,info):
        env = self.env
        previous = env.clearance,env._last_state
        try:
            env.clearance = self.weights
            full,env._last_state = augment(env,dict(obs),env.global_state())
            packet = dict(info,action_mask={j:env._compute_action_mask(j) for j in obs})
            self.planner.plan(env,full,packet)
            actions = self.policy.act(full,packet)
            for j,a in actions.items():
                self.planner.details[j]["action"] = a
            return actions
        finally:
            env.clearance,env._last_state = previous
