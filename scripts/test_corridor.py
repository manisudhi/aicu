"""Deterministic corridor scheduling and topology checks."""
import unittest
from types import SimpleNamespace
import numpy as np
from env.config import JUNCTIONS
from env.corridor import Corridor, P3
from env.sublane import DIM


class CorridorTest(unittest.TestCase):
    def test_competing_routes_and_downstream_guard(self):
        e=SimpleNamespace(mode="p3",_last_state=np.zeros(14),
                          _edge_to_approach={"w":("J2","W",False,0,200),
                                             "n":("J2","N",False,0,200),
                                             "next":("J3","W",False,0,200)},
                          _edge_free_speed={"w":10,"n":10,"next":10},
                          _turn_dir_map={},_last_outgoing_occ={},
                          _compute_action_mask=lambda j:[True]*4)
        def vehicle(edge,wait):
            return SimpleNamespace(next_junction="J1",route_index=0,
                    route=("start",edge,edge+".240","next","exit"),eta=3,id=edge,waiting_time=wait)
        planner=Corridor.__new__(Corridor)
        planner.flushes=planner.reservations=planner.contested=0
        planner.live=SimpleNamespace(act=lambda o,i:{"J2":3},active_junctions=[],
                   scheduler=SimpleNamespace(registry=SimpleNamespace(records={"a":vehicle("w",0),"b":vehicle("n",20)})))
        def plan():
            obs={j:np.ones(DIM,dtype=np.float32) for j in JUNCTIONS}
            info={"action_mask":{}}
            planner.plan(e,obs,info)
            self.assertEqual(len(obs["J2"]),P3)
            self.assertEqual(len(planner.details["J3"]["requests"]),2)
            self.assertTrue(all(r["hop"]==2 for r in planner.details["J3"]["requests"]))
            return info["action_mask"]["J2"]
        self.assertEqual(plan(),[False,True,False,False])
        self.assertEqual(planner.contested,1)
        e._last_outgoing_occ["next"]=.9
        self.assertEqual(plan(),[True]*4)
        planner.live.active_junctions=["J2"]
        self.assertEqual(plan(),[False,False,False,True])

    def test_graph_history(self):
        from scripts.evaluate_v2 import TrafficEnv,_make_controller
        import torch
        torch.set_num_threads(1)
        e=TrafficEnv(scenario="mixed",seed=101,split="test",sublane="graph",horizon=40)
        try:
            ctrl,_=_make_controller("p4_mappo",e)
            obs,info=e.reset()
            for _ in range(8):
                obs,_,_,info=e.step(ctrl.act(obs,info))
                self.assertEqual(info["invalid_actions"],0)
            self.assertEqual(len(e.corridor.history),3)
        finally:
            e.close()
