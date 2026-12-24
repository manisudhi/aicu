"""Reserve up to two downstream signals. Immediate emergency FSM always wins."""
import numpy as np
from env.config import APPROACH_ORDER, JUNCTIONS, OBS_DIM, STATE_DIM
from env.sublane import DIM
from backend.preemption import LivePreemptionWrapper
from baselines.actuated import ActuatedController
from baselines.preemption import movement_to_phase

P3 = DIM + 16
GRAPH = P3 + 4*3*9


def dimensions(mode: bool | str) -> tuple[int, int]:
    if not mode:
        return OBS_DIM, STATE_DIM
    n = {"p3": P3, "randomized": P3, "graph": GRAPH}.get(mode, DIM)
    return n, n * 6 + 14


class Hold(ActuatedController):
    uses_sumo_actuated = False


class Corridor:
    def __init__(self, env):
        self.live = LivePreemptionWrapper(Hold(),env=env)
        self.live.reset()
        self.history = []
        self.flushes = self.reservations = self.contested = 0

    def plan(self,e,obs,info):
        actions = self.live.act(obs,info)
        requests = {j:[] for j in JUNCTIONS}
        for rec in self.live.scheduler.registry.records.values():
            if not rec.next_junction or rec.route_index < 0:
                continue
            edges = []
            for raw in rec.route[rec.route_index:]:
                edge = raw.removesuffix(".240")
                if not edges or edges[-1]!=edge:
                    edges.append(edge)
            eta = rec.eta
            for hop in range(1,min(len(edges)-1,3)):
                edge,out = edges[hop:hop+2]
                if edge not in e._edge_to_approach:
                    break
                j,a,_,p,m = e._edge_to_approach[edge]
                eta += (p+m)/max(5,e._edge_free_speed[edge])
                phase = movement_to_phase(a,e._turn_dir_map.get((edge,out),"through"))
                clear = float(obs[j][107+22*APPROACH_ORDER.index(a)+20+int(phase>=2)])*20
                slack = eta-clear-5
                requests[j].append(dict(id=rec.id,hop=hop,phase=phase,eta=round(eta,2),
                    clear=round(clear,2),slack=round(slack,2),blocked=e._last_outgoing_occ.get(out,0)>=.85,
                    rank=slack-min(15,rec.waiting_time*.3)))
        self.details = {}
        for j,rs in requests.items():
            mask = e._compute_action_mask(j)
            direct = j in self.live.active_junctions
            phase = actions[j] if direct else None
            x = np.zeros((4,4),np.float32)
            for r in rs:
                k = r["phase"]
                x[k] = (
                    min(1, x[k, 0] + 0.25),
                    max(x[k, 1], 1 - min(1, r["eta"] / 90)),
                    max(x[k, 2], r["clear"] / 20),
                    0.0,
                )
            if direct:
                x[phase, 3] = 1.0
            eligible = [r for r in rs if r["clear"]>0 and r["slack"]<=18 and not r["blocked"]]
            self.reservations += len(rs)
            if eligible and not direct and not getattr(e,"no_flush",False):
                self.contested += len({r["phase"] for r in eligible})>1
                def score(r):
                    return (r["rank"]-2*sum(q["phase"]==r["phase"] for q in eligible),r["id"])
                wanted = min(eligible,key=score)["phase"]
                if mask[wanted]:
                    phase = wanted
                    self.flushes += 1
            info["action_mask"][j] = mask if phase is None else [i==phase for i in range(4)]
            self.details[j] = dict(requests=rs,forced=phase,direct=direct)
            obs[j] = np.concatenate((obs[j],x.ravel()))
        if e.mode=="graph":
            self.history.append({j:obs[j][[56,57,58,59,60,61,62,63,64]] for j in JUNCTIONS})
            self.history = self.history[-3:]
            for j in JUNCTIONS:
                seq = np.zeros((4,3,9),np.float32)
                for i,a in enumerate(APPROACH_ORDER):
                    n = e._neighbors[j][a]
                    if n:
                        seq[i,-len(self.history):] = [h[n] for h in self.history]
                obs[j] = np.concatenate((obs[j],seq.ravel()))
        e._last_state = np.concatenate([obs[j] for j in JUNCTIONS]+[e._last_state[-14:]])
        info["corridor"] = self.details
