"""Reserve up to two downstream signals. Immediate emergency FSM always wins."""
import numpy as np
from env.config import (
    APPROACH_ORDER,
    JUNCTIONS,
    NUM_INTERNAL_LINKS,
    NUM_PHASES,
    OBS_DIM,
    OBS_DOWNSTREAM,
    OBS_PER_APPROACH,
    OBS_PHASE_ONEHOT,
    STATE_DIM,
)
from env.sublane import DIM, SUBLANE_PER_APP
from backend.preemption import LivePreemptionWrapper
from baselines.actuated import ActuatedController
from baselines.preemption import movement_to_phase

HISTORY_STEPS = 3
HISTORY_FEATS = OBS_DOWNSTREAM + OBS_PHASE_ONEHOT + 1
_HISTORY_BASE = 4 * OBS_PER_APPROACH
HISTORY_IDX = [_HISTORY_BASE + k for k in range(HISTORY_FEATS)]
P3 = DIM + NUM_PHASES * 4
GRAPH = P3 + 4 * HISTORY_STEPS * HISTORY_FEATS


def dimensions(mode: bool | str) -> tuple[int, int]:
    if not mode:
        return OBS_DIM, STATE_DIM
    n = {"p3": P3, "randomized": P3, "graph": GRAPH, "graph_randomized": GRAPH}.get(mode, DIM)
    return n, n * len(JUNCTIONS) + NUM_INTERNAL_LINKS


class Hold(ActuatedController):
    uses_sumo_actuated = False


class Corridor:
    def __init__(self, env):
        self.live = LivePreemptionWrapper(Hold(),env=env)
        self.live.reset()
        self.history = []
        self.flushes = self.reservations = self.contested = 0

    def plan(self, e, obs, info):
        actions = self.live.act(obs, info)
        requests = {j: [] for j in JUNCTIONS}
        for rec in self.live.scheduler.registry.records.values():
            j = rec.next_junction
            a = rec.approach
            if not j or not a or j not in JUNCTIONS:
                continue
            upstream_nbr = e._neighbors.get(j, {}).get(a)
            is_handoff = bool(upstream_nbr and upstream_nbr in rec.crossed_junctions)
            if not is_handoff and rec.eta > 15.0:
                continue
            phase = int(rec.required_phase) if rec.required_phase is not None else movement_to_phase(a, rec.movement or "through", single_approach=True)
            base_idx = OBS_DIM + SUBLANE_PER_APP * APPROACH_ORDER.index(a) + (SUBLANE_PER_APP - 2)
            if phase >= 4:
                clear = max(float(obs[j][base_idx]), float(obs[j][base_idx + 1])) * 20.0
            else:
                clear = float(obs[j][base_idx + int(phase in (2, 3))]) * 20.0
            slack = rec.eta - clear - 5
            requests[j].append(
                dict(
                    id=rec.id,
                    hop=1 if is_handoff else 0,
                    phase=phase,
                    eta=round(rec.eta, 2),
                    clear=round(clear, 2),
                    slack=round(slack, 2),
                    blocked=bool(rec.blocked),
                    rank=slack - min(15, rec.waiting_time * 0.3),
                )
            )
        self.details = {}
        for j, rs in requests.items():
            direct = j in self.live.active_junctions
            phase = actions[j] if direct else None
            x = np.zeros((NUM_PHASES, 4), np.float32)
            for r in rs:
                k = r["phase"]
                x[k] = (
                    min(1, x[k, 0] + 0.25),
                    max(x[k, 1], 1 - min(1, r["eta"] / 90)),
                    max(x[k, 2], r["clear"] / 20),
                    0.0,
                )
            if direct and phase is not None:
                x[phase, 3] = 1.0
            self.reservations += len(rs)
            self.details[j] = dict(requests=rs, forced=None, direct=direct)
            obs[j] = np.concatenate((obs[j], x.ravel()))
        if e.mode in ("graph", "graph_randomized"):
            self.history.append({j: obs[j][HISTORY_IDX] for j in JUNCTIONS})
            self.history = self.history[-HISTORY_STEPS:]
            for j in JUNCTIONS:
                seq = np.zeros((4, HISTORY_STEPS, HISTORY_FEATS), np.float32)
                for i, a in enumerate(APPROACH_ORDER):
                    n = e._neighbors[j][a]
                    if n:
                        seq[i, -len(self.history):] = [h[n] for h in self.history]
                obs[j] = np.concatenate((obs[j], seq.ravel()))
        e._last_state = np.concatenate([obs[j] for j in JUNCTIONS] + [e._last_state[-NUM_INTERNAL_LINKS:]])
        info["corridor"] = self.details
