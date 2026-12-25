"""Phase 2. Per approach: 12 footprint cells, 4 fleet fractions, 4 queue
features, then two movement-specific estimates of seconds to clear (cap 20)."""
import numpy as np
from env.config import APPROACH_ORDER, JUNCTIONS, OBS_DIM, STATE_DIM, ROOT
from env.observation import compute_vehicle_dist_and_approach

SUBLANE_PER_APP = 34
DIM = OBS_DIM + len(APPROACH_ORDER) * SUBLANE_PER_APP
GLOBAL = STATE_DIM + len(JUNCTIONS) * (DIM - OBS_DIM)
MODEL = ROOT / "checkpoints/phase2/clearance.json"
FLEET = ("two_wheeler", "auto_rickshaw", "car", "bus")


def scan(env):
    tr = env._traci.vehicle
    groups = {(j, a): [] for j in JUNCTIONS for a in APPROACH_ORDER}
    rt_vids = getattr(env, "_last_right_turn_vids", ())
    lt_vids = getattr(env, "_last_left_turn_vids", ())
    for v in env._last_vehicles:
        mapped = compute_vehicle_dist_and_approach(v, env._edge_to_approach)
        if not mapped or mapped[2] >= 150:
            continue
        j, a, d = mapped
        mid, width = env._cross_section[v.lane_id]
        x = mid + tr.getLateralLanePosition(v.vid)
        half = tr.getWidth(v.vid) / 2
        turn = "r" if v.vid in rt_vids else "l" if v.vid in lt_vids else "s"
        groups[j, a].append(
            (v, d, max(0.0, (x - half) / width), min(1.0, (x + half) / width), tr.getLength(v.vid), turn)
        )
    return groups


def features(rows):
    grid = [0.0] * 12
    turn_grid = [0.0] * 12
    fleet = [0.0] * 4
    front = bus = tail = queued = 0.0
    for v, d, l, r, length, turn in rows:
        if v.vtype in FLEET:
            fleet[FLEET.index(v.vtype)] += 1
        if v.speed < 1:
            tail = max(tail, d + length)
            queued += v.pcu
        if d < 12:
            front += int(v.vtype == "two_wheeler")
        if d < 25 and v.vtype == "bus" and v.speed < 1:
            bus += r - l
        for z, (lo, hi) in enumerate(((0, 25), (25, 75), (75, 150))):
            dy = min(hi, d + length) - max(lo, d)
            if dy > 0:
                for k in range(4):
                    occ = max(0.0, min(k + 1, r * 4) - max(k, l * 4)) * dy / (hi - lo)
                    grid[z * 4 + k] += occ
                    if z == 0:
                        t_idx = 0 if turn == "l" else 2 if turn == "r" else 1
                        turn_grid[k * 3 + t_idx] += occ
    return (
        [min(1.0, x) for x in grid]
        + [min(1.0, x) for x in turn_grid]
        + [x / max(1, len(rows)) for x in fleet]
        + [min(1.0, front / 10), min(1.0, bus), min(1.0, tail / 150), min(1.0, queued / 30)]
    )


def cohort(rows, right):
    if right:
        return {v.vid: d for v, d, _, _, _, turn in rows if turn == "r" and d < 25 and v.speed < 1}
    return {v.vid: d for v, d, _, _, _, turn in rows if turn != "r" and d < 25 and v.speed < 1}


def predictors(base, ids, right):
    return [1.0, len(ids), max(ids.values(), default=0) / 25, int(right)] + base


def augment(env, obs, state):
    groups = scan(env)
    for j in JUNCTIONS:
        extra = []
        for a in APPROACH_ORDER:
            rows = groups[j, a]
            base = features(rows)
            extra.extend(base)
            for right in (False, True):
                ids = cohort(rows, right)
                seconds = np.dot(env.clearance, predictors(base, ids, right)) if ids else 0.0
                extra.append(max(0.0, min(20.0, seconds)) / 20.0)
        obs[j] = np.concatenate((obs[j], np.asarray(extra, dtype=np.float32)))
    return obs, np.concatenate([obs[j] for j in JUNCTIONS] + [state[len(JUNCTIONS) * OBS_DIM:]])
