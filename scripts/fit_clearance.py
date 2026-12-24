"""Fit capped stop-line clearance time on measured green-start cohorts."""
import json
import multiprocessing as mp
import numpy as np
from env.traffic_env import TrafficEnv
from env.config import JUNCTIONS, SCENARIOS
from env.sublane import MODEL, scan, features, predictors, cohort


def prune_active_by_approach(
    active: dict,
    incoming_by_app: dict[tuple[str, str], set[str]],
    sim_time: float,
    data: list,
) -> None:
    """Terminate per-approach cohorts once their vehicles clear that approach or hit the 20 s cap."""
    for key, (ids, x, start) in list(active.items()):
        ids.intersection_update(incoming_by_app.get(key, set()))
        if not ids or sim_time - start >= 20:
            data.append((x, sim_time - start))
            del active[key]


def collect(task):
    scenario, seed = task
    env = TrafficEnv(scenario=scenario,seed=seed,horizon=900)
    data = []
    active = {}
    def tick(e):
        incoming_by_app: dict[tuple[str, str], set[str]] = {}
        for v in e._last_vehicles:
            app = e._edge_to_approach.get(v.edge_id)
            if app is not None:
                incoming_by_app.setdefault((app[0], app[1]), set()).add(v.vid)
        prune_active_by_approach(active, incoming_by_app, e._sim_time, data)
    try:
        env.reset()
        env.set_tick_callback(tick)
        for i in range(36):
            for _ in range(4):
                env.step(dict(env._current_phase))
            env.step({j:(env._current_phase[j]+1)%4 for j in JUNCTIONS})
            for (j,a),rows in scan(env).items():
                phase = env._current_phase[j]
                if phase%2 != int(a in ("N","S")):
                    continue
                ids = cohort(rows,phase>=2)
                if ids:
                    active[j,a] = (set(ids),predictors(features(rows),ids,phase>=2),env._sim_time)
    finally:
        env.close()
    return data


if __name__ == "__main__":
    tasks = [(sc,sd) for sd in range(6) for sc in SCENARIOS]
    with mp.get_context("spawn").Pool(4) as pool:
        results = pool.map(collect,tasks)
    def arrays(valid):
        x,y = zip(*(pair for (_,sd),samples in zip(tasks,results) if (sd>=4)==valid for pair in samples))
        return np.array(x),np.array(y)
    x,y = arrays(False)
    a,b = arrays(True)
    reg = np.eye(x.shape[1]) * 0.5
    reg[0,0] = 0
    weights = np.linalg.solve(x.T@x+reg,x.T@y)
    errors = np.abs(np.clip(a@weights,0,20)-b)
    obj = dict(weights=weights.tolist(),train=len(y),validation=len(b),mae=errors.mean(),
               median_baseline_mae=np.abs(b-np.median(y)).mean(),capped_fraction=np.mean(b>=20))
    # A stronger reference uses only queue count, tail distance and movement.
    simple = np.linalg.solve(x[:,:4].T@x[:,:4]+reg[:4,:4],x[:,:4].T@y)
    obj["queue_only_mae"] = np.abs(np.clip(a[:,:4]@simple,0,20)-b).mean()
    obj["p95_abs_error"] = np.percentile(errors,95)
    print(obj)
    MODEL.parent.mkdir(exist_ok=True,parents=True)
    if MODEL.exists() and json.loads(MODEL.read_text())["weights"] != obj["weights"]:
        raise ValueError("Existing predictor differs. Use a new experiment directory.")
    MODEL.write_text(json.dumps(obj,indent=2))
