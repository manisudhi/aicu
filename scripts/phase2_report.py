"""Pair Phase 2 episodes against frozen Phase 1 rows and validate provenance."""
import csv
import json
import numpy as np
import torch

from scripts.phase1 import SUITES, OUT as OLD
from scripts.phase2 import NAMES, POLICIES
from scripts.train_phase2 import CKPT, OUT
from scripts.evaluate_v2 import ROOT, _file_sha256
from scripts.phase1_report import EVENTS

METRICS = ("passenger_stopped_s","avg_passenger_wait","ambulance_delay",
           "ambulance_stopped_s","corridor_time","throughput","max_ambulance_delay")


def load(folder):
    with (folder/"runs.csv").open() as fp:
        rows = list(csv.DictReader(fp))
    data = {(r["split"],r["scenario"],int(r["seed"]),r["controller"].removeprefix("p2_")):r for r in rows}
    if len(data)!=len(rows) or len({r["eval_id"] for r in rows})!=1:
        raise ValueError("Duplicate or mixed evaluation")
    return data


def report():
    manifest = (OLD/"report.md").read_text(encoding="utf-8")
    for file in (OLD/"runs.csv", ROOT/"sumo_net/grid_2x3.net.xml", ROOT/"backend/preemption.py",
                 ROOT/"baselines/emergency.py", ROOT/"env/metrics.py"):
        if _file_sha256(file) not in manifest:
            raise ValueError(f"Phase 1 dependency changed: {file}")
    old, new = load(OLD), load(OUT)
    expected = {(split,s,sd,c) for split,scs,seeds,h in SUITES for s in scs for sd in seeds for c in NAMES}
    if set(new)!=expected or not expected.issubset(old):
        raise ValueError("Incomplete benchmark")
    models = {a:CKPT/f"{a}_best.pt" for a in POLICIES}
    hashes = {a:_file_sha256(p) for a,p in models.items()}
    for key,r in new.items():
        for col in ("duration_sec","demand_sha256","ambulances","network_id","sumo_version"):
            if r[col]!=old[key][col]:
                raise ValueError((key,col))
        if r["checkpoint_id"]!=hashes[key[-1].removesuffix("_live")]:
            raise ValueError("Checkpoint changed")
    model = json.loads((CKPT/"clearance.json").read_text())
    lines = ["# Phase 2 compared with Phase 1", "",
             "360 matched SUMO runs. Each cell shows Phase 1 → Phase 2. Lower times are better. Wait measures time below 0.1 m/s plus pending time. Delay measures fractional speed loss plus pending time. Means weight episodes equally. Completion is pooled. Timeouts are maximum-hold releases.",
             "", "The original 107 inputs are augmented with four approach blocks of 22 values. Each block contains 12 lateral footprint cells, four fleet fractions, near-line motorcycle count, stopped bus width load, slow queue tail, queued PCUs and two clearance predictions. Global state has 1,184 values.",
             "", "The ridge model predicts time for the current slow cohort within 25 m to leave the incoming approach, separately for through/left and right turns. Labels come from 20-second green holds and are capped at 20 seconds. Newly arriving vehicles are excluded.",
             "", f"Fitted on {model['train']} cohorts from seeds 0–3. On {model['validation']} cohorts from validation seeds 4–5 the mean absolute error was {model['mae']:.3f} s vs {model['queue_only_mae']:.3f} s for count, tail distance and movement alone. P95 absolute error was {model['p95_abs_error']:.2f} s.",
             "", "All policies started fresh at seed 0. The README training budget, actions, rewards, curriculum and passenger-delay checkpoint criterion were retained. Validation chose these checkpoints before evaluation.", ""]
    for a,p in models.items():
        ck = torch.load(p,map_location="cpu",weights_only=True)
        lines.append(f"- {a} selected step {ck['env_steps']} of 26880, validation passenger delay {ck['val_pax_wait']:.2f} s")
    lines += ["", "Intervals in paired.csv are 95% bootstrap percentiles for Phase 2 minus Phase 1, resampling matched seeds within each scenario 10,000 times. They omit training variation. The five peak seeds were already used in Phase 1. Standard and peak trips are censored at 1800 s. Multi-ambulance runs allow 300 s clearance after 300 s demand.", ""]
    stats = []
    rng = np.random.default_rng(42)
    for split,scs,seeds,h in SUITES:
        lines += [f"## {split} · {len(scs)*len(seeds)} cases", "",
                  "| Policy | Priority | Passenger wait (s) | Passenger delay (s) | Ambulance delay (s) | Amb arrivals | Timeouts |",
                  "|---|---|---:|---:|---:|---:|---:|"]
        indices = rng.integers(len(seeds),size=(10000,len(scs),len(seeds)))
        for name in NAMES:
            keys = [(split,s,sd,name) for s in scs for sd in seeds]
            def pair(m):
                return np.array([[float(d[k][m]) for k in keys] for d in (old,new)])
            cells = []
            for m in METRICS:
                x,y = pair(m)
                diff = y-x
                boot = diff.reshape(len(scs),-1)[np.arange(len(scs))[:,None],indices].mean(axis=(1,2))
                lo,hi = np.percentile(boot,[2.5,97.5])
                cells.append(f"{x.mean():.2f} → {y.mean():.2f}")
                stats.append(dict(suite=split,controller=name,metric=m,phase1=x.mean(),phase2=y.mean(),
                                  delta=diff.mean(),low=lo,high=hi,lower=int(sum(diff<0)),pairs=len(diff)))
            arr = pair("amb_arrived").sum(axis=1).astype(int)
            timeout = pair("preemption_timeout_events").sum(axis=1).astype(int)
            total = int(pair("ambulances")[1].sum())
            lines.append(f"| {name.removesuffix('_live')} | {'on' if name.endswith('_live') else 'off'} | "
                         + " | ".join(cells[:3]) + f" | {arr[0]} → {arr[1]} of {total} | {timeout[0]} → {timeout[1]} |")
        lines.append("")
    lines += ["## Events across matched policies", ""]
    for m in EVENTS:
        counts = [sum(int(d[k][m]) for k in new) for d in (old,new)]
        lines.append(f"- {m} {counts[0]} → {counts[1]}")
    lines += ["", "## SHA-256 at report generation", ""]
    for p in [*models.values(),CKPT/"clearance.json",OLD/"runs.csv",OUT/"runs.csv",ROOT/"sumo_net/grid_2x3.net.xml"]:
        lines.append(f"- {p.relative_to(ROOT).as_posix()} {_file_sha256(p)}")
    with (OUT/"paired.csv").open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(stats[0]))
        writer.writeheader()
        writer.writerows(stats)
    (OUT/"report.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


if __name__ == "__main__":
    report()
