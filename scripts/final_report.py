"""Audited paired results, keeping stress and previously unseen demands separate."""
import csv
import statistics as st
from collections import defaultdict
from scripts.final_suite import ROOT,P3,P4
from scripts.evaluate_v2 import _file_sha256
from scripts.phase1_report import EVENTS

out = ROOT/"results/final"
groups = defaultdict(lambda:defaultdict(list))
routes = {}
seen = set()
for file,n in (("../phase1/runs",720),("../phase2/runs",360),("phase3",180),("ablation",180),
               ("phase4",60),("stress",160),("unseen",200),("randomized",100)):
    with (out/(file+".csv")).open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows)==n and len({r["eval_id"] for r in rows})==1
    for r in rows:
        name = r["controller"]
        if file.startswith("..") and name not in ("fixed","actuated","maxpressure_live") and not name.endswith("_live"):
            continue
        group = file if file in ("stress","unseen") else r["split"]
        if file=="randomized" and int(r["seed"])>=400:
            group = "unseen"
        key = group,r["scenario"],r["seed"]
        digest = (r["demand_sha256"],r["duration_sec"],r["ambulances"],r["sumo_version"])
        assert routes.setdefault(key,digest)==digest
        assert (key,name) not in seen
        seen.add((key,name))
        if name.startswith(("p3_","p4_","p5_")):
            path = ROOT/f"checkpoints/phase{name[1]}"/(name[3:].removesuffix("_advisory")+"_best.pt")
            assert _file_sha256(path)==r["checkpoint_id"]
        groups[group][name].append(r)
        if group in ("stress","unseen"):
            groups[group+" / "+r["scenario"]][name].append(r)
lines = ["# AICUXORA · corridor benchmark","",
         "All times in seconds. Equal weight per episode. Arrivals and release counts are pooled. Wait includes stopped time below 0.1 m/s and insertion backlog. Delay is fractional speed loss. Trips unfinished at cutoff contribute observed time only.",
         "", "Plain learned names with _live are Phase 1. p2 uses sublane forecasting. p3 adds reservations and trains with the priority scheduler. Advisory uses the same Phase 3 weights and forecasts without forced downstream pre-clearing. p4 adds graph attention over three samples of upstream history. p5 is a follow-up IPPO trained with randomized demand and vehicle dynamics after the first results were inspected. The same evaluation demand was reused. Fixed and actuated run without priority.",
         "", "Demand, horizons, ambulance counts and simulator version match across controllers per case. Standard and peak use 1800 s. Multi-ambulance uses 300 s plus 300 s clearance. Stress seeds 300–304 and unseen seeds 400–404 use 600 s plus 300 s clearance. Each policy was trained once with seed 0. These results do not estimate training variability.",""]
for group in ["test","peak_test","multi_amb","stress","unseen"]+sorted(k for k in groups if "/" in k):
    data=groups[group]
    counts = {len(r) for r in data.values()}
    assert len(counts)==1
    lines += [f"## {group} · {counts.pop()} matched cases","",
              "| Controller | Wait | Passenger delay | Ambulance delay | Amb trip | Arrived | Hold releases | Pre-clear steps |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name,runs in sorted(data.items()):
        def total(k):
            return sum(int(r.get(k,0)) for r in runs)
        vals = " | ".join(f"{st.mean(float(r[k]) for r in runs):.2f}" for k in
                          ("passenger_stopped_s","avg_passenger_wait","ambulance_delay","corridor_time"))
        lines.append(f"| {name} | {vals} | {total('amb_arrived')}/{total('ambulances')} | {total('preemption_timeout_events')} | {total('preclear_steps')} |")
    lines.append("")
lines += ["## Event counts across the 880 new runs",""]
new = [r for g in ("test","peak_test","multi_amb","stress","unseen") for name,rs in groups[g].items()
       if name.startswith(("p3_","p4_","p5_")) or g in ("stress","unseen") for r in rs]
assert len(new)==880
for k in (*EVENTS,"preclear_steps","contested_steps"):
    lines.append(f"- {k} {sum(int(r[k]) for r in new)}")
(out/"report.md").write_text("\n".join(lines)+"\n",encoding="utf8")

# Paired episode differences, stratified by scenario. Preserve both arms.
import numpy as np
rng=np.random.default_rng(501)
comparisons=[]
for group in ("test","multi_amb","peak_test","stress","unseen"):
    data=groups[group]
    arms=[(n,baseline) for n in P3 for baseline in
          (n[3:]+"_live","p2_"+n[3:]+"_live",n+"_advisory","fixed","actuated")]
    arms.extend([("p4_mappo","p3_mappo"),("p5_ippo","p3_ippo")])
    for a,b in arms:
        if a not in data or b not in data:
            continue
        def indexed(name):
            return {(r["scenario"],r["seed"]):r for r in data[name]}
        left,right=indexed(a),indexed(b)
        assert set(left)==set(right)
        for m in ("passenger_stopped_s","avg_passenger_wait","ambulance_delay"):
            delta=defaultdict(list)
            for k in sorted(left):
                delta[k[0]].append(float(left[k][m])-float(right[k][m]))
            arrays=np.array(list(delta.values()))
            ns,n=arrays.shape
            idx=rng.integers(n,size=(10000,ns,n))
            bootstrap=arrays[np.arange(ns)[:,None],idx].mean(axis=(1,2))
            low,high=np.percentile(bootstrap,[2.5,97.5])
            comparisons.append(dict(suite=group,policy=a,reference=b,metric=m,delta=arrays.mean(),
                                    low=low,high=high,lower_cases=int((arrays<0).sum()),cases=arrays.size))
with (out/"paired.csv").open("w",newline="") as f:
    w=csv.DictWriter(f,fieldnames=list(comparisons[0]))
    w.writeheader()
    w.writerows(comparisons)
