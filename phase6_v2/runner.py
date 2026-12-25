"""Accelerated learner. Import this module only in the parent process."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import random
import time

import torch
import numpy as np

from env.v2_network import ROOT, V2_NET_XML, V2_TLS_PHASES_JSON, V2NetworkRegistry
from env.v2_traffic_env import resolve_vtypes_profile
from .features import adjacency, FIELDS
from .pool import SimPool
from .policy import WIDTH, CooperativeMAPPO, choose, optimize
from .sim import TICKS, schedule

BASE = ROOT / "checkpoints_v2_24p"
RUN = BASE / "full_mappo"
META = BASE / "metadata.json"
VERSION = "phase6_v2_mappo_1"


def fingerprint(profile):
    _, path, _ = resolve_vtypes_profile(profile)
    files = [V2_NET_XML, V2_TLS_PHASES_JSON, path, ROOT/"scripts/make_demand_v2.py",
             ROOT/"scripts/make_demand.py",ROOT/"scripts/sumo_setup.py"]
    files += sorted((ROOT/"env").glob("v2_*.py"))
    files += sorted((ROOT/"phase6_v2").glob("*.py"))
    return {str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest() for f in files}


def contract(profile, dt, features):
    return {"version":VERSION, "schema":"obs_schema_v2", "fields":FIELDS,
            "features":features, "adjacency":adjacency(V2NetworkRegistry()), "actions":24,
            "eligible":list(range(8,24)), "profile":profile, "dt":dt,
            "hashes":fingerprint(profile)}


def atomic_save(path, contents):
    tmp = path.with_suffix(".partial")
    torch.save(contents, tmp)
    os.replace(tmp, path)


def metadata(**changes):
    previous = json.loads(META.read_text(encoding="utf-8"))
    tmp = META.with_suffix(".phase6.tmp")
    tmp.write_text(json.dumps({**previous,**changes},indent=2), encoding="utf-8")
    os.replace(tmp,META)


def record(**values):
    row = json.dumps(values, allow_nan=False)
    with (RUN/"history.jsonl").open("a",encoding="utf-8") as out:
        out.write(row+"\n")
    print(row,flush=True)


def collect(pool, model, jobs, split, cfg, device, steps=TICKS):
    """One synchronous batch. Training callers only request complete hours."""
    n = len(jobs)
    frames = pool.exchange("start", [(sc,seed,split,cfg["profile"],cfg["dt"],cfg["routes"])
                                     for sc,seed in jobs])
    hidden = torch.zeros(1,n*6,WIDTH,device=device)
    history, states, acts, logs, values, rewards, masks = [], [], [], [], [], [], []
    validation = split == "val"
    for _ in range(steps):
        cmd, log, val, after = choose(model, frames, hidden, greedy=validation)
        result = pool.exchange("step",cmd)
        if not validation:
            history.append(frames)
            states.append(hidden)
            acts.append(cmd)
            logs.append(log)
            values.append(val)
            rewards.append(np.stack([r[1] for r in result]))
            masks.append(np.stack([r[2] for r in result]))
        frames = [r[0] for r in result]
        hidden = after
    reports = pool.exchange("report",[None]*n)
    if validation:
        return reports, None
    _, _, bootstrap, _ = choose(model, frames, hidden, greedy=True)
    data = (history, states, torch.as_tensor(np.stack(acts),device=device), torch.stack(logs),
            torch.stack(values), torch.as_tensor(np.stack(rewards),device=device), bootstrap,
            torch.as_tensor(np.stack(masks),device=device))
    return reports, data


def check_reports(reports):
    problems = [r for r in reports if r["time"] != 3600 or not r["reconciled"] or r["violations"]]
    if problems:
        raise RuntimeError("Safety/accounting gate failed. Inspect history.jsonl before resuming.")


def validation_metrics(rows):
    # Equal scenario weighting. Never omit pending or unfinished ambulances.
    return {
        "min_throughput": min(x["arrived"] for x in rows),
        "min_ambulance_fraction": min(x["ambulance_arrived"]/x["ambulance_due"]
                                      if x["ambulance_due"] else 1. for x in rows),
        "max_movement_wait_s": max(x["worst_wait_s"] for x in rows),
        "max_ambulance_wait_p95_s": max((x["ambulance_wait_p95_s"] for x in rows
                                        if x["ambulance_due"]), default=None),
        "cost": sum((x.get("passenger_wait_s",0.) + 60*x.get("ambulance_stop_s",0.) +
                    x.get("ped_wait_s",0.) + x["backlog_s"] + 59*x["backlog_ems_s"]) /
                    max(1,x["arrived"]) for x in rows) / len(rows)
    }


def qualified(m, targets):
    return (m["min_throughput"] >= targets["min_throughput"] and
            m["min_ambulance_fraction"] >= targets["min_ambulance_fraction"] and
            m["max_movement_wait_s"] <= targets["max_movement_wait_s"] and
            m["max_ambulance_wait_p95_s"] is not None and
            m["max_ambulance_wait_p95_s"] <= targets["max_ambulance_wait_p95_s"] and
            m["cost"] <= targets["max_cost"])


def release(cfg, resume):
    """Reviewed, source-bound external evidence is required; no auto-approval."""
    meta = json.loads(META.read_text(encoding="utf-8"))
    if (meta.get("awaiting_phase_1_to_5_approval") is not False or
        meta.get("training_started") is not resume or
        meta.get("legacy_8p_weights_blocked") is not True or
        meta.get("pretrained_weights_loaded") is not None or
        meta.get("feature_register_count") != len(FIELDS) or
        meta.get("obs_schema_version") != "obs_schema_v2" or
        meta.get("action_ids") != list(range(24)) or meta.get("num_actions") != 24):
        raise PermissionError("Phase 6 on hold or incompatible metadata. No training started.")
    if cfg.get("owner_approved") is not True or cfg.get("status") != "PASS":
        raise PermissionError("Missing explicit owner release or audited gates")
    report = ROOT/cfg["readiness_report"]
    if not report.is_file() or not report.stat().st_size:
        raise FileNotFoundError("Readiness evidence required")
    if hashlib.sha256(report.read_bytes()).hexdigest() != cfg["report_sha256"].lower():
        raise PermissionError("Readiness report changed since review")
    if cfg["eligible"] != list(range(8,24)) or cfg["profile"] not in ("bus_only","damped_balanced","orig"):
        raise PermissionError("Unreviewed action range or physics profile")
    if cfg["hashes"] != fingerprint(cfg["profile"]):
        raise RuntimeError("Source or physics changed since approval")
    if cfg["dt"] not in (1.,.25) or type(cfg["workers"]) is not int or not 1 <= cfg["workers"] <= 16:
        raise ValueError("Unsupported dt or worker count")
    t = cfg["targets"]
    if not (t["min_throughput"] > 0 and 0 < t["min_ambulance_fraction"] <= 1
            and 0 < t["max_movement_wait_s"] < 3600 and 0 < t["max_cost"] < float("inf")
            and 0 < t["max_ambulance_wait_p95_s"] < 3600
            and 0 < cfg["hours"] < float("inf")):
        raise ValueError("Set reviewed validation and operational limits")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable, check the project virtual environment")
    if (RUN/"candidate.pt").exists():
        raise FileExistsError("A final candidate already exists")


def train(cfg, resume=False):
    from .policy import configure_precision
    configure_precision()
    release(cfg,resume)
    device = torch.device("cuda:0")
    start = time.monotonic()
    torch.manual_seed(cfg["seed"])
    random.seed(cfg["seed"])
    if not resume:
        RUN.mkdir(parents=True,exist_ok=False)
    cfg = {**cfg,"routes":str(RUN/"routes")}
    workers = cfg["workers"]
    train_jobs = schedule("train")
    validation = schedule("val")
    # One fixed validation seed per family while learning. Reserve the others.
    val_jobs = [(sc,s) for sc,s in validation if s == 10]
    if len(val_jobs) != 4 or len(train_jobs) != 110:
        raise ValueError("Unreviewed demand/split change")
    with SimPool(workers) as pool:
        first = pool.exchange("start",[(*train_jobs[0],"train",cfg["profile"],cfg["dt"],cfg["routes"])])[0]
        spec = contract(cfg["profile"],cfg["dt"],first[0].shape[1])
        model = CooperativeMAPPO(spec["features"],spec["adjacency"]).to(device)
        optimizer = torch.optim.Adam(model.parameters(),lr=3e-4,eps=1e-5)
        run = {"epochs":0,"steps":0,"updates":0,"elapsed":0.,"remaining":[],"recent":[],"best":None}
        path = RUN/"resume.pt"
        if resume:
            state = torch.load(path, map_location="cpu", weights_only=True)
            old_cfg = state["config"]
            if (state["spec"] != spec or {**old_cfg,"hours":cfg["hours"]} != cfg
                    or cfg["hours"] < old_cfg["hours"]):
                raise ValueError("Incompatible resume, refuse cross-run loads")
            model.load_state_dict(state["model"])
            optimizer.load_state_dict(state["optimizer"])
            torch.set_rng_state(state["cpu_rng"])
            torch.cuda.set_rng_state(state["cuda_rng"])
            random.setstate(state["python_rng"])
            run = state["run"]
        elapsed_before = run["elapsed"]

        def save():
            run["elapsed"] = elapsed_before + time.monotonic()-start
            atomic_save(path, {"spec":spec,"config":cfg,"model":model.state_dict(),
                        "optimizer":optimizer.state_dict(),"run":run,"cpu_rng":torch.get_rng_state(),
                        "cuda_rng":torch.cuda.get_rng_state(),"python_rng":random.getstate()})

        save()
        metadata(training_started=True, run_id=VERSION, training_status="running",
                 training_action_ids=spec["eligible"], training_action_mode="new_16p",
                 normalization="signed_log1p_presence_layernorm_popart_v2")
        while run["elapsed"] < 3600*cfg["hours"]:
            if fingerprint(cfg["profile"]) != spec["hashes"]:
                raise RuntimeError("Source or simulator drift since approval")
            if not run["remaining"]:
                run["remaining"] = random.sample(train_jobs,len(train_jobs))
            jobs = run["remaining"][:workers]
            model.train()
            reports, data = collect(pool,model,jobs,"train",cfg,device)
            record(split="train",steps_before=run["steps"],reports=reports)
            check_reports(reports)
            loss, updates = optimize(model,optimizer,data,device)
            run["updates"] += updates
            del data
            run["steps"] += TICKS*len(jobs)
            del run["remaining"][:workers]
            record(steps=run["steps"],updates=run["updates"],loss=loss,
                   elapsed_s=elapsed_before+time.monotonic()-start,
                   peak_cuda_bytes=torch.cuda.max_memory_allocated())
            if not run["remaining"]:
                run["epochs"] += 1
                model.eval()
                rows = []
                for i in range(0,len(val_jobs),workers):
                    rows.extend(collect(pool,model,val_jobs[i:i+workers],"val",cfg,device)[0])
                metrics = validation_metrics(rows)
                record(split="val",epoch=run["epochs"],metrics=metrics,reports=rows)
                check_reports(rows)
                ok = qualified(metrics,cfg["targets"])
                run["recent"] = (run["recent"]+[metrics["cost"]])[-3:] if ok else []
                if ok and (run["best"] is None or metrics["cost"] < run["best"]):
                    run["best"] = metrics["cost"]
                    atomic_save(RUN/"best.pt",{"spec":spec,"model":model.state_dict(),
                                               "validation":metrics,"steps":run["steps"]})
                window = run["recent"]
                if len(window)==3 and max(window)-min(window) <= .02*max(1.,min(window)):
                    save()
                    os.replace(RUN/"best.pt",RUN/"candidate.pt")
                    metadata(training_status="candidate_pending_independent_evaluation")
                    return
            save()
        metadata(training_status="incomplete_resource_limit")
        print("Budget reached. Incomplete. No final model released.")
