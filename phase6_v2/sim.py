"""CPU-only SUMO adapter. One libsumo instance per spawned process."""
from collections import Counter
from pathlib import Path
import traceback
import xml.etree.ElementTree as ET

import numpy as np
from env.v2_baselines import compute_authorized_emergency_requests
from env.v2_network import JUNCTION_IDS as JS
from env.v2_sensors import ZeroLeakageSensorEngine
from env.v2_traffic_env import IndianTrafficEnvV2, DECISION_INTERVAL_SEC
from env.v2_world_state import WorldStateEngineV2
from scripts.collision_harness_v2 import (
    _meshes_intersect_poses_exact,
    _sat_obb_overlap_and_gaps,
    _summarize_episodes,
    load_normalized_vehicle_meshes,
    sumo_to_three_pose,
)
from scripts.make_demand_v2 import SCENARIO_SPECS_V2, generate_route_file_v2
import libsumo
from .features import encode

_WORKER_MESHES = None


def _get_worker_meshes():
    global _WORKER_MESHES
    if _WORKER_MESHES is None:
        _WORKER_MESHES = load_normalized_vehicle_meshes()
    return _WORKER_MESHES

HORIZON = 3600
TICKS = 720
if DECISION_INTERVAL_SEC * TICKS != HORIZON:
    raise RuntimeError("Decision interval changed. Revalidate training horizon.")
SAFETY = ("sumo_lane_gap_collisions", "sumo_junction_collisions", "teleports",
          "veh_pose_jumps", "yellow_or_allred_g_violations", "ped_entered_dont_walk",
          "ped_entered_clearance", "veh_entered_occupied_crossing",
          "ped_marked_clear_while_occupied", "ped_pose_jumps")
LOAD = {"two_wheeler": 1.2, "auto_rickshaw": 2.5, "car": 2., "bus": 40.}


def schedule(split):
    if split not in ("train", "val"):
        raise ValueError("Training cannot consume held-out data")
    return [(name, seed) for name, s in SCENARIO_SPECS_V2.items() if s["split_role"] == split
            for seed in range(s["seed_range"][0], s["seed_range"][1]+1) if seed < 15]


class Observer:
    """Call once per decision, including in the live adapter."""
    def __init__(self, env):
        self.sensors = ZeroLeakageSensorEngine(env.net, seed=env.seed)
        self.world = WorldStateEngineV2(env.net, self.sensors)
        self.last = None

    def read(self, env):
        if self.last is not None and env.sim_time <= self.last:
            raise RuntimeError("Duplicate observation or missing reset")
        dt = 0. if self.last is None else env.sim_time - self.last
        self.last = env.sim_time
        readings = self.sensors.observe_all_approaches(env._latest_vehicles, env.sim_time)
        flags, _, _ = compute_authorized_emergency_requests(env, env.net, readings, priority_enabled=True)
        state = self.world.update(env, dt, preempt_flags=flags, readings=readings)
        obs, records = encode(state, readings, env.net, flags)
        mask = np.zeros((6, 24), dtype=bool)
        for k, j in enumerate(JS):
            feasible, _ = env.feasible_phases(j, preempt_urgent=flags[j], check_exit_spillback=True)
            mask[k, feasible] = True
        if mask[:, :8].any() or env.action_mode != "new_16p" or not env.protect_unsafe_legacy:
            raise RuntimeError("Unapproved action contract")
        return (obs, records, mask), flags, state


def translate(commands, mask):
    if len(commands) != len(JS):
        raise ValueError("Expected six commands")
    actions = {}
    for k, j in enumerate(JS):
        p = int(commands[k])
        if p == -1 and not mask[k].any():
            actions[j] = None
        elif 8 <= p < 24 and mask[k,p]:
            actions[j] = p
        else:
            raise ValueError(f"Illegal action {p} at {j}")
    return actions


class InstrumentedEnv(IndianTrafficEnvV2):
    def _record_collisions_and_teleports(self):
        super()._record_collisions_and_teleports()
        pending = set(libsumo.simulation.getPendingVehicles())
        self.boundary_seconds += self.dt*len(pending)
        for vid in pending & self.ems_ids:
            self.held_ems[vid] += self.dt
            self.boundary_ems_seconds += self.dt
        for target, ids in ((self.departed, libsumo.simulation.getDepartedIDList()),
                            (self.arrived, libsumo.simulation.getArrivedIDList())):
            if target.intersection(ids):
                raise RuntimeError("Duplicate departure/arrival")
            target.update(ids)


class Episode:
    def __init__(self, scenario, seed, split, profile, dt, route_dir, worker_id=0):
        if (scenario, seed) not in schedule(split):
            raise ValueError(f"Invalid {split} scenario/seed {scenario}, {seed}")
        name = f"w{int(worker_id)}_{scenario}_s{seed}_3600s.rou.xml"
        # Recreate deterministic demand from the signed generator, never a stale shared cache.
        route = generate_route_file_v2(scenario, seed, HORIZON, Path(route_dir)/name)
        self.due = {v.attrib["id"]: (float(v.attrib["depart"]),v.attrib["type"])
                    for v in ET.parse(route).getroot().findall("vehicle")}
        self.ems = {i for i, (_, kind) in self.due.items() if kind == "ambulance"}
        self.env = e = InstrumentedEnv(route, action_mode="new_16p", dt=dt, seed=seed,
                                       scenario=scenario, enable_pedestrians=True, blue_light_mode=False,
                                       vtypes_profile=profile, protect_unsafe_legacy=True)
        e.departed, e.arrived = set(), set()
        e.ems_ids, e.held_ems = self.ems, Counter()
        e.boundary_seconds = e.boundary_ems_seconds = 0.
        e.reset(seed=seed)
        self.observer = Observer(e)
        self.owner = {edge:k for k,j in enumerate(JS) for edge in e.net.incoming_edges[j].values()}
        self.stats = Counter()
        self.waits = Counter()
        self.pax_weights = {}
        self.exposure = Counter()
        self.obb_hits = []
        self.glb_hits = []
        self.pair_cache = {}
        self.meshes = _get_worker_meshes()
        self.tick = 0
        self.read()

    def read(self):
        self.frame, self.flags, self.state = self.observer.read(self.env)

    def advance(self, commands):
        e = self.env
        actions = translate(commands, self.frame[-1])
        before = self.frame[-1].sum(axis=1) > 1
        self.stats["priority_requests"] += sum(self.flags.values())
        e._substep_history.clear()
        prev_backlog, prev_ems = e.boundary_seconds, e.boundary_ems_seconds
        e.step(actions, preempt_flags=self.flags, duration_sec=DECISION_INTERVAL_SEC,
               record_substeps=True)
        self.tick += 1
        if len(e._substep_history) != round(DECISION_INTERVAL_SEC/e.dt):
            raise RuntimeError("Missing simulation substeps")
        # Credit decisions accepted by the simulator, never a replacement or forced hold.
        for i,j in enumerate(JS):
            rt = e._signals[j]
            target = rt.target_after_transition
            accepted = target if target is not None else rt.current_phase
            before[i] &= actions[j] == accepted and rt.stage != "ALL_RED_NO_FEASIBLE"
        local = np.zeros(6, np.float32)
        for h in e._substep_history:
            for j, sig in h["signals"].items():
                if sig["stage"] == "GREEN":
                    if sig["phase"] not in range(8,24):
                        raise RuntimeError(f"Unauthorized green {j} {sig}")
                    self.exposure[sig["phase"]] += 1
            vehs_h = h["vehicles"]
            if len(vehs_h) >= 2:
                poses = [(v, sumo_to_three_pose(v)) for v in vehs_h]
                xs = np.array([p["x3"] for _, p in poses], dtype=np.float64)
                zs = np.array([p["z3"] for _, p in poses], dtype=np.float64)
                ws = np.array([p["width"] for _, p in poses], dtype=np.float64)
                ls = np.array([p["length"] for _, p in poses], dtype=np.float64)
                rs = np.array([p["rot_y"] for _, p in poses], dtype=np.float64)
                hxs = 0.5 * (ws * np.abs(np.cos(rs)) + ls * np.abs(np.sin(rs))) + 0.05
                hzs = 0.5 * (ws * np.abs(np.sin(rs)) + ls * np.abs(np.cos(rs))) + 0.05
                iu, ju = np.where(
                    (np.abs(xs[:, None] - xs[None, :]) <= (hxs[:, None] + hxs[None, :]))
                    & (np.abs(zs[:, None] - zs[None, :]) <= (hzs[:, None] + hzs[None, :]))
                    & (np.arange(len(poses))[:, None] < np.arange(len(poses))[None, :])
                )
                for ii, jj in zip(iu.tolist(), ju.tolist()):
                    va, pa = poses[ii]
                    vb, pb = poses[jj]
                    ida, idb = sorted((str(va["id"]), str(vb["id"])))
                    if str(va["id"]) != ida:
                        va, pa, vb, pb = vb, pb, va, pa
                    sig_p = (
                        round(float(va["x"]), 4), round(float(va["y"]), 4), round(float(va["angle"]), 3),
                        round(float(vb["x"]), 4), round(float(vb["y"]), 4), round(float(vb["angle"]), 3),
                    )
                    c_hit = self.pair_cache.get((ida, idb))
                    if c_hit is not None and c_hit[0] == sig_p:
                        _, ov, pen, gh = c_hit
                    else:
                        ov, pen, _, _ = _sat_obb_overlap_and_gaps(pa, pb)
                        gh = (
                            _meshes_intersect_poses_exact(self.meshes[pa["model_key"]], pa, self.meshes[pb["model_key"]], pb)
                            if ov else False
                        )
                        self.pair_cache[(ida, idb)] = (sig_p, ov, pen, gh)
                    if ov:
                        rec_p = {"t": h["t"], "veh_a": ida, "veh_b": idb, "penetration_m": round(pen, 4)}
                        self.obb_hits.append(rec_p)
                        if gh:
                            self.glb_hits.append(rec_p)
            for v in vehs_h:
                vid = v["id"]
                if v["type"] != "ambulance":
                    self.pax_weights.setdefault(vid, LOAD.get(v["type"], 1.5))
                if v["speed"] >= .8:
                    continue
                self.waits[vid] += e.dt
                amb = v["type"] == "ambulance"
                weight = 60. if amb else LOAD.get(v["type"], 1.5)
                self.stats["ambulance_stop_s" if amb else "passenger_wait_s"] += (1 if amb else weight)*e.dt
                k = self.owner.get(v["road_id"])
                if k is None:
                    local += weight*e.dt/6
                else:
                    local[k] += weight*e.dt
        self.stats["backlog_s"] = e.boundary_seconds
        self.stats["backlog_ems_s"] = e.boundary_ems_seconds
        self.read()
        for i,j in enumerate(JS):
            node = self.state["junctions"][j]
            ped = sum(x["waiting_count"] for x in node["S03_pedestrians"].values())
            oldest = max(m["S04_unserved"]["oldest_wait_s"] for m in node["movements"].values())
            self.stats["ped_wait_s"] += ped*DECISION_INTERVAL_SEC
            self.stats["worst_wait_s"] = max(self.stats["worst_wait_s"], oldest)
            local[i] += DECISION_INTERVAL_SEC*(ped + min(60., oldest/30.))
        arrivals = sum(h["arrived"] for h in e._substep_history)
        backlog_cost = e.boundary_seconds - prev_backlog + 59*(e.boundary_ems_seconds-prev_ems)
        reward = (.5*arrivals - .5*local - .5*local.mean() - backlog_cost/6.) / 100.
        if not np.isfinite(reward).all():
            raise FloatingPointError("Invalid reward")
        return self.frame, reward, before

    def report(self):
        e = self.env
        active = {v["id"] for v in e._latest_vehicles}
        safety = e.snapshot()["safety"]
        due = {i for i,(t,_) in self.due.items() if t < e.sim_time}
        matched = (not (active & e.arrived) and (active | e.arrived) == e.departed
                   and e.departed <= set(self.due))
        delays = [self.waits[i] + e.held_ems[i] for i in self.ems & due]
        residual_queue = sum(1 for v in e._latest_vehicles if float(v["speed"]) < 0.8)
        pax_waits = [(self.waits[vid], w) for vid, w in self.pax_weights.items()]
        total_pw = sum(w for _, w in pax_waits)
        pax_mean_wait = round(sum(wt * w for wt, w in pax_waits) / max(1e-6, total_pw), 2) if pax_waits else 0.0
        rec_durs = []
        for jid in JS:
            for cor in self.state["junctions"][jid]["corridor"].values():
                rec_durs.extend(cor["C11_deferred_priority"].get("recovery_durations_s", []))
        obb_eps, obb_dur = _summarize_episodes(self.obb_hits, "veh_a", "veh_b", e.dt)
        glb_eps, glb_dur = _summarize_episodes(self.glb_hits, "veh_a", "veh_b", e.dt)
        ped_viols = (
            int(safety["ped_entered_dont_walk"])
            + int(safety["ped_entered_clearance"])
            + int(safety["veh_entered_occupied_crossing"])
            + int(safety["ped_marked_clear_while_occupied"])
            + int(safety["ped_pose_jumps"])
        )
        return dict(
            scenario=e.scenario, seed=e.seed, time=e.sim_time, admitted=len(e.departed),
            active=len(active), arrived=len(e.arrived), pending=len(due-e.departed),
            residual_queue_veh=residual_queue,
            passenger_mean_wait_s=pax_mean_wait,
            ambulance_due=len(self.ems & due), ambulance_arrived=len(self.ems & e.arrived),
            ambulance_unfinished=len((self.ems & due)-e.arrived),
            ambulance_wait_median_s=float(np.percentile(delays, 50)) if delays else 0.0,
            ambulance_wait_p95_s=float(np.percentile(delays, 95)) if delays else 0.0,
            ambulance_wait_max_s=float(max(delays)) if delays else 0.0,
            pedestrians_spawned=int(safety["total_peds_spawned"]),
            pedestrians_completed=int(safety["total_ped_crossings_completed"]),
            recovery_time_p90_s=float(np.percentile(rec_durs, 90)) if rec_durs else 0.0,
            recovery_time_max_s=float(max(rec_durs)) if rec_durs else 0.0,
            obb_overlap_episodes=obb_eps, obb_penetration_dur_s=obb_dur,
            glb_mesh_episodes=glb_eps, glb_penetration_dur_s=glb_dur,
            sumo_lane_gap_collisions=int(safety["sumo_lane_gap_collisions"]),
            sumo_junction_collisions=int(safety["sumo_junction_collisions"]),
            ped_violations=ped_viols,
            teleports=int(safety["teleports"]),
            veh_pose_jumps=int(safety["veh_pose_jumps"]),
            reconciled=matched, violations={k: safety[k] for k in SAFETY if safety[k]},
            exposure=dict(self.exposure), **self.stats,
        )


def worker(pipe, wid=0):
    ep = None
    try:
        while True:
            tag, args = pipe.recv()
            if tag == "close":
                return
            if tag == "start":
                if ep is not None:
                    ep.env.close()
                ep = Episode(*args, worker_id=wid)
                result = ep.frame
            elif tag == "step":
                result = ep.advance(args)
            elif tag == "report":
                result = ep.report()
            else:
                raise ValueError(tag)
            pipe.send((True, result))
    except (EOFError, BrokenPipeError):
        pass
    except Exception:
        pipe.send((False, traceback.format_exc()))
    finally:
        if ep is not None:
            ep.env.close()
        pipe.close()
