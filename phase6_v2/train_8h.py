"""Single Authorized 8-Hour Phase 6 Cooperative MARL Trainer (RTX 4070 + 16 CPU SUMO Workers).

Stores ALL checkpoints strictly outside the Git repository at:
  E:\\Smart_Traffic_india_phase6_checkpoints\\run_phase6_8h\\
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import random
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
import torch

from env.v2_network import JUNCTION_IDS, ROOT, V2_NET_XML, V2_TLS_PHASES_JSON, V2NetworkRegistry
from env.v2_traffic_env import resolve_vtypes_profile
from .features import FIELDS, adjacency, ambulance_dim
from .policy import CooperativeMAPPO, WIDTH, choose, configure_precision, optimize
from .pool import SimPool
from .sim import HORIZON, TICKS, schedule

OUT_DIR = Path(r"E:\Smart_Traffic_india_phase6_checkpoints\run_phase6_8h")
HOURLY_DIR = OUT_DIR / "hourly"
ROUTES_DIR = OUT_DIR / "routes"
LATEST_CKPT = OUT_DIR / "latest_resume.pt"
BEST_VAL_CKPT = OUT_DIR / "best_validation.pt"
HISTORY_FILE = OUT_DIR / "history.jsonl"
MANIFEST_FILE = OUT_DIR / "run_manifest.json"
HASHES_FILE = OUT_DIR / "checkpoint_hashes.json"
META_FILE = ROOT / "checkpoints_v2_24p" / "metadata.json"
READINESS_FILE = ROOT / "PRETRAIN_READINESS.md"

MAX_DURATION_SEC = 8.0 * 3600.0
VAL_SEEDS = (10, 11, 12, 13)  # Strictly inside approved val seeds 10..14; 15..24 untouched

# Validation convergence criteria (must pass ALL for 3 consecutive epochs with <=2% cost spread)
VALIDATION_TARGETS = {
    "min_throughput": 650,
    "min_ambulance_fraction": 0.30,
    "max_movement_wait_s": 2400.0,
    "max_ambulance_wait_p95_s": 2200.0,
    "max_cost": 3500.0,
    "require_zero_safety_violations": True,
}


class _MEMSTATUSEX(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_ulong),
        ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


def _system_ram_gb() -> tuple[float, float]:
    st = _MEMSTATUSEX()
    st.dwLength = ctypes.sizeof(_MEMSTATUSEX)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st))
    return round(st.ullTotalPhys / (1024.0 ** 3), 2), round(st.ullAvailPhys / (1024.0 ** 3), 2)


def _gpu_telemetry() -> dict[str, Any]:
    alloc_mb = round(torch.cuda.memory_allocated(0) / (1024.0 ** 2), 1)
    peak_mb = round(torch.cuda.max_memory_allocated(0) / (1024.0 ** 2), 1)
    reserved_mb = round(torch.cuda.memory_reserved(0) / (1024.0 ** 2), 1)
    util_pct = -1.0
    nv_mem_used_mb = -1.0
    nv_mem_tot_mb = -1.0
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip().splitlines()[0]
        parts = [float(x.strip()) for x in out.split(",")]
        util_pct, nv_mem_used_mb, nv_mem_tot_mb = parts[0], parts[1], parts[2]
    except Exception:
        pass
    return {
        "gpu_util_pct": util_pct,
        "nvidia_mem_used_mb": nv_mem_used_mb,
        "nvidia_mem_total_mb": nv_mem_tot_mb,
        "torch_alloc_mb": alloc_mb,
        "torch_peak_mb": peak_mb,
        "torch_reserved_mb": reserved_mb,
    }


def _git_head() -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()


def _source_and_physics_hashes(profile: str = "damped_balanced") -> tuple[dict[str, str], str]:
    _, phys_path, phys_sha = resolve_vtypes_profile(profile)
    files = [
        V2_NET_XML,
        V2_TLS_PHASES_JSON,
        phys_path,
        ROOT / "scripts" / "make_demand_v2.py",
        ROOT / "scripts" / "sumo_setup.py",
    ]
    files += sorted((ROOT / "env").glob("v2_*.py"))
    files += sorted((ROOT / "phase6_v2").glob("*.py"))
    src_hashes = {
        str(f.relative_to(ROOT)).replace("\\", "/"): hashlib.sha256(f.read_bytes()).hexdigest()
        for f in files
    }
    return src_hashes, phys_sha.lower()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def _atomic_json_write(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".partial")
    data = json.dumps(obj, indent=2, allow_nan=False)
    with tmp.open("w", encoding="utf-8") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _pack_python_rng() -> dict[str, Any]:
    ver, state_tup, gauss_next = random.getstate()
    return {"version": int(ver), "state": list(state_tup), "gauss": gauss_next}


def _restore_python_rng(d: dict[str, Any]) -> None:
    random.setstate((int(d["version"]), tuple(int(x) for x in d["state"]), d["gauss"]))


def _pack_numpy_rng() -> dict[str, Any]:
    bit_gen, keys, pos, has_gauss, cached_gauss = np.random.get_state()
    return {
        "bit_generator": str(bit_gen),
        "keys": [int(x) for x in keys.tolist()],
        "pos": int(pos),
        "has_gauss": int(has_gauss),
        "cached_gaussian": float(cached_gauss),
    }


def _restore_numpy_rng(d: dict[str, Any]) -> None:
    arr = np.array(d["keys"], dtype=np.uint32)
    np.random.set_state((d["bit_generator"], arr, int(d["pos"]), int(d["has_gauss"]), float(d["cached_gaussian"])))


def _update_metadata_file(**changes: Any) -> None:
    prev = json.loads(META_FILE.read_text(encoding="utf-8"))
    _atomic_json_write(META_FILE, {**prev, **changes})


def _append_history(row: dict[str, Any]) -> None:
    HISTORY_FILE.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(row, allow_nan=False)
    with HISTORY_FILE.open("a", encoding="utf-8") as f:
        f.write(line + "\n")
        f.flush()


def _verify_checkpoint_payload(
    tmp_path: Path,
    expected_spec: dict[str, Any],
    expected_cfg: dict[str, Any],
    expected_src_hashes: dict[str, str],
    expected_phys_hash: str,
    expected_git_commit: str,
    expected_run_id: str,
    expected_decisions: int,
    expected_updates: int,
    expected_epochs: int,
    expected_mu: torch.Tensor,
    expected_sigma: torch.Tensor,
    expected_count: torch.Tensor,
) -> dict[str, Any]:
    """Reload checkpoint into fresh memory objects & verify EVERY required invariant."""
    loaded = torch.load(tmp_path, map_location="cpu", weights_only=True)

    v_model = CooperativeMAPPO(expected_spec["features"], expected_spec["adjacency"]).cpu()
    v_model.load_state_dict(loaded["model"], strict=True)
    v_opt = torch.optim.Adam(v_model.parameters(), lr=expected_cfg["lr"], eps=1e-5)
    v_opt.load_state_dict(loaded["optimizer"])

    # Verify PopArt & normalization match live state
    pop = loaded["popart"]
    assert torch.allclose(pop["mu"].cpu(), expected_mu.cpu(), atol=0.0, rtol=0.0)
    assert torch.allclose(pop["sigma"].cpu(), expected_sigma.cpu(), atol=0.0, rtol=0.0)
    assert torch.equal(pop["count"].cpu(), expected_count.cpu())
    assert loaded["normalization"]["schema"] == "obs_schema_v2"
    assert int(loaded["normalization"]["feature_families"]) == 40
    assert int(loaded["recurrent"]["width"]) == WIDTH

    # Verify all 4 RNG states present & structured properly
    assert isinstance(loaded["python_rng"]["state"], list) and len(loaded["python_rng"]["state"]) == 625
    assert isinstance(loaded["numpy_rng"]["keys"], list) and len(loaded["numpy_rng"]["keys"]) == 624
    assert isinstance(loaded["torch_cpu_rng"], torch.Tensor) and loaded["torch_cpu_rng"].numel() > 0
    assert isinstance(loaded["torch_cuda_rng"], list) and len(loaded["torch_cuda_rng"]) >= 1

    # Verify counts & provenance hashes
    assert int(loaded["decision_count"]) == int(expected_decisions)
    assert int(loaded["optimizer_update_count"]) == int(expected_updates)
    assert int(loaded["epoch_count"]) == int(expected_epochs)
    assert loaded["training_config"] == expected_cfg
    assert loaded["source_hashes"] == expected_src_hashes
    assert loaded["physics_profile_hash"] == expected_phys_hash
    assert loaded["git_commit_id"] == expected_git_commit
    assert loaded["run_id"] == expected_run_id

    return {
        "verified": True,
        "model_tensors": len(loaded["model"]),
        "optimizer_param_groups": len(loaded["optimizer"]["param_groups"]),
        "decision_count": int(loaded["decision_count"]),
        "optimizer_update_count": int(loaded["optimizer_update_count"]),
        "epoch_count": int(loaded["epoch_count"]),
    }


def _atomic_save_verified(
    dst_path: Path,
    payload: dict[str, Any],
    manifest: dict[str, Any],
    hashes_map: dict[str, Any],
    live_model: CooperativeMAPPO,
) -> tuple[str, dict[str, Any]]:
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst_path.with_name(dst_path.name + ".partial")
    with tmp.open("wb") as f:
        torch.save(payload, f)
        f.flush()
        os.fsync(f.fileno())
    sha = _sha256_file(tmp)
    ver = _verify_checkpoint_payload(
        tmp_path=tmp,
        expected_spec=payload["spec"],
        expected_cfg=payload["training_config"],
        expected_src_hashes=payload["source_hashes"],
        expected_phys_hash=payload["physics_profile_hash"],
        expected_git_commit=payload["git_commit_id"],
        expected_run_id=payload["run_id"],
        expected_decisions=payload["decision_count"],
        expected_updates=payload["optimizer_update_count"],
        expected_epochs=payload["epoch_count"],
        expected_mu=live_model.mu,
        expected_sigma=live_model.sigma,
        expected_count=live_model.count,
    )
    os.replace(tmp, dst_path)
    rel_key = str(dst_path.relative_to(OUT_DIR)).replace("\\", "/")
    entry = {
        "path": str(dst_path),
        "sha256": sha,
        "bytes": int(dst_path.stat().st_size),
        "verified": True,
        "verification_detail": ver,
        "decision_count": int(payload["decision_count"]),
        "optimizer_update_count": int(payload["optimizer_update_count"]),
        "epoch_count": int(payload["epoch_count"]),
        "episode_count": int(payload["episode_count"]),
        "elapsed_training_time_s": round(float(payload["elapsed_training_time_s"]), 2),
        "saved_at_unix": round(time.time(), 2),
    }
    hashes_map[rel_key] = entry
    _atomic_json_write(HASHES_FILE, hashes_map)
    manifest["checkpoints"] = hashes_map
    manifest["latest_checkpoint"] = entry
    _atomic_json_write(MANIFEST_FILE, manifest)
    return sha, entry


def _aggregate_validation(rows: list[dict[str, Any]]) -> dict[str, Any]:
    amb_meds = [x["ambulance_wait_median_s"] for x in rows if x["ambulance_due"] > 0]
    amb_p95s = [x["ambulance_wait_p95_s"] for x in rows if x["ambulance_due"] > 0]
    amb_maxs = [x["ambulance_wait_max_s"] for x in rows if x["ambulance_due"] > 0]
    rec_p90s = [x["recovery_time_p90_s"] for x in rows if x.get("recovery_time_p90_s", 0.0) > 0]
    rec_maxs = [x["recovery_time_max_s"] for x in rows if x.get("recovery_time_max_s", 0.0) > 0]

    sumo_lane = sum(x["sumo_lane_gap_collisions"] for x in rows)
    sumo_junc = sum(x["sumo_junction_collisions"] for x in rows)
    ped_viol = sum(x["ped_violations"] for x in rows)
    teleports = sum(x["teleports"] for x in rows)
    veh_jumps = sum(x["veh_pose_jumps"] for x in rows)
    safety_total = sumo_lane + sumo_junc + ped_viol + teleports + veh_jumps

    cost = sum(
        (
            x.get("passenger_wait_s", 0.0)
            + 60.0 * x.get("ambulance_stop_s", 0.0)
            + x.get("ped_wait_s", 0.0)
            + x["backlog_s"]
            + 59.0 * x["backlog_ems_s"]
        )
        / max(1, x["arrived"])
        for x in rows
    ) / max(1, len(rows))

    return {
        "episodes": len(rows),
        "min_throughput": min(x["arrived"] for x in rows),
        "mean_throughput": round(float(np.mean([x["arrived"] for x in rows])), 2),
        "mean_residual_queue_veh": round(float(np.mean([x["residual_queue_veh"] for x in rows])), 2),
        "mean_passenger_wait_s": round(float(np.mean([x["passenger_mean_wait_s"] for x in rows])), 2),
        "max_movement_wait_s": round(max(x["worst_wait_s"] for x in rows), 2),
        "min_ambulance_fraction": round(
            min(x["ambulance_arrived"] / x["ambulance_due"] if x["ambulance_due"] else 1.0 for x in rows), 4
        ),
        "ambulance_arrived_total": sum(x["ambulance_arrived"] for x in rows),
        "ambulance_due_total": sum(x["ambulance_due"] for x in rows),
        "ambulance_wait_median_mean_s": round(float(np.mean(amb_meds)) if amb_meds else 0.0, 2),
        "max_ambulance_wait_p95_s": round(float(max(amb_p95s)) if amb_p95s else 0.0, 2),
        "max_ambulance_wait_worst_s": round(float(max(amb_maxs)) if amb_maxs else 0.0, 2),
        "pedestrians_completed_total": sum(x["pedestrians_completed"] for x in rows),
        "pedestrians_spawned_total": sum(x["pedestrians_spawned"] for x in rows),
        "recovery_time_p90_max_s": round(float(max(rec_p90s)) if rec_p90s else 0.0, 2),
        "recovery_time_max_s": round(float(max(rec_maxs)) if rec_maxs else 0.0, 2),
        "obb_overlap_episodes_total": sum(x["obb_overlap_episodes"] for x in rows),
        "obb_penetration_dur_total_s": round(sum(x["obb_penetration_dur_s"] for x in rows), 2),
        "glb_mesh_episodes_total": sum(x["glb_mesh_episodes"] for x in rows),
        "glb_penetration_dur_total_s": round(sum(x["glb_penetration_dur_s"] for x in rows), 2),
        "sumo_lane_gap_collisions": sumo_lane,
        "sumo_junction_collisions": sumo_junc,
        "ped_violations": ped_viol,
        "teleports": teleports,
        "veh_pose_jumps": veh_jumps,
        "safety_violations_total": safety_total,
        "cost": round(float(cost), 4),
    }


def _check_qualified(val_m: dict[str, Any]) -> bool:
    t = VALIDATION_TARGETS
    if t["require_zero_safety_violations"] and val_m["safety_violations_total"] != 0:
        return False
    return (
        val_m["min_throughput"] >= t["min_throughput"]
        and val_m["min_ambulance_fraction"] >= t["min_ambulance_fraction"]
        and val_m["max_movement_wait_s"] <= t["max_movement_wait_s"]
        and val_m["max_ambulance_wait_p95_s"] <= t["max_ambulance_wait_p95_s"]
        and val_m["cost"] <= t["max_cost"]
    )


def _collect_batch(
    pool: SimPool,
    model: CooperativeMAPPO,
    jobs: list[tuple[str, int]],
    split: str,
    cfg: dict[str, Any],
    device: torch.device,
) -> tuple[list[dict[str, Any]], Any, float]:
    n = len(jobs)
    frames = pool.exchange(
        "start",
        [(sc, sd, split, cfg["physics_profile"], cfg["dt"], str(ROUTES_DIR)) for sc, sd in jobs],
    )
    hidden = torch.zeros(1, n * 6, WIDTH, device=device)
    init_hidden = hidden.clone()
    history, states, acts, logs, values, rewards, masks = [], [], [], [], [], [], []
    is_val = split == "val"
    for _ in range(TICKS):
        cmd, log, val, after = choose(model, frames, hidden, greedy=is_val)
        result = pool.exchange("step", cmd)
        if not is_val:
            history.append(frames)
            states.append(hidden)
            acts.append(cmd)
            logs.append(log)
            values.append(val)
            rewards.append(np.stack([r[1] for r in result]))
            masks.append(np.stack([r[2] for r in result]))
        frames = [r[0] for r in result]
        hidden = after
    reports = pool.exchange("report", [None] * n)
    for rep in reports:
        if rep["time"] != HORIZON or not rep["reconciled"]:
            raise RuntimeError(
                f"Hard accounting/horizon failure in {rep['scenario']} s{rep['seed']}: "
                f"time={rep['time']}, reconciled={rep['reconciled']}"
            )
    if is_val:
        return reports, None, float(hidden.norm().item())
    _, _, bootstrap, _ = choose(model, frames, hidden, greedy=True)
    data = (
        history,
        states,
        torch.as_tensor(np.stack(acts), device=device),
        torch.stack(logs),
        torch.stack(values),
        torch.as_tensor(np.stack(rewards), device=device),
        bootstrap,
        torch.as_tensor(np.stack(masks), device=device),
    )
    return reports, data, float(hidden.norm().item())


def run_prelaunch_and_train(resume: bool = False, owner_approved: bool = False, max_hours: float = 8.0) -> dict[str, Any]:
    if not owner_approved:
        raise PermissionError("Explicit --owner-approved authorization flag required.")

    configure_precision()
    assert torch.cuda.is_available(), "CUDA required for Phase 6 training"
    gpu_name = torch.cuda.get_device_name(0)
    assert "4070" in gpu_name, f"Expected RTX 4070, got {gpu_name}"
    total_ram_gb, free_ram_gb = _system_ram_gb()
    assert total_ram_gb >= 30.0, f"Expected 32 GB RAM, got {total_ram_gb} GB"

    # Confirm output folder is strictly outside Git repo
    assert not OUT_DIR.resolve().is_relative_to(ROOT.resolve()), f"Checkpoint dir {OUT_DIR} must be outside Git {ROOT}"

    # Read metadata BEFORE changing anything on fresh start
    meta_before = json.loads(META_FILE.read_text(encoding="utf-8"))
    assert meta_before.get("legacy_8p_weights_blocked") is True, "Legacy 8p weights must be blocked!"
    assert meta_before.get("pretrained_weights_loaded") is None, "Pretrained weights must be null!"
    assert meta_before.get("obs_schema_version") == "obs_schema_v2"
    assert int(meta_before.get("feature_register_count", 0)) == 40
    assert int(meta_before.get("num_actions", 0)) == 24

    if not resume:
        assert meta_before.get("training_started") is False, f"Expected training_started=false before fresh launch, got {meta_before.get('training_started')}"
        existing_items = list(OUT_DIR.iterdir()) if OUT_DIR.exists() else []
        assert not existing_items, f"Run directory {OUT_DIR} is NOT fresh: {existing_items}"
    else:
        assert LATEST_CKPT.is_file(), f"Cannot resume: missing {LATEST_CKPT}"

    assert READINESS_FILE.is_file() and READINESS_FILE.stat().st_size > 0
    readiness_sha = _sha256_file(READINESS_FILE)
    src_hashes, phys_hash = _source_and_physics_hashes("damped_balanced")
    git_commit = _git_head()

    train_jobs = schedule("train")  # 11 scenarios x seeds 0..9 = 110 episodes
    val_jobs = [(sc, s) for sc, s in schedule("val") if s in VAL_SEEDS]  # 4 val scenarios x seeds 10..13 = 16 episodes
    assert len(train_jobs) == 110 and len(val_jobs) == 16
    assert max(s for _, s in train_jobs + val_jobs) <= 13, "Held-out seeds 15..24 strictly forbidden!"

    cfg: dict[str, Any] = {
        "schema_version": "obs_schema_v2",
        "model_architecture": "CooperativeMAPPO_GAT4_GRU128_PopArt",
        "max_duration_hours": float(max_hours),
        "workers": 16,
        "device": "cuda:0",
        "gpu_name": gpu_name,
        "physics_profile": "damped_balanced",
        "physics_profile_hash": phys_hash,
        "dt": 1.0,
        "junction_count": len(JUNCTION_IDS),
        "junction_ids": list(JUNCTION_IDS),
        "feature_family_count": len(FIELDS),
        "action_outputs": 24,
        "eligible_action_ids": list(range(8, 24)),
        "action_mode": "new_16p",
        "protect_unsafe_legacy": True,
        "episode_horizon_s": HORIZON,
        "decision_interval_s": 5,
        "ticks_per_episode": TICKS,
        "train_episode_pool_size": len(train_jobs),
        "val_episode_pool_size": len(val_jobs),
        "val_seeds": list(VAL_SEEDS),
        "reserved_held_out_seeds": list(range(15, 25)),
        "final_eval_seeds": list(range(20, 25)),
        "seed": 20261226,
        "lr": 3e-4,
        "gamma": 0.995,
        "gae_lambda": 0.95,
        "ppo_epochs": 4,
        "seq_chunk_len": 30,
        "minibatch_chunks": 8,
        "validation_targets": VALIDATION_TARGETS,
        "output_dir": str(OUT_DIR),
        "readiness_report": "PRETRAIN_READINESS.md",
        "readiness_sha256": readiness_sha,
    }

    # Print ALL 12 Pre-Launch Verification Items visibly BEFORE touching model/workers
    prelaunch_report = {
        "1_final_configuration": cfg,
        "2_cuda_device": {"cuda_available": True, "device": gpu_name, "vram_mb": _gpu_telemetry()["nvidia_mem_total_mb"]},
        "3_cpu_sumo_workers": 16,
        "4_system_ram_gb": {"total_gb": total_ram_gb, "free_gb": free_ram_gb},
        "5_output_dir_outside_git": {"path": str(OUT_DIR), "outside_git_repo": True},
        "6_release_approved": {"owner_approved": True, "readiness_sha256": readiness_sha},
        "7_training_started_before_launch": meta_before.get("training_started"),
        "8_legacy_weights_blocked": meta_before.get("legacy_8p_weights_blocked"),
        "9_pretrained_weights_loaded": meta_before.get("pretrained_weights_loaded"),
        "10_action_mask_eligible_ids": list(range(8, 24)),
        "11_run_directory_fresh": (not resume),
        "12_checkpoint_loaded_on_launch": str(LATEST_CKPT) if resume else None,
        "git_commit_id": git_commit,
    }
    print("=== PRE-LAUNCH VERIFICATION (ALL 12 CHECKS PASSED) ===", flush=True)
    print(json.dumps(prelaunch_report, indent=2), flush=True)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    HOURLY_DIR.mkdir(parents=True, exist_ok=True)
    ROUTES_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda:0")
    torch.manual_seed(cfg["seed"])
    torch.cuda.manual_seed_all(cfg["seed"])
    np.random.seed(cfg["seed"])
    random.seed(cfg["seed"])

    adj = adjacency(V2NetworkRegistry())
    with SimPool(16) as pool:
        # Inspect one live initial frame to lock exact input dimensionality & contract
        first_obs = pool.exchange("start", [(train_jobs[0][0], train_jobs[0][1], "train", "damped_balanced", 1.0, str(ROUTES_DIR))])[0]
        local_dim = int(first_obs[0].shape[1])
        amb_dim = int(ambulance_dim())
        spec = {
            "version": "phase6_v2_8h_mappo",
            "schema": "obs_schema_v2",
            "features": local_dim,
            "ambulance_dim": amb_dim,
            "feature_families": len(FIELDS),
            "adjacency": adj,
            "actions": 24,
            "eligible": list(range(8, 24)),
            "profile": "damped_balanced",
            "dt": 1.0,
        }
        assert first_obs[2].shape == (6, 24) and not first_obs[2][:, :8].any(), "Action mask leaked IDs 0..7!"

        model = CooperativeMAPPO(local_dim, adj).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"], eps=1e-5)

        if resume:
            st = torch.load(LATEST_CKPT, map_location="cpu", weights_only=True)
            assert st["spec"] == spec, "Resume spec mismatch!"
            assert {**st["training_config"], "max_duration_hours": cfg["max_duration_hours"]} == cfg, "Resume config mismatch!"
            assert st["source_hashes"] == src_hashes, "Source files changed since run started!"
            assert st["physics_profile_hash"] == phys_hash, "Physics profile hash changed!"
            run_id = st["run_id"]
            model.load_state_dict(st["model"], strict=True)
            optimizer.load_state_dict(st["optimizer"])
            model.mu.copy_(st["popart"]["mu"].to(device))
            model.sigma.copy_(st["popart"]["sigma"].to(device))
            model.count.copy_(st["popart"]["count"].to(device))
            _restore_python_rng(st["python_rng"])
            _restore_numpy_rng(st["numpy_rng"])
            torch.set_rng_state(st["torch_cpu_rng"])
            torch.cuda.set_rng_state_all([t.cpu() for t in st["torch_cuda_rng"]])
            run_state = dict(st["run"])
            hashes_map = json.loads(HASHES_FILE.read_text(encoding="utf-8")) if HASHES_FILE.is_file() else {}
            manifest = json.loads(MANIFEST_FILE.read_text(encoding="utf-8")) if MANIFEST_FILE.is_file() else {}
            manifest["resumed_count"] = int(manifest.get("resumed_count", 0)) + 1
            print(f"[RESUME] Loaded {LATEST_CKPT} (run_id={run_id}, decisions={run_state['decisions']}, updates={run_state['updates']}, elapsed={run_state['elapsed']:.1f}s)", flush=True)
        else:
            run_id = f"phase6_v2_8h_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
            run_state = {
                "epochs": 0,
                "episodes": 0,
                "decisions": 0,
                "updates": 0,
                "elapsed": 0.0,
                "hours_saved": [],
                "remaining": [],
                "recent_qualified_costs": [],
                "best_val_cost": None,
                "best_val_qualified": False,
                "best_val_metrics": None,
                "last_loss": None,
                "last_val_status": "not_run_yet",
                "safety_totals": {
                    "sumo_lane_gap_collisions": 0,
                    "sumo_junction_collisions": 0,
                    "ped_violations": 0,
                    "teleports": 0,
                    "veh_pose_jumps": 0,
                    "obb_overlap_episodes": 0,
                    "glb_mesh_episodes": 0,
                },
                "latest_amb_metrics": {},
                "last_hidden_norm": 0.0,
            }
            hashes_map = {}
            manifest = {
                "run_id": run_id,
                "git_commit_id": git_commit,
                "physics_profile": "damped_balanced",
                "physics_profile_hash": phys_hash,
                "source_hashes": src_hashes,
                "training_config": cfg,
                "prelaunch_checks": prelaunch_report,
                "status": "RUNNING",
                "convergence_status": "NOT_CONVERGED",
                "qualified_status": "INCOMPLETE",
                "checkpoints": {},
            }
            _atomic_json_write(MANIFEST_FILE, manifest)
            _atomic_json_write(HASHES_FILE, hashes_map)

        elapsed_before = float(run_state["elapsed"])
        session_start = time.monotonic()
        budget_sec = float(cfg["max_duration_hours"]) * 3600.0
        latest_ckpt_info = {"path": str(LATEST_CKPT), "sha256": hashes_map.get("latest_resume.pt", {}).get("sha256", "pending")}

        def build_payload(elapsed_now: float) -> dict[str, Any]:
            return {
                "run_id": run_id,
                "spec": spec,
                "training_config": cfg,
                "source_hashes": src_hashes,
                "physics_profile_hash": phys_hash,
                "git_commit_id": git_commit,
                "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "optimizer": optimizer.state_dict(),
                "popart": {
                    "mu": model.mu.detach().cpu().clone(),
                    "sigma": model.sigma.detach().cpu().clone(),
                    "count": model.count.detach().cpu().clone(),
                },
                "normalization": {
                    "schema": "obs_schema_v2",
                    "mode": "signed_log1p_presence_layernorm_popart_v2",
                    "local_dim": local_dim,
                    "ambulance_dim": amb_dim,
                    "feature_families": len(FIELDS),
                },
                "recurrent": {
                    "type": "GRU",
                    "width": WIDTH,
                    "num_layers": 1,
                    "num_junctions": len(JUNCTION_IDS),
                    "last_hidden_norm": float(run_state["last_hidden_norm"]),
                },
                "python_rng": _pack_python_rng(),
                "numpy_rng": _pack_numpy_rng(),
                "torch_cpu_rng": torch.get_rng_state().cpu(),
                "torch_cuda_rng": [t.cpu() for t in torch.cuda.get_rng_state_all()],
                "decision_count": int(run_state["decisions"]),
                "optimizer_update_count": int(run_state["updates"]),
                "epoch_count": int(run_state["epochs"]),
                "episode_count": int(run_state["episodes"]),
                "elapsed_training_time_s": float(elapsed_now),
                "run": {**run_state, "elapsed": float(elapsed_now)},
            }

        def checkpoint_now(dst: Path) -> str:
            el_now = elapsed_before + (time.monotonic() - session_start)
            run_state["elapsed"] = el_now
            pl = build_payload(el_now)
            sha, entry = _atomic_save_verified(dst, pl, manifest, hashes_map, model)
            if dst == LATEST_CKPT:
                latest_ckpt_info["path"] = str(dst)
                latest_ckpt_info["sha256"] = sha
            return sha

        # Flip metadata hold cleanly under authorized Phase 6 launch & save initial verified resume checkpoint
        _update_metadata_file(
            awaiting_phase_1_to_5_approval=False,
            training_started=True,
            run_id=run_id,
            training_status="running",
            training_action_mode="new_16p",
            training_action_ids=list(range(8, 24)),
            checkpoint_external_dir=str(OUT_DIR),
        )
        if not resume:
            checkpoint_now(LATEST_CKPT)

        # 10-minute heartbeat monitor (guaranteed progress printing at least every 600s)
        stop_heartbeat = threading.Event()
        last_progress_t = [time.monotonic()]
        progress_lock = threading.Lock()

        def print_progress(tag: str) -> None:
            with progress_lock:
                el = elapsed_before + (time.monotonic() - session_start)
                g = _gpu_telemetry()
                msg = {
                    "event": tag,
                    "run_id": run_id,
                    "elapsed_s": round(el, 1),
                    "elapsed_hms": time.strftime("%H:%M:%S", time.gmtime(max(0, int(el)))),
                    "completed_decision_steps": run_state["decisions"],
                    "completed_full_episodes": run_state["episodes"],
                    "epochs": run_state["epochs"],
                    "optimizer_updates": run_state["updates"],
                    "current_loss": run_state["last_loss"],
                    "validation_status": run_state["last_val_status"],
                    "safety_counters": run_state["safety_totals"],
                    "ambulance_metrics": run_state["latest_amb_metrics"],
                    "gpu": g,
                    "cpu_workers_alive": f"{pool.alive_count()}/16",
                    "latest_checkpoint_path": latest_ckpt_info["path"],
                    "latest_checkpoint_sha256": latest_ckpt_info["sha256"],
                }
                print(f"[PROGRESS] {json.dumps(msg)}", flush=True)
                last_progress_t[0] = time.monotonic()

        def heartbeat_loop() -> None:
            while not stop_heartbeat.wait(30.0):
                if time.monotonic() - last_progress_t[0] >= 595.0:
                    print_progress("10min_heartbeat")

        hb_thread = threading.Thread(target=heartbeat_loop, daemon=True)
        hb_thread.start()

        converged = False
        try:
            print_progress("launch_ready")
            while (elapsed_before + (time.monotonic() - session_start)) < budget_sec:
                # Guard source & physics integrity before every batch
                cur_src, cur_phys = _source_and_physics_hashes("damped_balanced")
                if cur_src != src_hashes or cur_phys != phys_hash:
                    raise RuntimeError("Source or physics profile mutated mid-run!")

                if not run_state["remaining"]:
                    run_state["remaining"] = random.sample(train_jobs, len(train_jobs))

                batch_jobs = run_state["remaining"][:16]
                model.train()
                reports, data, h_norm = _collect_batch(pool, model, batch_jobs, "train", cfg, device)
                run_state["last_hidden_norm"] = h_norm

                # Update cumulative metrics & safety telemetry cleanly
                for rep in reports:
                    run_state["safety_totals"]["sumo_lane_gap_collisions"] += rep["sumo_lane_gap_collisions"]
                    run_state["safety_totals"]["sumo_junction_collisions"] += rep["sumo_junction_collisions"]
                    run_state["safety_totals"]["ped_violations"] += rep["ped_violations"]
                    run_state["safety_totals"]["teleports"] += rep["teleports"]
                    run_state["safety_totals"]["veh_pose_jumps"] += rep["veh_pose_jumps"]
                    run_state["safety_totals"]["obb_overlap_episodes"] += rep["obb_overlap_episodes"]
                    run_state["safety_totals"]["glb_mesh_episodes"] += rep["glb_mesh_episodes"]

                amb_due_b = sum(r["ambulance_due"] for r in reports)
                amb_arr_b = sum(r["ambulance_arrived"] for r in reports)
                amb_med_b = float(np.mean([r["ambulance_wait_median_s"] for r in reports if r["ambulance_due"] > 0] or [0.0]))
                amb_p95_b = float(max([r["ambulance_wait_p95_s"] for r in reports if r["ambulance_due"] > 0] or [0.0]))
                run_state["latest_amb_metrics"] = {
                    "batch_amb_arrived": amb_arr_b,
                    "batch_amb_due": amb_due_b,
                    "batch_amb_frac": round(amb_arr_b / max(1, amb_due_b), 4),
                    "batch_amb_med_wait_s": round(amb_med_b, 2),
                    "batch_amb_p95_wait_s": round(amb_p95_b, 2),
                }

                loss, n_upd = optimize(model, optimizer, data, device)
                del data
                run_state["updates"] += int(n_upd)
                run_state["decisions"] += TICKS * len(batch_jobs)
                run_state["episodes"] += len(batch_jobs)
                run_state["last_loss"] = round(float(loss), 6)
                del run_state["remaining"][:16]

                el_now = elapsed_before + (time.monotonic() - session_start)
                _append_history(
                    {
                        "split": "train",
                        "elapsed_s": round(el_now, 2),
                        "decisions": run_state["decisions"],
                        "episodes": run_state["episodes"],
                        "updates": run_state["updates"],
                        "loss": run_state["last_loss"],
                        "reports": reports,
                        "gpu": _gpu_telemetry(),
                    }
                )

                # Epoch boundary validation across approved val seeds (10..13 = 16 parallel workers)
                if not run_state["remaining"]:
                    run_state["epochs"] += 1
                    model.eval()
                    val_reports, _, val_h = _collect_batch(pool, model, val_jobs, "val", cfg, device)
                    val_m = _aggregate_validation(val_reports)
                    ok_val = _check_qualified(val_m)
                    run_state["last_val_status"] = (
                        f"epoch={run_state['epochs']} qualified={ok_val} cost={val_m['cost']} "
                        f"min_thru={val_m['min_throughput']} amb_frac={val_m['min_ambulance_fraction']} "
                        f"safety={val_m['safety_violations_total']} glb={val_m['glb_mesh_episodes_total']}"
                    )
                    run_state["recent_qualified_costs"] = (
                        (run_state["recent_qualified_costs"] + [val_m["cost"]])[-3:] if ok_val else []
                    )

                    # Save best validation candidate: ANY qualified run beats any unqualified run;
                    # within qualified (or within unqualified before any qualified), lower cost wins.
                    prev_qual = bool(run_state.get("best_val_qualified", False))
                    if ok_val and not prev_qual:
                        is_best = True
                    elif ok_val == prev_qual:
                        is_best = run_state["best_val_cost"] is None or val_m["cost"] < run_state["best_val_cost"]
                    else:
                        is_best = False
                    if is_best:
                        run_state["best_val_cost"] = val_m["cost"]
                        run_state["best_val_qualified"] = bool(ok_val)
                        run_state["best_val_metrics"] = val_m
                        checkpoint_now(BEST_VAL_CKPT)

                    _append_history(
                        {
                            "split": "val",
                            "epoch": run_state["epochs"],
                            "elapsed_s": round(elapsed_before + (time.monotonic() - session_start), 2),
                            "qualified": ok_val,
                            "metrics": val_m,
                            "reports": val_reports,
                        }
                    )

                    win = run_state["recent_qualified_costs"]
                    if len(win) == 3 and (max(win) - min(win)) <= 0.02 * max(1.0, min(win)):
                        converged = True

                # Save latest_resume.pt atomically + verify after EVERY safe batch
                checkpoint_now(LATEST_CKPT)

                # Permanently archive & verify EVERY completed hourly checkpoint (hour_01.pt .. hour_08.pt)
                el_after = elapsed_before + (time.monotonic() - session_start)
                completed_hours = min(int(cfg["max_duration_hours"]), int(el_after // 3600.0))
                for hr in range(1, completed_hours + 1):
                    if hr not in run_state["hours_saved"]:
                        hr_path = HOURLY_DIR / f"hour_{hr:02d}.pt"
                        assert not hr_path.exists(), f"Refused overwrite of permanent hourly checkpoint {hr_path}!"
                        hr_sha = checkpoint_now(hr_path)
                        run_state["hours_saved"].append(hr)
                        print(f"[HOURLY_CHECKPOINT] Saved & verified {hr_path} sha256={hr_sha}", flush=True)

                print_progress("batch_complete")
                if converged:
                    break
        finally:
            stop_heartbeat.set()
            hb_thread.join(timeout=5.0)

        # Finalize run state cleanly at convergence or 8-hour stop
        final_elapsed = elapsed_before + (time.monotonic() - session_start)
        checkpoint_now(LATEST_CKPT)
        completed_hours = min(int(cfg["max_duration_hours"]), int(final_elapsed // 3600.0))
        for hr in range(1, completed_hours + 1):
            if hr not in run_state["hours_saved"]:
                hr_path = HOURLY_DIR / f"hour_{hr:02d}.pt"
                if not hr_path.exists():
                    hr_sha = checkpoint_now(hr_path)
                    run_state["hours_saved"].append(hr)
                    print(f"[HOURLY_CHECKPOINT] Final saved & verified {hr_path} sha256={hr_sha}", flush=True)

        conv_status = "CONVERGED" if converged else "NOT_CONVERGED"
        qual_status = "QUALIFIED" if converged else "INCOMPLETE"
        manifest["status"] = qual_status
        manifest["convergence_status"] = conv_status
        manifest["qualified_status"] = qual_status
        manifest["final_elapsed_s"] = round(final_elapsed, 2)
        manifest["final_decision_count"] = run_state["decisions"]
        manifest["final_episode_count"] = run_state["episodes"]
        manifest["final_optimizer_update_count"] = run_state["updates"]
        manifest["best_val_metrics"] = run_state["best_val_metrics"]
        manifest["safety_totals"] = run_state["safety_totals"]
        manifest["resume_command"] = (
            r'Set-Location E:\Smart_Traffic_india; .\.venv\Scripts\python.exe -B -m phase6_v2.train_8h --resume --owner-approved'
        )
        _atomic_json_write(MANIFEST_FILE, manifest)
        _update_metadata_file(
            training_status="converged_pending_final_eval" if converged else "incomplete_8h_limit",
            final_decision_count=run_state["decisions"],
            final_optimizer_update_count=run_state["updates"],
        )

        val_bm = run_state["best_val_metrics"] or {}
        final_summary = {
            "run_id": run_id,
            "convergence_status": conv_status,
            "qualified_or_incomplete": qual_status,
            "total_decision_steps": run_state["decisions"],
            "total_full_episodes": run_state["episodes"],
            "optimizer_update_count": run_state["updates"],
            "elapsed_training_time_s": round(final_elapsed, 2),
            "validation_metrics": run_state["best_val_metrics"],
            "safety_metrics": run_state["safety_totals"],
            "ambulance_metrics": run_state["latest_amb_metrics"],
            "pedestrian_metrics": {
                "pedestrians_completed_val": val_bm.get("pedestrians_completed_total"),
                "pedestrians_spawned_val": val_bm.get("pedestrians_spawned_total"),
                "ped_violations_total": run_state["safety_totals"]["ped_violations"],
                "ped_violations_val": val_bm.get("ped_violations"),
            },
            "obb_and_glb_metrics": {
                "obb_overlap_episodes_total": run_state["safety_totals"]["obb_overlap_episodes"],
                "glb_mesh_episodes_total": run_state["safety_totals"]["glb_mesh_episodes"],
                "obb_overlap_episodes_val": val_bm.get("obb_overlap_episodes_total"),
                "obb_penetration_dur_val_s": val_bm.get("obb_penetration_dur_total_s"),
                "glb_mesh_episodes_val": val_bm.get("glb_mesh_episodes_total"),
                "glb_penetration_dur_val_s": val_bm.get("glb_penetration_dur_total_s"),
            },
            "latest_checkpoint_path": str(LATEST_CKPT),
            "best_checkpoint_path": str(BEST_VAL_CKPT) if BEST_VAL_CKPT.exists() else None,
            "all_checkpoint_sha256": {k: v["sha256"] for k, v in hashes_map.items()},
            "source_hashes": src_hashes,
            "physics_profile_hash": phys_hash,
            "git_commit_id": git_commit,
            "resume_command": manifest["resume_command"],
        }
        manifest["final_summary"] = final_summary
        _atomic_json_write(MANIFEST_FILE, manifest)
        print("=== PHASE 6 TRAINING RUN SUMMARY ===", flush=True)
        print(json.dumps(final_summary, indent=2), flush=True)
        return final_summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--owner-approved", action="store_true")
    ap.add_argument("--hours", type=float, default=8.0)
    args = ap.parse_args()
    run_prelaunch_and_train(resume=args.resume, owner_approved=args.owner_approved, max_hours=args.hours)


if __name__ == "__main__":
    main()
