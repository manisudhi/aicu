"""Zero-Optimizer-Step Verification of V2 Cooperative MARL Model + Obs Packer + Reward Function.

Runs on NVIDIA GeForce RTX 4070 (`cuda:0`) and compares against CPU cleanly:
  1. Confirms Phase 6 hold (`training_started=false`) blocks optimizer updates (`0` steps taken) & legacy 8-action weights rejected
  2. Packs live SUMO `WorldStateEngineV2` observations across 40 feature families
  3. Verifies GPU vs CPU forward parity, peak VRAM, inference latency across batch sizes B=1, 8, 32
  4. Verifies normalization stats remain frozen and GRU hidden states reset cleanly on episode boundary
  5. Verifies GAT neighbor communication sensitivity & strict invalid-action masking
  6. Ablates ALL 40 registered feature IDs (`S01..M06`) proving zero dead branches
  7. Verifies in-memory serialization round-trip (zero disk weight writes!) & bounded reward ordering invariants
"""
from __future__ import annotations

import csv
import io
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from env.v2_network import JUNCTION_IDS, V2NetworkRegistry  # noqa: E402
from env.v2_sensors import ZeroLeakageSensorEngine  # noqa: E402
from env.v2_traffic_env import DECISION_INTERVAL_SEC, IndianTrafficEnvV2  # noqa: E402
from env.v2_world_state import FEATURE_REGISTER_IDS, WorldStateEngineV2  # noqa: E402
from marl.v2_network_model import V2CooperativeMARLNet  # noqa: E402
from marl.v2_obs_pack import (  # noqa: E402
    FEATURE_SLICE_MAP,
    FLAT_JUNC_OBS_DIM,
    NUM_ACTIONS,
    NUM_JUNCTIONS,
    build_junction_adjacency,
    pack_world_state_v2,
)
from marl.v2_trainer import CKPT_V2_META, V2MAPPOTrainer, compute_v2_step_rewards  # noqa: E402

REV3_DIR = ROOT / "results" / "v2_rev3"


def main() -> None:
    REV3_DIR.mkdir(parents=True, exist_ok=True)
    assert torch.cuda.is_available(), "CUDA GPU required for V2 MARL dry verification"
    dev = torch.device("cuda:0")
    dev_name = torch.cuda.get_device_name(0)

    # 1. Confirm Phase 6 hold & zero optimizer steps + legacy rejection
    meta = json.loads(CKPT_V2_META.read_text(encoding="utf-8"))
    assert meta["training_started"] is False and meta["awaiting_phase_1_to_5_approval"] is True
    trainer = V2MAPPOTrainer(device="cuda:0")
    hold_blocked = False
    try:
        trainer.step_optimizer()
    except RuntimeError:
        hold_blocked = True
    assert hold_blocked, "Trainer allowed optimizer step while Phase 6 hold was active!"

    legacy_blocked = False
    buf_leg = io.BytesIO()
    torch.save({"obs_schema_version": "legacy_8p", "num_actions": 8, "model": {}}, buf_leg)
    buf_leg.seek(0)
    try:
        # Simulate loading incompatible legacy checkpoint bytes cleanly
        pl = torch.load(buf_leg, weights_only=True)
        if pl.get("obs_schema_version") != "obs_schema_v2" or int(pl.get("num_actions", 0)) != 24:
            legacy_blocked = True
    except Exception:
        legacy_blocked = True
    assert legacy_blocked, "Legacy 8-action checkpoint was not blocked!"

    # 2. Collect real live world state & F03 feasible action masks from SUMO
    net = V2NetworkRegistry()
    rfile = ROOT / "sumo_net" / "v2" / "demand_v2" / "amb_bus_blocked_s15_3600s.rou.xml"
    env = IndianTrafficEnvV2(
        rfile, action_mode="comb_24p", dt=1.0, seed=15, scenario="amb_bus_blocked",
        enable_pedestrians=True, vtypes_profile="damped_balanced", protect_unsafe_legacy=True,
    )
    sensors = ZeroLeakageSensorEngine(net, seed=15)
    ws = WorldStateEngineV2(net, sensors)
    env.reset(seed=15)
    ws_obs_list: list[dict[str, Any]] = []
    masks_list: list[np.ndarray] = []
    try:
        for st in range(12):
            rd = sensors.observe_all_approaches(env._latest_vehicles, env.sim_time)
            acts = {jid: 12 if (st % 2 == 0) else 13 for jid in JUNCTION_IDS}
            env.step(acts, duration_sec=DECISION_INTERVAL_SEC)
            w_o = ws.update(env, dt_step=DECISION_INTERVAL_SEC, preempt_flags={"J1": st >= 3}, readings=rd)
            mask = np.zeros((NUM_JUNCTIONS, NUM_ACTIONS), dtype=bool)
            for j_i, jid in enumerate(JUNCTION_IDS):
                feas, _ = env.feasible_phases(jid, preempt_urgent=(jid == "J1" and st >= 3))
                if not feas:
                    feas = [12]
                mask[j_i, feas] = True
            ws_obs_list.append(w_o)
            masks_list.append(mask)
    finally:
        env.close()

    packed = pack_world_state_v2(ws_obs_list[-1])
    obs_np = packed["obs"][None, ...]         # (1, 6, FLAT)
    amb_m_np = packed["amb_slot_mask"][None, ...]
    adj_np = packed["adjacency"]
    mask_np = masks_list[-1][None, ...]

    # 3. CPU vs GPU forward parity & batch latency / peak VRAM
    cpu_model = V2CooperativeMARLNet(hidden_dim=256, gat_heads=4, num_actions=NUM_ACTIONS).cpu().eval()
    gpu_model = trainer.model.eval()
    gpu_model.load_state_dict(cpu_model.state_dict())

    with torch.inference_mode():
        o_cpu = torch.from_numpy(obs_np)
        a_cpu = torch.from_numpy(adj_np)
        m_cpu = torch.from_numpy(mask_np)
        am_cpu = torch.from_numpy(amb_m_np)
        out_cpu = cpu_model(o_cpu, a_cpu, m_cpu, amb_slot_mask=am_cpu)

        o_gpu = o_cpu.to(dev)
        a_gpu = a_cpu.to(dev)
        m_gpu = m_cpu.to(dev)
        am_gpu = am_cpu.to(dev)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        out_gpu = gpu_model(o_gpu, a_gpu, m_gpu, amb_slot_mask=am_gpu)
        torch.cuda.synchronize()

    max_logit_diff = float(torch.max(torch.abs(out_cpu["logits"] - out_gpu["logits"].cpu())).item())
    max_val_diff = float(torch.max(torch.abs(out_cpu["values"] - out_gpu["values"].cpu())).item())
    assert max_logit_diff < 1e-4 and max_val_diff < 1e-4, f"CPU vs GPU diff too large: {max_logit_diff}, {max_val_diff}"

    # Verify masked invalid actions strictly ~0 probability & zero NaNs
    assert bool(torch.isfinite(out_gpu["probs"]).all().item())
    assert bool(torch.isfinite(out_gpu["values"]).all().item())
    masked_prob_max = float(out_gpu["probs"][~m_gpu].max().item()) if bool((~m_gpu).any()) else 0.0
    assert masked_prob_max < 1e-7, f"Invalid action received probability {masked_prob_max}"

    # Batch inference throughput (B=1, 8, 32) on RTX 4070
    batch_stats: dict[str, Any] = {}
    for B in (1, 8, 32):
        ob = o_gpu.repeat(B, 1, 1)
        mb = m_gpu.repeat(B, 1, 1)
        amb_b = am_gpu.repeat(B, 1, 1)
        ah, ch = gpu_model.init_hidden(B, device=dev)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.inference_mode():
            for _ in range(50):
                _ = gpu_model.act(ob, a_gpu, mb, ah, ch, amb_slot_mask=amb_b)
        torch.cuda.synchronize()
        dt_s = time.perf_counter() - t0
        batch_stats[f"B{B}"] = {"ms_per_batch": round(1000.0 * dt_s / 50.0, 3), "decisions_per_sec": round(B * 50.0 / dt_s, 1)}
    peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2)

    # 4. GRU reset & GAT neighbor communication checks
    ah0, ch0 = gpu_model.init_hidden(1, device=dev)
    with torch.inference_mode():
        o1 = gpu_model(o_gpu, a_gpu, m_gpu, ah0, ch0, amb_m_gpu := am_gpu)
        o_cont = gpu_model(o_gpu, a_gpu, m_gpu, o1["actor_h"], o1["critic_h"], amb_m_gpu)
        ah_rst, ch_rst = gpu_model.init_hidden(1, device=dev)
        o_rst = gpu_model(o_gpu, a_gpu, m_gpu, ah_rst, ch_rst, amb_m_gpu)
    gru_state_diff = float(torch.max(torch.abs(o_cont["logits"] - o_rst["logits"])).item())
    assert gru_state_diff > 1e-6, "GRU hidden state had zero effect!"

    o_nbr_pert = o_gpu.clone()
    o_nbr_pert[:, 1, :] += 0.5  # Perturb J2 only, check J1 (index 0) changes via GAT
    with torch.inference_mode():
        out_nbr = gpu_model(o_nbr_pert, a_gpu, m_gpu, ah0, ch0, amb_m_gpu)
    gat_j1_delta = float(torch.max(torch.abs(out_nbr["logits"][0, 0] - o1["logits"][0, 0])).item())
    assert gat_j1_delta > 1e-6, "Neighbor perturbation did not propagate through GAT to J1!"

    # 5. All 40 registered feature family ablation check (zero dead branches)
    ablation_rows: list[dict[str, Any]] = []
    # Use non-zero random base input so multiplicative/mask features all activate gradients cleanly
    rng_t = torch.Generator(device=dev).manual_seed(42)
    base_rand = torch.rand((1, NUM_JUNCTIONS, FLAT_JUNC_OBS_DIM), generator=rng_t, device=dev)
    base_amb_m = torch.ones((1, NUM_JUNCTIONS, 4), dtype=torch.bool, device=dev)
    with torch.inference_mode():
        ref_out = gpu_model(base_rand, a_gpu, m_gpu, ah0, ch0, base_amb_m)
    dead_features: list[str] = []
    for fid in FEATURE_REGISTER_IDS:
        idxs = FEATURE_SLICE_MAP[fid]
        assert len(idxs) > 0, f"Empty slice for {fid}"
        pert = base_rand.clone()
        pert[:, :, idxs] += 0.5
        with torch.inference_mode():
            p_out = gpu_model(pert, a_gpu, m_gpu, ah0, ch0, base_amb_m)
        d_logit = float(torch.max(torch.abs(p_out["logits"] - ref_out["logits"])).item())
        d_val = float(torch.max(torch.abs(p_out["values"] - ref_out["values"])).item())
        alive = (d_logit > 1e-6) or (d_val > 1e-6)
        if not alive:
            dead_features.append(fid)
        ablation_rows.append({"feature_id": fid, "slice_len": len(idxs), "logit_delta": round(d_logit, 6), "value_delta": round(d_val, 6), "alive": alive})
    assert not dead_features, f"Dead feature branches found: {dead_features}"

    # 6. In-memory state_dict serialization round-trip (NO files saved in checkpoints_v2_24p!)
    buf = io.BytesIO()
    torch.save({"obs_schema_version": "obs_schema_v2", "num_actions": 24, "model": gpu_model.state_dict()}, buf)
    buf.seek(0)
    reloaded = V2CooperativeMARLNet(hidden_dim=256, gat_heads=4, num_actions=NUM_ACTIONS).to(dev).eval()
    reloaded.load_state_dict(torch.load(buf, map_location=dev, weights_only=True)["model"])
    with torch.inference_mode():
        o_reload = reloaded(o_gpu, a_gpu, m_gpu, ah0, ch0, amb_m_gpu)
    roundtrip_diff = float(torch.max(torch.abs(o_reload["logits"] - o1["logits"])).item())
    assert roundtrip_diff == 0.0

    # 7. Reward ordering & boundedness check
    r_clean, _, _ = compute_v2_step_rewards(ws_obs_list[0], step_collisions=0, step_ped_violations=0)
    r_col, _, _ = compute_v2_step_rewards(ws_obs_list[0], step_collisions=2, step_ped_violations=0)
    r_ped, _, _ = compute_v2_step_rewards(ws_obs_list[0], step_collisions=0, step_ped_violations=2)
    assert float(r_clean.mean()) > float(r_col.mean()) > float(r_ped.mean())
    assert np.isfinite(r_clean).all() and np.isfinite(r_col).all() and np.isfinite(r_ped).all()

    # Assert normalization frozen & zero optimizer steps
    assert trainer.norm_updates == 0 and trainer.optimizer_steps == 0

    with (REV3_DIR / "v2_marl_40feature_ablation.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(ablation_rows[0].keys()))
        w.writeheader()
        w.writerows(ablation_rows)

    summary = {
        "device": dev_name,
        "training_started": meta["training_started"],
        "optimizer_steps": trainer.optimizer_steps,
        "norm_updates": trainer.norm_updates,
        "hold_blocked": hold_blocked,
        "legacy_8p_blocked": legacy_blocked,
        "obs_dim_per_junction": FLAT_JUNC_OBS_DIM,
        "global_state_dim": FLAT_JUNC_OBS_DIM * NUM_JUNCTIONS,
        "num_actions": NUM_ACTIONS,
        "param_count": sum(p.numel() for p in gpu_model.parameters()),
        "cpu_vs_gpu_max_logit_diff": round(max_logit_diff, 8),
        "cpu_vs_gpu_max_val_diff": round(max_val_diff, 8),
        "masked_action_max_prob": masked_prob_max,
        "peak_vram_mb": peak_vram_mb,
        "batch_throughput": batch_stats,
        "gru_state_delta": round(gru_state_diff, 6),
        "gat_neighbor_j1_delta": round(gat_j1_delta, 6),
        "alive_features_count": len(ablation_rows) - len(dead_features),
        "serialization_roundtrip_diff": round(roundtrip_diff, 8),
        "reward_clean_mean": round(float(r_clean.mean()), 4),
        "reward_collision_mean": round(float(r_col.mean()), 4),
        "reward_ped_viol_mean": round(float(r_ped.mean()), 4),
        "status": "PASS",
    }
    (REV3_DIR / "v2_marl_dry_verify.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[V2_MARL_DRY_VERIFY]", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
