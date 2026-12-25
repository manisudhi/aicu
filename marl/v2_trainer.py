"""V2 Isolated Scratch MAPPO Trainer, Bounded Reward Function & Safety Hold Gate.

Strictly enforces the Phase 6 hold (`checkpoints_v2_24p/metadata.json` -> `training_started == False`).
Blocks optimizer updates, weight writes, and legacy 8-state checkpoint loading until
the owner explicitly releases Phase 6.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch

from env.v2_network import ARMS, COMMON_12_MOVEMENTS, JUNCTION_IDS
from marl.v2_network_model import V2CooperativeMARLNet
from marl.v2_obs_pack import FLAT_JUNC_OBS_DIM, NUM_ACTIONS, NUM_JUNCTIONS, pack_world_state_v2

ROOT = Path(__file__).resolve().parents[1]
CKPT_V2_META = ROOT / "checkpoints_v2_24p" / "metadata.json"

# Bounded V2 multi-objective reward weights
REWARD_WEIGHTS = {
    "pax_queue_pcu": -0.04,
    "movement_starve_max_s": -0.008,
    "green_no_flow_s": -0.015,
    "amb_delay_s": -0.35,
    "amb_progress": 0.25,
    "ped_wait_s": -0.012,
    "unfinished_boundary_pcu": -0.02,
    "collision_event": -8.0,
    "ped_safety_event": -10.0,
    "teleport_event": -10.0,
}


def assert_phase6_hold_respected(meta_path: Path = CKPT_V2_META) -> dict[str, Any]:
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("legacy_8p_weights_blocked") is not True:
        raise RuntimeError("legacy_8p_weights_blocked MUST remain True")
    if int(meta.get("num_actions", 0)) != 24 or int(meta.get("feature_register_count", 0)) != 40:
        raise RuntimeError("Invalid v2 metadata schema dimensions")
    return meta


def compute_v2_step_rewards(
    ws_obs: dict[str, Any],
    prev_amb_dist: dict[str, float] | None = None,
    step_collisions: int = 0,
    step_ped_violations: int = 0,
    step_teleports: int = 0,
) -> tuple[np.ndarray, dict[str, float], dict[str, float]]:
    """Compute bounded per-junction rewards `(6,)` strictly preventing vanish/block gaming.

    Returns:
      rewards: float32 (6,)
      cur_amb_dist: {amb_id: dist_stop_m}
      breakdown: mean component terms across junctions
    """
    rewards = np.zeros(NUM_JUNCTIONS, dtype=np.float32)
    cur_amb_dist: dict[str, float] = {}
    prev_amb_dist = prev_amb_dist or {}

    c14_wait = float(ws_obs.get("network", {}).get("C14_boundary_held", {}).get("waiting_outside", 0.0))
    boundary_pen = max(-5.0, REWARD_WEIGHTS["unfinished_boundary_pcu"] * c14_wait / float(NUM_JUNCTIONS))

    # Network-wide safety penalties distributed cleanly
    safety_pen = (
        REWARD_WEIGHTS["collision_event"] * float(step_collisions)
        + REWARD_WEIGHTS["ped_safety_event"] * float(step_ped_violations)
        + REWARD_WEIGHTS["teleport_event"] * float(step_teleports)
    ) / float(NUM_JUNCTIONS)

    totals = {"queue": 0.0, "starve": 0.0, "amb": 0.0, "ped": 0.0, "safety": 0.0, "boundary": 0.0}
    for j_idx, jid in enumerate(JUNCTION_IDS):
        jo = ws_obs["junctions"][jid]
        cors = jo["corridor"]
        movs = jo["movements"]

        # Queue pressure & discharge
        res_q = sum(float(cors[m]["C13_discharge"].get("residual_q_pcu", 0.0)) for m in COMMON_12_MOVEMENTS) / 4.0
        worst_wait = max(float(movs[m]["S04_unserved"].get("oldest_wait_s", 0.0)) for m in COMMON_12_MOVEMENTS)
        gnf = sum(float(cors[m]["C06_green_no_flow"].get("sec", 0.0)) for m in COMMON_12_MOVEMENTS) / 12.0

        r_q = REWARD_WEIGHTS["pax_queue_pcu"] * min(80.0, res_q)
        r_st = REWARD_WEIGHTS["movement_starve_max_s"] * max(0.0, worst_wait - 20.0) + REWARD_WEIGHTS["green_no_flow_s"] * min(60.0, gnf)

        # Pedestrian waiting cost
        p_wait = sum(
            float(jo["S03_pedestrians"][a].get("waiting_count", 0)) * (1.0 + 0.05 * float(jo["S03_pedestrians"][a].get("oldest_wait_s", 0.0)))
            for a in ARMS
        )
        r_ped = REWARD_WEIGHTS["ped_wait_s"] * min(60.0, p_wait)

        # Ambulance handling (only progress while approaching stop line -> no reward for disappearing)
        r_amb = 0.0
        for amb in jo.get("ambulances", []):
            aid = str(amb["id"])
            ds = float(amb["A02_pose"].get("dist_stop_m", 0.0))
            cur_amb_dist[aid] = ds
            if amb["A10_delay_cause"].get("stationary", False):
                r_amb += REWARD_WEIGHTS["amb_delay_s"]
            if aid in prev_emb_safe(prev_amb_dist):
                delta_prog = max(-5.0, min(20.0, prev_amb_dist[aid] - ds))
                if delta_prog > 0.2:
                    r_amb += REWARD_WEIGHTS["amb_progress"] * (delta_prog / 10.0)

        tot = float(max(-25.0, min(5.0, r_q + r_st + r_ped + r_amb + boundary_pen + safety_pen)))
        rewards[j_idx] = tot
        totals["queue"] += r_q
        totals["starve"] += r_st
        totals["amb"] += r_amb
        totals["ped"] += r_ped
        totals["safety"] += safety_pen
        totals["boundary"] += boundary_pen

    breakdown = {k: round(v / NUM_JUNCTIONS, 4) for k, v in totals.items()}
    return rewards, cur_amb_dist, breakdown


def prev_emb_safe(d: dict[str, float]) -> dict[str, float]:
    return d


class V2MAPPOTrainer:
    """Isolated V2 trainer skeleton with hard pre-approval optimizer lock."""

    def __init__(self, device: str = "cuda:0", lr: float = 3e-4, hidden_dim: int = 256) -> None:
        self.meta = assert_phase6_hold_respected()
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.model = V2CooperativeMARLNet(hidden_dim=hidden_dim, gat_heads=4, num_actions=NUM_ACTIONS).to(self.device)
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr, eps=1e-5)
        self.obs_mean = torch.zeros(FLAT_JUNC_OBS_DIM, dtype=torch.float32, device=self.device)
        self.obs_var = torch.ones(FLAT_JUNC_OBS_DIM, dtype=torch.float32, device=self.device)
        self.norm_updates = 0
        self.optimizer_steps = 0

    def load_checkpoint(self, ckpt_path: Path) -> None:
        payload = torch.load(ckpt_path, map_location=self.device, weights_only=True)
        if payload.get("obs_schema_version") != "obs_schema_v2" or int(payload.get("num_actions", 0)) != 24:
            raise ValueError(
                f"Rejected legacy/incompatible checkpoint: schema={payload.get('obs_schema_version')}, num_actions={payload.get('num_actions')}"
            )
        self.model.load_state_dict(payload["model"])

    def step_optimizer(self, *args: Any, **kwargs: Any) -> None:
        meta = assert_phase6_hold_respected()
        if not meta.get("training_started", False) or meta.get("awaiting_phase_1_to_5_approval", True):
            raise RuntimeError(
                "Phase 6 hold active (`training_started=false`): zero optimizer steps allowed before owner approval."
            )
        raise RuntimeError("Optimizer loop intentionally held prior to Phase 6 launch.")
