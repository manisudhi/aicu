"""CPU inference controller for trained MAPPO/IPPO checkpoints (Phase 5)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from baselines.base import BaseController
from env.config import JUNCTIONS, NUM_PHASES, OBS_DIM, ROOT
from marl.model import load_policy_checkpoint, select_policy_actions


class MARLController(BaseController):
    """Loads any MAPPO/IPPO actor checkpoint on CPU for deterministic evaluation/demo."""

    def __init__(
        self,
        checkpoint_path: str | Path = ROOT / "checkpoints" / "mappo_best.pt",
        name: str = "mappo",
        device: str | torch.device | None = None,
    ) -> None:
        self.name = name
        self.checkpoint_path = Path(checkpoint_path)
        self.device = (
            torch.device(device)
            if device is not None
            else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )
        if not self.checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {self.checkpoint_path}")

        ckpt = torch.load(self.checkpoint_path, map_location="cpu", weights_only=True)
        saved_obs_dim = int(ckpt["obs_dim"])
        from env.sublane import DIM
        self.obs_dim = saved_obs_dim
        from env.corridor import P3, GRAPH
        if saved_obs_dim not in (OBS_DIM, DIM, P3, GRAPH):
            raise ValueError(
                f"Checkpoint obs_dim ({saved_obs_dim}) must be one of {(OBS_DIM, DIM, P3, GRAPH)}."
            )

        cfg = ckpt.get("config", {})
        num_actions = int(cfg.get("num_actions", NUM_PHASES))
        if num_actions != NUM_PHASES:
            raise ValueError(
                f"Checkpoint num_actions ({num_actions}) does not match NUM_PHASES ({NUM_PHASES})."
            )

        self.actor, self.obs_norm, self.meta = load_policy_checkpoint(
            self.checkpoint_path, device=self.device
        )

    def reset(self) -> None:
        return None

    def act(self, obs: dict[str, Any], info: dict[str, Any]) -> dict[str, int]:
        from env.corridor import GRAPH
        from marl.model import NEIGHBOR_MASK_SLICE

        masks = info.get("action_mask", {})
        validated_masks: dict[str, list[bool]] = {}
        raw_obs: list[np.ndarray] = []
        for jid in JUNCTIONS:
            vec = np.asarray(obs[jid], dtype=np.float32)
            if vec.shape != (self.obs_dim,):
                raise ValueError(
                    f"Observation shape mismatch for {jid}: expected ({self.obs_dim},), got {vec.shape}."
                )
            raw_obs.append(vec)
            validated_masks[jid] = list(masks.get(jid, [True] * NUM_PHASES))
        neighbor_mask = None
        if self.obs_dim == GRAPH:
            neighbor_mask = np.stack(
                [vec[NEIGHBOR_MASK_SLICE] <= 0.5 for vec in raw_obs], axis=0
            )
        return select_policy_actions(
            self.actor,
            self.obs_norm,
            obs,
            validated_masks,
            device=self.device,
            deterministic=True,
            neighbor_mask=neighbor_mask,
        )


# Alias for external callers
RLController = MARLController
