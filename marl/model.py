"""Actor and Critic neural network architectures + safe checkpoint loader."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

from env.config import (
    JUNCTIONS,
    NUM_PHASES,
    OBS_DIM,
    OBS_DOWNSTREAM,
    OBS_GEOMETRY,
    OBS_PER_APPROACH,
    OBS_PER_NEIGHBOR,
    OBS_PHASE_ONEHOT,
    OBS_PHASE_TIMING,
    STATE_DIM,
)
from marl.normalize import RunningMeanStd

NEIGHBOR_SLOTS = 4
HISTORY_STEPS = 3
HISTORY_FEATS = OBS_DOWNSTREAM + OBS_PHASE_ONEHOT + 1
HISTORY_FLAT = NEIGHBOR_SLOTS * HISTORY_STEPS * HISTORY_FEATS
_NEIGHBOR_BASE = (
    NEIGHBOR_SLOTS * OBS_PER_APPROACH
    + OBS_DOWNSTREAM
    + OBS_PHASE_ONEHOT
    + OBS_PHASE_TIMING
    + OBS_GEOMETRY
)
NEIGHBOR_MASK_SLICE = slice(_NEIGHBOR_BASE + OBS_PER_NEIGHBOR - 1, OBS_DIM, OBS_PER_NEIGHBOR)

def apply_action_mask(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Apply boolean action mask by setting invalid logits to dtype minimum."""
    if mask.dtype != torch.bool:
        mask = mask.bool()
    if not mask.any(dim=-1).all():
        raise ValueError("Action mask contains a row with no valid actions.")
    return logits.masked_fill(~mask, torch.finfo(logits.dtype).min)


def _build_mlp(in_dim: int, hidden_dim: int, num_layers: int, out_dim: int, out_gain: float) -> nn.Sequential:
    layers: list[nn.Module] = []
    cur = in_dim
    for _ in range(num_layers):
        lin = nn.Linear(cur, hidden_dim)
        nn.init.orthogonal_(lin.weight, gain=float(np.sqrt(2.0)))
        nn.init.constant_(lin.bias, 0.0)
        layers.append(lin)
        layers.append(nn.Tanh())
        cur = hidden_dim
    head = nn.Linear(cur, out_dim)
    nn.init.orthogonal_(head.weight, gain=out_gain)
    nn.init.constant_(head.bias, 0.0)
    layers.append(head)
    return nn.Sequential(*layers)





class Actor(nn.Module):
    """Parameter-shared decentralized policy MLP (2 x 128, tanh -> 4 masked logits)."""

    def __init__(
        self,
        obs_dim: int = OBS_DIM,
        hidden_dim: int = 128,
        num_layers: int = 2,
        num_actions: int = NUM_PHASES,
    ) -> None:
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_layers = int(num_layers)
        self.num_actions = int(num_actions)
        from env.corridor import GRAPH, P3
        self.graph = obs_dim == GRAPH
        if self.graph:
            self.history = nn.GRU(HISTORY_FEATS, 32, batch_first=True)
            self.query = nn.Linear(P3, 32)
            self.direction = nn.Parameter(torch.randn(NEIGHBOR_SLOTS, 32) * 0.05)
            self.attention = nn.MultiheadAttention(32, NEIGHBOR_SLOTS, batch_first=True)
        self.net = _build_mlp(P3 + 32 if self.graph else obs_dim, hidden_dim, num_layers, num_actions, out_gain=0.01)

    def forward(
        self,
        obs: torch.Tensor,
        mask: torch.Tensor | None = None,
        neighbor_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.graph:
            assert obs.ndim == 2, f"Expected 2D obs tensor, got {obs.ndim}D."
            local = obs[:, :-HISTORY_FLAT]
            _, hidden = self.history(
                obs[:, -HISTORY_FLAT:].reshape(-1, HISTORY_STEPS, HISTORY_FEATS)
            )
            keys = hidden.reshape(-1, NEIGHBOR_SLOTS, 32) + self.direction
            absent = (
                local[:, NEIGHBOR_MASK_SLICE] < 0
                if neighbor_mask is None
                else neighbor_mask.to(device=obs.device, dtype=torch.bool)
            )
            all_absent = absent.all(dim=-1, keepdim=True)
            safe_absent = absent.masked_fill(all_absent, False)
            context, _ = self.attention(
                self.query(local).unsqueeze(1),
                keys,
                keys,
                key_padding_mask=safe_absent,
            )
            context_vec = context.squeeze(1).masked_fill(all_absent, 0.0)
            obs = torch.cat((local, context_vec), dim=-1)
        logits = self.net(obs)
        if mask is not None:
            logits = apply_action_mask(logits, mask)
        return logits

    def get_action_and_logprob(
        self,
        obs: torch.Tensor,
        mask: torch.Tensor,
        deterministic: bool = False,
        neighbor_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (action, log_prob, entropy) with strict action masking."""
        masked_logits = self.forward(obs, mask, neighbor_mask=neighbor_mask)
        dist = Categorical(logits=masked_logits)
        if deterministic:
            action = torch.argmax(masked_logits, dim=-1)
        else:
            action = dist.sample()
        log_prob = dist.log_prob(action)
        entropy = dist.entropy()
        return action, log_prob, entropy

    def evaluate_actions(
        self,
        obs: torch.Tensor,
        mask: torch.Tensor,
        actions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Recompute masked log_prob and entropy for PPO update."""
        if mask.dtype != torch.bool:
            mask = mask.bool()
        if not mask.gather(-1, actions.unsqueeze(-1)).all():
            raise ValueError("Rollout buffer contains an invalid (masked) action.")
        masked_logits = self.forward(obs, mask)
        dist = Categorical(logits=masked_logits)
        return dist.log_prob(actions), dist.entropy()


class CentralCritic(nn.Module):
    """MAPPO centralized critic: global_state -> MLP 2 x 256 (tanh) -> 6 junction values."""

    def __init__(
        self,
        state_dim: int = STATE_DIM,
        hidden_dim: int = 256,
        num_layers: int = 2,
        num_agents: int = len(JUNCTIONS),
    ) -> None:
        super().__init__()
        self.net = _build_mlp(state_dim, hidden_dim, num_layers, num_agents, out_gain=1.0)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.net(state)


class LocalCritic(nn.Module):
    """IPPO shared local critic: obs -> MLP 2 x 128 (tanh) -> 1 scalar value."""

    def __init__(
        self,
        obs_dim: int = OBS_DIM,
        hidden_dim: int = 128,
        num_layers: int = 2,
    ) -> None:
        super().__init__()
        self.net = _build_mlp(obs_dim, hidden_dim, num_layers, 1, out_gain=1.0)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs).squeeze(-1)


def load_policy_checkpoint(
    path: str | Path,
    device: str | torch.device = "cpu",
) -> tuple[Actor, RunningMeanStd, dict[str, Any]]:
    """Load actor + obs_norm checkpoint safely with default torch.load (weights_only=True)."""
    ckpt = torch.load(Path(path), map_location=device, weights_only=True)
    obs_dim = int(ckpt["obs_dim"])
    cfg = ckpt.get("config", {})
    hidden_dim = int(cfg.get("actor_hidden", 128))
    num_layers = int(cfg.get("actor_layers", 2))
    num_actions = int(cfg.get("num_actions", NUM_PHASES))

    actor = Actor(
        obs_dim=obs_dim,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        num_actions=num_actions,
    ).to(device)
    actor.load_state_dict(ckpt["actor"])
    actor.eval()

    obs_norm = RunningMeanStd(shape=(obs_dim,))
    obs_norm.load_state_dict(ckpt["obs_norm"])

    meta = {k: v for k, v in ckpt.items() if k not in ("actor", "obs_norm")}
    return actor, obs_norm, meta


def select_policy_actions(
    actor: Actor,
    obs_norm: RunningMeanStd,
    obs_dict: dict[str, np.ndarray],
    action_mask: dict[str, list[bool]],
    device: str | torch.device = "cpu",
    deterministic: bool = True,
    neighbor_mask: np.ndarray | torch.Tensor | None = None,
) -> dict[str, int]:
    """Convenience helper for inference (used by evaluation and Turn T5 backend)."""
    obs_batch = np.stack([obs_norm.normalize(obs_dict[j]) for j in JUNCTIONS], axis=0)
    mask_batch = np.array([action_mask[j] for j in JUNCTIONS], dtype=bool)
    with torch.no_grad():
        obs_t = torch.from_numpy(obs_batch).to(device)
        mask_t = torch.from_numpy(mask_batch).to(device)
        nm_t = None
        if neighbor_mask is not None:
            nm_t = (
                neighbor_mask.to(device=device, dtype=torch.bool)
                if isinstance(neighbor_mask, torch.Tensor)
                else torch.as_tensor(neighbor_mask, device=device, dtype=torch.bool)
            )
        acts, _, _ = actor.get_action_and_logprob(
            obs_t, mask_t, deterministic=deterministic, neighbor_mask=nm_t
        )
    acts_np = acts.cpu().numpy()
    return {j: int(acts_np[i]) for i, j in enumerate(JUNCTIONS)}
