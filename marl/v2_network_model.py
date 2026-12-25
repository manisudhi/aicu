"""V2 Cooperative Multi-Agent Graph-Attention + GRU + PopArt Actor-Critic Architecture.

Strictly isolated scratch V2 model architecture (`checkpoints_v2_24p/`, `obs_schema_v2`,
40 registered feature families, 24 signal states with frozen F03 feasibility masking).
No legacy 8-state weights can be loaded.
"""
from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

from marl.v2_obs_pack import (
    AMB_DIM,
    CROSS_DIM,
    FLAT_JUNC_OBS_DIM,
    JUNC_DIM,
    MAX_AMB_SLOTS,
    MOV_DIM,
    NUM_ACTIONS,
    NUM_ARMS,
    NUM_JUNCTIONS,
    NUM_MOVEMENTS,
)


class GraphAttentionBlock(nn.Module):
    """Multi-head neighborhood Graph Attention over the 2x3 traffic grid."""

    def __init__(self, embed_dim: int = 256, num_heads: int = 4) -> None:
        super().__init__()
        assert embed_dim % num_heads == 0
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads

        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        self.norm1 = nn.LayerNorm(embed_dim)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 2),
            nn.SiLU(),
            nn.Linear(embed_dim * 2, embed_dim),
        )
        self.norm2 = nn.LayerNorm(embed_dim)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        """x: (B, N, D), adj: (N, N) or (B, N, N) -> (B, N, D)."""
        B, N, D = x.shape
        q = self.q_proj(x).view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, N, self.num_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        if adj.dim() == 2:
            adj_mask = (adj > 0.5).unsqueeze(0).unsqueeze(1)
        else:
            adj_mask = (adj > 0.5).unsqueeze(1)
        scores = scores.masked_fill(~adj_mask, -1e9)
        attn = torch.softmax(scores, dim=-1)
        msg = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, N, D)
        h = self.norm1(x + self.out_proj(msg))
        return self.norm2(h + self.ffn(h))


class StructuredV2ObsEncoder(nn.Module):
    """Encodes all 40 feature families across movements, crossings, box/network, and multi-ambulance slots."""

    def __init__(self, hidden_dim: int = 256) -> None:
        super().__init__()
        self.mov_end = NUM_MOVEMENTS * MOV_DIM
        self.cross_end = self.mov_end + NUM_ARMS * CROSS_DIM
        self.junc_end = self.cross_end + JUNC_DIM
        self.amb_end = self.junc_end + MAX_AMB_SLOTS * AMB_DIM
        assert self.amb_end == FLAT_JUNC_OBS_DIM

        self.mov_mlp = nn.Sequential(nn.Linear(MOV_DIM, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU())
        self.cross_mlp = nn.Sequential(nn.Linear(CROSS_DIM, 32), nn.SiLU(), nn.Linear(32, 32), nn.SiLU())
        self.junc_mlp = nn.Sequential(nn.Linear(JUNC_DIM, 32), nn.SiLU())
        self.amb_mlp = nn.Sequential(nn.Linear(AMB_DIM, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU())

        # Concatenate pooled mean+max(mov: 128) + pooled mean+max(cross: 64) + junc(32) + masked mean+max(amb: 128) = 352
        self.fuse = nn.Sequential(
            nn.Linear(128 + 64 + 32 + 128, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )

    def forward(self, obs: torch.Tensor, amb_slot_mask: torch.Tensor | None = None) -> torch.Tensor:
        """obs: (B, N, FLAT_JUNC_OBS_DIM) -> (B, N, hidden_dim)."""
        B, N, _ = obs.shape
        mov_t = obs[..., : self.mov_end].view(B, N, NUM_MOVEMENTS, MOV_DIM)
        cross_t = obs[..., self.mov_end : self.cross_end].view(B, N, NUM_ARMS, CROSS_DIM)
        junc_t = obs[..., self.cross_end : self.junc_end]
        amb_t = obs[..., self.junc_end : self.amb_end].view(B, N, MAX_AMB_SLOTS, AMB_DIM)

        m_emb = self.mov_mlp(mov_t)
        m_pool = torch.cat([m_emb.mean(dim=2), m_emb.amax(dim=2)], dim=-1)

        c_emb = self.cross_mlp(cross_t)
        c_pool = torch.cat([c_emb.mean(dim=2), c_emb.amax(dim=2)], dim=-1)

        j_emb = self.junc_mlp(junc_t)

        a_emb = self.amb_mlp(amb_t)
        if amb_slot_mask is None:
            # Slot A01[0] active bit serves as mask when omitted
            slot_m = (amb_t[..., 0] > 0.5).to(a_emb.dtype)
        else:
            slot_m = amb_slot_mask.to(a_emb.dtype)
        denom = slot_m.sum(dim=2, keepdim=True).clamp(min=1.0)
        a_mean = (a_emb * slot_m.unsqueeze(-1)).sum(dim=2) / denom
        # For empty junction slots, force max pool of inactive slots to 0 safely
        has_any_amb = (slot_m.sum(dim=2, keepdim=True) > 0.5)
        a_masked_for_max = a_emb.masked_fill(slot_m.unsqueeze(-1) < 0.5, -1e4)
        a_max = torch.where(has_any_amb, a_masked_for_max.amax(dim=2), torch.zeros_like(a_mean))
        a_pool = torch.cat([a_mean, a_max], dim=-1)

        return self.fuse(torch.cat([m_pool, c_pool, j_emb, a_pool], dim=-1))


class PopArtValueHead(nn.Module):
    """PopArt affine value normalization layer (sigma * raw_v + mu)."""

    def __init__(self, in_dim: int = 256, beta: float = 3e-4) -> None:
        super().__init__()
        self.beta = beta
        self.linear = nn.Linear(in_dim, 1)
        self.register_buffer("mu", torch.zeros(1, dtype=torch.float32))
        self.register_buffer("sigma", torch.ones(1, dtype=torch.float32))
        self.register_buffer("m2", torch.ones(1, dtype=torch.float32))

    def forward_norm(self, h: torch.Tensor) -> torch.Tensor:
        return self.linear(h).squeeze(-1)

    def denormalize(self, v_norm: torch.Tensor) -> torch.Tensor:
        return v_norm * self.sigma + self.mu

    def normalize_target(self, target: torch.Tensor) -> torch.Tensor:
        return (target - self.mu) / self.sigma.clamp(min=1e-4)


class V2CooperativeMARLNet(nn.Module):
    """Shared V2 Graph-Attention + GRU + PopArt MAPPO network over 6 intersections & 24 actions."""

    def __init__(self, hidden_dim: int = 256, gat_heads: int = 4, num_actions: int = NUM_ACTIONS) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_actions = num_actions
        self.obs_encoder = StructuredV2ObsEncoder(hidden_dim=hidden_dim)
        self.gat = GraphAttentionBlock(embed_dim=hidden_dim, num_heads=gat_heads)
        self.actor_gru = nn.GRUCell(hidden_dim, hidden_dim)
        self.policy_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, num_actions),
        )

        # Centralized critic receives node embedding + global graph summary
        self.critic_fuse = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.critic_gru = nn.GRUCell(hidden_dim, hidden_dim)
        self.value_head = PopArtValueHead(hidden_dim)

    def init_hidden(self, batch_size: int, device: torch.device | str = "cpu") -> tuple[torch.Tensor, torch.Tensor]:
        return (
            torch.zeros((batch_size, NUM_JUNCTIONS, self.hidden_dim), dtype=torch.float32, device=device),
            torch.zeros((batch_size, NUM_JUNCTIONS, self.hidden_dim), dtype=torch.float32, device=device),
        )

    def forward(
        self,
        obs: torch.Tensor,
        adj: torch.Tensor,
        action_mask: torch.Tensor,
        actor_h: torch.Tensor | None = None,
        critic_h: torch.Tensor | None = None,
        amb_slot_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Forward pass across `(B, 6, FLAT_JUNC_OBS_DIM)`. Zero NaNs, strictly enforces valid mask."""
        B, N, _ = obs.shape
        assert N == NUM_JUNCTIONS, f"Expected {NUM_JUNCTIONS} junctions, got {N}"
        assert torch.all(action_mask.sum(dim=-1) >= 1), "Encountered junction with empty valid action mask!"

        if actor_h is None or critic_h is None:
            ah0, ch0 = self.init_hidden(B, device=obs.device)
            actor_h = ah0 if actor_h is None else actor_h
            critic_h = ch0 if critic_h is None else critic_h

        node_emb = self.obs_encoder(obs, amb_slot_mask=amb_slot_mask)
        gat_emb = self.gat(node_emb, adj)

        next_ah = self.actor_gru(gat_emb.reshape(B * N, self.hidden_dim), actor_h.reshape(B * N, self.hidden_dim)).view(B, N, self.hidden_dim)
        raw_logits = self.policy_head(next_ah)
        masked_logits = raw_logits.masked_fill(~action_mask, -1e9)
        probs = torch.softmax(masked_logits, dim=-1)

        global_summary = gat_emb.mean(dim=1, keepdim=True).expand(B, N, self.hidden_dim)
        c_in = self.critic_fuse(torch.cat([gat_emb, global_summary], dim=-1))
        next_ch = self.critic_gru(c_in.reshape(B * N, self.hidden_dim), critic_h.reshape(B * N, self.hidden_dim)).view(B, N, self.hidden_dim)
        v_norm = self.value_head.forward_norm(next_ch)
        v_denorm = self.value_head.denormalize(v_norm)

        return {
            "logits": masked_logits,
            "probs": probs,
            "values_norm": v_norm,
            "values": v_denorm,
            "actor_h": next_ah,
            "critic_h": next_ch,
        }

    @torch.inference_mode()
    def act(
        self,
        obs: torch.Tensor,
        adj: torch.Tensor,
        action_mask: torch.Tensor,
        actor_h: torch.Tensor,
        critic_h: torch.Tensor,
        amb_slot_mask: torch.Tensor | None = None,
        deterministic: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        out = self.forward(obs, adj, action_mask, actor_h, critic_h, amb_slot_mask)
        dist = Categorical(logits=out["logits"])
        actions = out["logits"].argmax(dim=-1) if deterministic else dist.sample()
        log_probs = dist.log_prob(actions)
        return actions, log_probs, out["values"], out["actor_h"], out["critic_h"]
