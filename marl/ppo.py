"""Custom PyTorch PPO trainer for MAPPO, IPPO-coop, and IPPO ablations."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from env.config import JUNCTIONS, MARL_CONFIG, NUM_PHASES, OBS_DIM, STATE_DIM
from marl.buffer import RolloutBuffer
from marl.model import Actor, CentralCritic, LocalCritic
from marl.normalize import RunningMeanStd

VALID_ALGOS = ("mappo", "ippo", "ippo_coop")


class PPOTrainer:
    """Supports:
    - ippo:       LocalCritic + local reward
    - ippo_coop:  LocalCritic + cooperative mixed reward
    - mappo:      CentralCritic + cooperative mixed reward
    """

    def __init__(
        self,
        algo: str = "mappo",
        device: str | torch.device | None = None,
        config: dict[str, Any] | None = None,
    ) -> None:
        if algo not in VALID_ALGOS:
            raise ValueError(f"Unknown algo '{algo}'. Choose from {VALID_ALGOS}.")
        self.algo = algo
        self.is_central_critic = algo == "mappo"
        self.reward_mode = "local" if algo == "ippo" else "mixed"

        self.cfg: dict[str, Any] = dict(MARL_CONFIG)
        if config:
            self.cfg.update(config)

        if device is None:
            if torch.cuda.is_available():
                self.device = torch.device("cuda")
            else:
                self.device = torch.device("cpu")
        else:
            self.device = torch.device(device)

        self.obs_dim = int(self.cfg.get("obs_dim", OBS_DIM))
        self.state_dim = int(self.cfg.get("state_dim", STATE_DIM))
        self.num_agents = len(JUNCTIONS)
        self.num_actions = NUM_PHASES

        self.actor = Actor(
            obs_dim=self.obs_dim,
            hidden_dim=int(self.cfg["actor_hidden"]),
            num_layers=int(self.cfg["actor_layers"]),
            num_actions=self.num_actions,
        ).to(self.device)

        if self.is_central_critic:
            self.critic: nn.Module = CentralCritic(
                state_dim=self.state_dim,
                hidden_dim=int(self.cfg["mappo_critic_hidden"]),
                num_layers=int(self.cfg["mappo_critic_layers"]),
                num_agents=self.num_agents,
            ).to(self.device)
        else:
            self.critic = LocalCritic(
                obs_dim=self.obs_dim,
                hidden_dim=int(self.cfg["ippo_critic_hidden"]),
                num_layers=int(self.cfg["ippo_critic_layers"]),
            ).to(self.device)

        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=float(self.cfg["actor_lr"]), eps=1e-5)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=float(self.cfg["critic_lr"]), eps=1e-5)

        self.obs_norm = RunningMeanStd(shape=(self.obs_dim,))
        self.state_norm = RunningMeanStd(shape=(self.state_dim,))
        self.ret_norm = RunningMeanStd(shape=())

        self.gamma = float(self.cfg["gamma"])
        self.gae_lambda = float(self.cfg["gae_lambda"])
        self.clip_eps = float(self.cfg["clip_eps"])
        self.target_kl = float(self.cfg["target_kl"])
        self.entropy_start = float(self.cfg["entropy_start"])
        self.entropy_end = float(self.cfg["entropy_end"])
        self.max_grad_norm = float(self.cfg["max_grad_norm"])

    def current_entropy_coef(self, progress: float) -> float:
        p = max(0.0, min(1.0, float(progress)))
        return self.entropy_start + p * (self.entropy_end - self.entropy_start)

    def predict_values(self, obs_normed: np.ndarray, state_normed: np.ndarray) -> np.ndarray:
        """Predict unnormalized values of shape (W, 6)."""
        with torch.no_grad():
            if self.is_central_critic:
                st = torch.from_numpy(state_normed).to(self.device)
                v = self.critic(st).cpu().numpy()
            else:
                ob = torch.from_numpy(obs_normed).to(self.device)
                v = self.critic(ob).cpu().numpy()
        # De-normalize critic predictions consistently with centered return scaling
        ret_mean = float(self.ret_norm.mean)
        ret_std = float(np.sqrt(float(self.ret_norm.var) + 1e-8))
        v = v * ret_std + ret_mean
        return v.astype(np.float32)

    def act(
        self,
        obs_normed: np.ndarray,
        state_normed: np.ndarray,
        action_masks: np.ndarray,
        deterministic: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Sample masked actions for batch (W, 6, ...).

        Returns:
            actions: (W, 6) int64
            log_probs: (W, 6) float32
            values: (W, 6) float32
        """
        W, N, _ = obs_normed.shape
        obs_flat = obs_normed.reshape(W * N, self.obs_dim)
        mask_flat = action_masks.reshape(W * N, self.num_actions)
        with torch.no_grad():
            obs_t = torch.from_numpy(obs_flat).to(self.device)
            mask_t = torch.from_numpy(mask_flat).to(self.device)
            acts, logp, _ = self.actor.get_action_and_logprob(
                obs_t, mask_t, deterministic=deterministic
            )
        actions = acts.cpu().numpy().reshape(W, N).astype(np.int64)
        log_probs = logp.cpu().numpy().reshape(W, N).astype(np.float32)
        values = self.predict_values(obs_normed, state_normed)
        return actions, log_probs, values

    def update(
        self,
        buf: RolloutBuffer,
        progress: float = 0.0,
        epochs: int = 4,
        minibatch_size: int = 256,
    ) -> dict[str, float]:
        """Run PPO update epochs over a filled RolloutBuffer."""
        # Explained variance before update on raw, unclipped returns/values
        var_y = float(np.var(buf.returns))
        explained_var = (
            float(1.0 - np.var(buf.returns - buf.values) / var_y)
            if var_y > 1e-8
            else 0.0
        )

        # Update centered return normalizer from computed returns
        self.ret_norm.update(buf.returns)
        ret_mean = float(self.ret_norm.mean)
        ret_std = float(np.sqrt(float(self.ret_norm.var) + 1e-8))
        norm_returns = np.clip((buf.returns - ret_mean) / ret_std, -10.0, 10.0).astype(np.float32)

        # Flatten (T, W, N, ...) -> (B, ...) for actor/local critic
        T, W, N = buf.T, buf.W, buf.N
        B_agent = T * W * N
        obs_all = buf.obs.reshape(B_agent, self.obs_dim)
        masks_all = buf.action_masks.reshape(B_agent, self.num_actions)
        actions_all = buf.actions.reshape(B_agent)
        old_logp_all = buf.log_probs.reshape(B_agent)
        adv_all = buf.advantages.reshape(B_agent)
        adv_mean = float(adv_all.mean())
        adv_std = float(adv_all.std()) + 1e-8
        adv_all = (adv_all - adv_mean) / adv_std
        ret_agent_all = norm_returns.reshape(B_agent)

        obs_t = torch.from_numpy(obs_all).to(self.device)
        masks_t = torch.from_numpy(masks_all).to(self.device)
        actions_t = torch.from_numpy(actions_all).to(self.device)
        old_logp_t = torch.from_numpy(old_logp_all).to(self.device)
        adv_t = torch.from_numpy(adv_all.astype(np.float32)).to(self.device)
        ret_agent_t = torch.from_numpy(ret_agent_all).to(self.device)

        # State tensor for MAPPO central critic
        B_state = T * W
        state_t = torch.from_numpy(buf.state.reshape(B_state, self.state_dim)).to(self.device)
        ret_state_t = torch.from_numpy(norm_returns.reshape(B_state, N)).to(self.device)

        ent_coef = self.current_entropy_coef(progress)
        pg_losses: list[float] = []
        v_losses: list[float] = []
        entropies: list[float] = []
        kls: list[float] = []
        clip_fracs: list[float] = []

        mb_actor = min(minibatch_size, B_agent)
        mb_critic = min(max(32, minibatch_size // N), B_state)

        stop_actor = False
        for _ in range(epochs):
            if not stop_actor:
                perm = torch.randperm(B_agent, device=self.device)
                epoch_kls: list[float] = []
                for start in range(0, B_agent, mb_actor):
                    idx = perm[start : start + mb_actor]
                    new_logp, ent = self.actor.evaluate_actions(obs_t[idx], masks_t[idx], actions_t[idx])
                    log_ratio = torch.clamp(new_logp - old_logp_t[idx], -20.0, 20.0)
                    ratio = torch.exp(log_ratio)
                    with torch.no_grad():
                        approx_kl = float(torch.mean((ratio - 1.0) - log_ratio).item())
                        clip_frac = float(torch.mean((torch.abs(ratio - 1.0) > self.clip_eps).float()).item())
                    epoch_kls.append(approx_kl)
                    clip_fracs.append(clip_frac)

                    surr1 = ratio * adv_t[idx]
                    surr2 = torch.clamp(ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps) * adv_t[idx]
                    pg_loss = -torch.mean(torch.min(surr1, surr2))
                    ent_loss = torch.mean(ent)
                    loss = pg_loss - ent_coef * ent_loss

                    self.actor_opt.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
                    self.actor_opt.step()

                    pg_losses.append(float(pg_loss.item()))
                    entropies.append(float(ent_loss.item()))

                mean_epoch_kl = float(np.mean(epoch_kls)) if epoch_kls else 0.0
                kls.append(mean_epoch_kl)
                if mean_epoch_kl > 1.5 * self.target_kl:
                    stop_actor = True

            # Critic update (runs even if actor early-stopped on KL)
            if self.is_central_critic:
                perm_c = torch.randperm(B_state, device=self.device)
                for start in range(0, B_state, mb_critic):
                    idx = perm_c[start : start + mb_critic]
                    v_pred = self.critic(state_t[idx])
                    v_loss = F.mse_loss(v_pred, ret_state_t[idx])
                    self.critic_opt.zero_grad()
                    v_loss.backward()
                    nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
                    self.critic_opt.step()
                    v_losses.append(float(v_loss.item()))
            else:
                perm_c = torch.randperm(B_agent, device=self.device)
                for start in range(0, B_agent, mb_actor):
                    idx = perm_c[start : start + mb_actor]
                    v_pred = self.critic(obs_t[idx])
                    v_loss = F.mse_loss(v_pred, ret_agent_t[idx])
                    self.critic_opt.zero_grad()
                    v_loss.backward()
                    nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
                    self.critic_opt.step()
                    v_losses.append(float(v_loss.item()))

        return {
            "policy_loss": float(np.mean(pg_losses)) if pg_losses else 0.0,
            "value_loss": float(np.mean(v_losses)) if v_losses else 0.0,
            "entropy": float(np.mean(entropies)) if entropies else 0.0,
            "entropy_coef": float(ent_coef),
            "approx_kl": float(np.mean(kls)) if kls else 0.0,
            "clip_frac": float(np.mean(clip_fracs)) if clip_fracs else 0.0,
            "explained_var": float(explained_var),
            "actor_early_stopped": 1.0 if stop_actor else 0.0,
        }

    def export_best_checkpoint(
        self,
        git_commit: str,
        env_steps: int,
        val_pax_wait: float,
    ) -> dict[str, Any]:
        """Export lightweight inference checkpoint (only tensors and plain Python types)."""
        actor_sd = {k: v.detach().cpu() for k, v in self.actor.state_dict().items()}
        config_plain: dict[str, Any] = {
            "algo": self.algo,
            "actor_hidden": int(self.cfg["actor_hidden"]),
            "actor_layers": int(self.cfg["actor_layers"]),
            "critic_hidden": int(
                self.cfg["mappo_critic_hidden"] if self.is_central_critic else self.cfg["ippo_critic_hidden"]
            ),
            "critic_layers": int(
                self.cfg["mappo_critic_layers"] if self.is_central_critic else self.cfg["ippo_critic_layers"]
            ),
            "num_actions": int(self.num_actions),
            "reward_mode": self.reward_mode,
        }
        return {
            "actor": actor_sd,
            "obs_norm": self.obs_norm.state_dict(),
            "obs_dim": int(self.obs_dim),
            "config": config_plain,
            "git_commit": str(git_commit),
            "env_steps": int(env_steps),
            "val_pax_wait": float(val_pax_wait),
        }

    def export_resume_state(self, extra: dict[str, Any]) -> dict[str, Any]:
        """Export full training state for exact resume (gitignored)."""
        state: dict[str, Any] = {
            "algo": self.algo,
            "obs_dim": int(self.obs_dim),
            "state_dim": int(self.state_dim),
            "actor": {k: v.detach().cpu() for k, v in self.actor.state_dict().items()},
            "critic": {k: v.detach().cpu() for k, v in self.critic.state_dict().items()},
            "actor_opt": self.actor_opt.state_dict(),
            "critic_opt": self.critic_opt.state_dict(),
            "obs_norm": self.obs_norm.state_dict(),
            "state_norm": self.state_norm.state_dict(),
            "ret_norm": self.ret_norm.state_dict(),
            "torch_rng": torch.get_rng_state(),
            "extra": extra,
        }
        if torch.cuda.is_available():
            state["cuda_rng"] = [t.cpu() for t in torch.cuda.get_rng_state_all()]
        return state

    def load_resume_state(self, ckpt: dict[str, Any]) -> dict[str, Any]:
        ckpt_algo = ckpt.get("algo")
        if ckpt_algo != self.algo:
            raise ValueError(
                f"Resume checkpoint algo mismatch: ckpt={ckpt_algo!r}, trainer={self.algo!r}"
            )
        if int(ckpt.get("obs_dim", self.obs_dim)) != self.obs_dim:
            raise ValueError(
                f"Resume checkpoint obs_dim mismatch: ckpt={ckpt.get('obs_dim')}, trainer={self.obs_dim}"
            )
        if int(ckpt.get("state_dim", self.state_dim)) != self.state_dim:
            raise ValueError(
                f"Resume checkpoint state_dim mismatch: ckpt={ckpt.get('state_dim')}, trainer={self.state_dim}"
            )
        self.actor.load_state_dict(ckpt["actor"])
        self.critic.load_state_dict(ckpt["critic"])
        self.actor_opt.load_state_dict(ckpt["actor_opt"])
        self.critic_opt.load_state_dict(ckpt["critic_opt"])
        self.obs_norm.load_state_dict(ckpt["obs_norm"])
        self.state_norm.load_state_dict(ckpt["state_norm"])
        self.ret_norm.load_state_dict(ckpt["ret_norm"])
        if "torch_rng" in ckpt:
            torch.set_rng_state(ckpt["torch_rng"].cpu())
        if "cuda_rng" in ckpt and torch.cuda.is_available():
            torch.cuda.set_rng_state_all([t.cpu() for t in ckpt["cuda_rng"]])
        return dict(ckpt.get("extra", {}))
