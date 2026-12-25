"""On-policy multi-agent rollout buffer with GAE and truncation bootstrapping."""

from __future__ import annotations

import numpy as np


from env.config import NUM_PHASES


class RolloutBuffer:
    """Stores (T, W, N, ...) transitions for 6-agent synchronized rollouts."""

    def __init__(
        self,
        rollout_steps: int,
        num_workers: int,
        num_agents: int,
        obs_dim: int,
        state_dim: int,
        num_actions: int = NUM_PHASES,
    ) -> None:
        self.T = int(rollout_steps)
        self.W = int(num_workers)
        self.N = int(num_agents)
        self.obs_dim = int(obs_dim)
        self.state_dim = int(state_dim)
        self.num_actions = int(num_actions)

        self.obs = np.zeros((self.T, self.W, self.N, self.obs_dim), dtype=np.float32)
        self.state = np.zeros((self.T, self.W, self.state_dim), dtype=np.float32)
        self.actions = np.zeros((self.T, self.W, self.N), dtype=np.int64)
        self.action_masks = np.ones((self.T, self.W, self.N, self.num_actions), dtype=bool)
        self.log_probs = np.zeros((self.T, self.W, self.N), dtype=np.float32)
        self.rewards = np.zeros((self.T, self.W, self.N), dtype=np.float32)
        self.values = np.zeros((self.T, self.W, self.N), dtype=np.float32)
        self.dones = np.zeros((self.T, self.W), dtype=bool)
        self.truncs = np.zeros((self.T, self.W), dtype=bool)
        self.bootstrap_values = np.zeros((self.T, self.W, self.N), dtype=np.float32)
        self.has_bootstrap = np.zeros((self.T, self.W), dtype=bool)

        self.advantages = np.zeros((self.T, self.W, self.N), dtype=np.float32)
        self.returns = np.zeros((self.T, self.W, self.N), dtype=np.float32)
        self.ptr = 0

    def reset(self) -> None:
        self.ptr = 0
        self.has_bootstrap.fill(False)

    def add(
        self,
        obs: np.ndarray,
        state: np.ndarray,
        actions: np.ndarray,
        action_masks: np.ndarray,
        log_probs: np.ndarray,
        rewards: np.ndarray,
        values: np.ndarray,
        dones: np.ndarray,
        truncs: np.ndarray,
        bootstrap_values: np.ndarray | None = None,
        has_bootstrap: np.ndarray | None = None,
    ) -> None:
        t = self.ptr
        self.obs[t] = obs
        self.state[t] = state
        self.actions[t] = actions
        self.action_masks[t] = action_masks
        self.log_probs[t] = log_probs
        self.rewards[t] = rewards
        self.values[t] = values
        self.dones[t] = dones
        self.truncs[t] = truncs
        if bootstrap_values is not None and has_bootstrap is not None:
            self.bootstrap_values[t] = bootstrap_values
            self.has_bootstrap[t] = has_bootstrap
        self.ptr += 1

    def compute_gae(
        self,
        last_values: np.ndarray,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
    ) -> None:
        """Compute GAE advantages and returns, bootstrapping on time-limit truncations."""
        assert self.ptr == self.T, f"Buffer not full: {self.ptr} != {self.T}"
        last_gae = np.zeros((self.W, self.N), dtype=np.float32)

        for t in reversed(range(self.T)):
            if t == self.T - 1:
                default_next = last_values
            else:
                default_next = self.values[t + 1]

            next_vals = default_next.copy()
            for w in range(self.W):
                if self.dones[t, w]:
                    next_vals[w] = 0.0
                elif self.truncs[t, w]:
                    if not self.has_bootstrap[t, w]:
                        raise ValueError(f"Truncation at t={t}, w={w} missing bootstrap value.")
                    # Time-limit truncation: bootstrap value from truncated next state
                    next_vals[w] = self.bootstrap_values[t, w]

            non_terminal = (~(self.dones[t] | self.truncs[t])).astype(np.float32)[:, None]
            delta = self.rewards[t] + gamma * next_vals - self.values[t]
            last_gae = delta + gamma * gae_lambda * non_terminal * last_gae
            self.advantages[t] = last_gae
            self.returns[t] = self.advantages[t] + self.values[t]
