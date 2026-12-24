"""Running observation, state, and return normalizers (Welford parallel update)."""

from __future__ import annotations

import numpy as np
import torch


class RunningMeanStd:
    """Tracks running mean and variance with NumPy arrays and safe torch export."""

    def __init__(self, shape: tuple[int, ...] = (), epsilon: float = 1e-4) -> None:
        self.mean = np.zeros(shape, dtype=np.float64)
        self.var = np.ones(shape, dtype=np.float64)
        self.count = float(epsilon)
        self.shape = tuple(shape)

    def update(self, x: np.ndarray) -> None:
        arr = np.asarray(x, dtype=np.float64)
        if arr.size == 0:
            return
        if self.shape == ():
            arr = arr.reshape(-1)
            batch_mean = np.mean(arr)
            batch_var = np.var(arr)
            batch_count = float(arr.shape[0])
        else:
            arr = arr.reshape(-1, *self.shape)
            batch_mean = np.mean(arr, axis=0)
            batch_var = np.var(arr, axis=0)
            batch_count = float(arr.shape[0])
        self._update_from_moments(batch_mean, batch_var, batch_count)

    def _update_from_moments(
        self, batch_mean: np.ndarray | float, batch_var: np.ndarray | float, batch_count: float
    ) -> None:
        delta = batch_mean - self.mean
        tot_count = self.count + batch_count
        new_mean = self.mean + delta * (batch_count / tot_count)
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + (delta ** 2) * (self.count * batch_count / tot_count)
        new_var = m2 / tot_count
        self.mean = new_mean
        self.var = np.maximum(new_var, 1e-8)
        self.count = float(tot_count)

    def normalize(self, x: np.ndarray, clip: float | None = 10.0) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float32)
        mean = self.mean.astype(np.float32)
        std = np.sqrt(self.var.astype(np.float32) + 1e-8)
        out = (arr - mean) / std
        if clip is not None and clip > 0.0:
            out = np.clip(out, -clip, clip)
            return np.nan_to_num(out, nan=0.0, posinf=clip, neginf=-clip).astype(np.float32)
        return np.nan_to_num(out, nan=0.0).astype(np.float32)

    def state_dict(self) -> dict[str, torch.Tensor | float]:
        """Export only plain tensors and floats (compatible with torch.load weights_only=True)."""
        return {
            "mean": torch.tensor(self.mean, dtype=torch.float32),
            "var": torch.tensor(self.var, dtype=torch.float32),
            "count": float(self.count),
        }

    def load_state_dict(self, state: dict) -> None:
        mean = state["mean"]
        var = state["var"]
        self.mean = (mean.detach().cpu().numpy() if isinstance(mean, torch.Tensor) else np.asarray(mean)).astype(np.float64).reshape(self.shape)
        self.var = np.maximum(
            (var.detach().cpu().numpy() if isinstance(var, torch.Tensor) else np.asarray(var)).astype(np.float64).reshape(self.shape),
            1e-8,
        )
        self.count = float(state["count"])
