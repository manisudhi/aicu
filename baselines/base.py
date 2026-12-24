"""Abstract controller interface (Fixed Contract #4)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class BaseController(ABC):
    """Common interface for rule-based baselines and RL policies."""

    name: str = "base"

    @abstractmethod
    def reset(self) -> None:
        """Reset any internal controller state at episode start."""

    @abstractmethod
    def act(self, obs: dict[str, Any], info: dict[str, Any]) -> dict[str, int]:
        """Return {junction_id: phase_idx} for all 6 junctions."""
