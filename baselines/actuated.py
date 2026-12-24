"""Actuated signal controller backed by SUMO's native actuated TLS program."""

from __future__ import annotations

from typing import Any

from baselines.base import BaseController
from env.config import JUNCTIONS, NUM_PHASES


class ActuatedController(BaseController):
    """Wrapper for SUMO's built-in actuated TLS logic with identical 4 phases.

    Call ``env.set_sumo_actuated(True)`` while this controller is active and
    ``env.set_sumo_actuated(False)`` when switching back to another controller.
    """

    name: str = "actuated"
    uses_sumo_actuated: bool = True

    def __init__(self) -> None:
        self._active = False

    def reset(self) -> None:
        self._active = True

    def act(self, obs: dict[str, Any], info: dict[str, Any]) -> dict[str, int]:
        cur_phases = info.get("current_phase", {})
        masks = info.get("action_mask", {})
        actions: dict[str, int] = {}
        for jid in JUNCTIONS:
            cur = int(cur_phases.get(jid, 0))
            mask = masks.get(jid, [True] * NUM_PHASES)
            actions[jid] = cur if mask[cur] else mask.index(True)
        return actions
