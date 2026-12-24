"""Fixed-time signal controller with tuned cycle splits and offsets."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from baselines.base import BaseController
from env.config import (
    FIXED_TIME_PLAN_PATH,
    JUNCTIONS,
    NUM_PHASES,
    STEP_DURATION,
)


class FixedTimeController(BaseController):
    """Cycles through phases 0->1->2->3 using fixed green durations and offsets."""

    name: str = "fixed"

    def __init__(
        self,
        green_durations: tuple[int, int, int, int] | list[int] | None = None,
        offsets: dict[str, int] | None = None,
        plan_path: Path | None = FIXED_TIME_PLAN_PATH,
    ) -> None:
        if green_durations is not None:
            self.green_durations = [int(d) for d in green_durations]
            self.offsets = {j: int((offsets or {}).get(j, 0)) for j in JUNCTIONS}
        elif plan_path is not None and Path(plan_path).exists():
            data = json.loads(Path(plan_path).read_text(encoding="utf-8"))
            self.green_durations = [int(d) for d in data["green_durations"]]
            self.offsets = {j: int(data.get("offsets", {}).get(j, 0)) for j in JUNCTIONS}
        else:
            self.green_durations = [25, 25, 10, 10]
            self.offsets = {j: 0 for j in JUNCTIONS}

        if len(self.green_durations) != NUM_PHASES:
            raise ValueError(f"Expected {NUM_PHASES} green durations, got {self.green_durations}")

        # Cycle slot length = green_duration + 1 change step (5s yellow+all-red)
        self._phase_slot_durations = [d + STEP_DURATION for d in self.green_durations]
        self._cycle_length = sum(self._phase_slot_durations)
        self._sim_t: dict[str, float] = {j: 0.0 for j in JUNCTIONS}
        self._has_stepped = False

    def reset(self) -> None:
        self._sim_t = {j: float(self.offsets[j]) for j in JUNCTIONS}
        self._has_stepped = False

    def _target_phase(self, jid: str) -> int:
        pos = self._sim_t[jid] % self._cycle_length
        acc = 0.0
        for p, dur in enumerate(self._phase_slot_durations):
            acc += dur
            if pos < acc:
                return p
        return 0

    def act(self, obs: dict[str, Any], info: dict[str, Any]) -> dict[str, int]:
        masks = info.get("action_mask", {})
        cur_phases = info.get("current_phase", {})
        actions: dict[str, int] = {}

        if self._has_stepped:
            for jid in JUNCTIONS:
                self._sim_t[jid] += STEP_DURATION
        self._has_stepped = True

        for jid in JUNCTIONS:
            target = self._target_phase(jid)
            mask = masks.get(jid, [True] * NUM_PHASES)
            cur = int(cur_phases.get(jid, 0))
            if mask[target]:
                actions[jid] = target
            elif mask[cur]:
                actions[jid] = cur
            else:
                actions[jid] = mask.index(True)
        return actions
