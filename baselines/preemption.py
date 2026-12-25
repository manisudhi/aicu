"""Rule-based ambulance preemption wrapper around any BaseController."""

from __future__ import annotations

from typing import Any

from baselines.base import BaseController
from baselines.emergency import EmergencyConfig, EmergencyScheduler
from env.config import JUNCTIONS, MAX_GREEN, MIN_PREEMPT_GREEN, NUM_PHASES


APPROACH_ALL_PHASE: dict[str, int] = {"N": 4, "E": 5, "S": 6, "W": 7}


def movement_to_phase(approach: str, movement: str, single_approach: bool = False) -> int:
    if single_approach and approach in APPROACH_ALL_PHASE:
        return APPROACH_ALL_PHASE[approach]
    if approach in ("E", "W"):
        return 2 if movement == "right" else 0
    if approach in ("N", "S"):
        return 3 if movement == "right" else 1
    raise ValueError(f"Unknown approach '{approach}'.")


class PreemptionWrapper(BaseController):
    """Wraps any BaseController with rule-based ambulance green-wave preemption.

    Obeys yellow, all-red, and min_green via info['action_mask'], and uses
    env.set_preemption(jid, True/False) solely to allow holding past max_green
    while an ambulance is approaching below eta_threshold.
    """

    def __init__(
        self,
        inner: BaseController,
        env: Any | None = None,
        eta_threshold: float = 15.0,
        name: str | None = None,
        use_scheduler: bool = False,
        scheduler_config: EmergencyConfig | None = None,
    ) -> None:
        if getattr(inner, "uses_sumo_actuated", False):
            raise ValueError(
                "PreemptionWrapper cannot wrap ActuatedController because SUMO's actuated "
                "program ignores Python phase actions."
            )
        self.inner = inner
        self.env = env
        self.eta_threshold = float(eta_threshold)
        self.name = name or f"{getattr(inner, 'name', 'policy')}_preempt"
        self.uses_sumo_actuated = False
        self.use_scheduler = bool(use_scheduler)
        self.scheduler = (
            EmergencyScheduler(
                config=scheduler_config or EmergencyConfig(eta_threshold_sec=self.eta_threshold)
            )
            if self.use_scheduler
            else None
        )
        self._active_overrides: dict[str, dict[str, Any]] = {}

    def bind_env(self, env: Any | None) -> None:
        self.env = env

    @property
    def active_junctions(self) -> list[str]:
        return sorted(self._active_overrides.keys())

    @property
    def active_details(self) -> dict[str, dict[str, Any]]:
        return dict(self._active_overrides)

    def release_all(self) -> None:
        if self.env is not None:
            for jid in JUNCTIONS:
                self.env.set_preemption(jid, False)
        self._active_overrides.clear()
        if self.scheduler is not None:
            self.scheduler.reset()

    def reset(self) -> None:
        self.inner.reset()
        self.release_all()

    def act(self, obs: dict[str, Any], info: dict[str, Any]) -> dict[str, int]:
        ambulances = info.get("ambulances", [])
        masks = info.get("action_mask", {})
        cur_phases = info.get("current_phase", {})
        time_in_phase = info.get("time_in_phase", {})

        # Use centralized multi-ambulance scheduler when opted in
        if self.scheduler is not None:
            new_overrides = self.scheduler.schedule_step(self.env, float(info.get("t", 0.0)), info)
            adjusted_masks = {
                jid: list(masks.get(jid, [True] * NUM_PHASES)) for jid in JUNCTIONS
            }
            for jid in JUNCTIONS:
                cur = int(cur_phases.get(jid, 0))
                t_in = float(time_in_phase.get(jid, 0.0))
                if jid in new_overrides:
                    if self.env is not None:
                        self.env.set_preemption(jid, True)
                        if t_in >= float(MIN_PREEMPT_GREEN):
                            adjusted_masks[jid] = [True] * NUM_PHASES
                elif jid in self._active_overrides and self.env is not None:
                    self.env.set_preemption(jid, False)
                    if t_in >= float(MAX_GREEN):
                        adjusted_masks[jid] = [i != cur for i in range(NUM_PHASES)]
            self._active_overrides = new_overrides
            adjusted_info = dict(info)
            adjusted_info["action_mask"] = adjusted_masks
            actions = dict(self.inner.act(obs, adjusted_info))
            for jid, ov in new_overrides.items():
                desired = int(ov["desired_phase"])
                mask = adjusted_masks[jid]
                cur = int(cur_phases.get(jid, 0))
                actions[jid] = desired if mask[desired] else (cur if mask[cur] else mask.index(True))
            return actions

        # Legacy mode: select smallest-ETA approaching ambulance below threshold per junction
        nearest_by_j: dict[str, dict[str, Any]] = {}
        for amb in ambulances:
            jid = amb.get("next_junction")
            eta = float(amb.get("eta", float("inf")))
            if jid not in JUNCTIONS or eta > self.eta_threshold:
                continue
            prev = nearest_by_j.get(jid)
            if prev is None or eta < float(prev.get("eta", float("inf"))):
                nearest_by_j[jid] = amb

        # Update env.set_preemption before adjusting local masks for inner policy
        adjusted_masks: dict[str, list[bool]] = {
            jid: list(masks.get(jid, [True] * NUM_PHASES)) for jid in JUNCTIONS
        }
        new_overrides: dict[str, dict[str, Any]] = {}

        for jid in JUNCTIONS:
            amb = nearest_by_j.get(jid)
            cur = int(cur_phases.get(jid, 0))
            t_in = float(time_in_phase.get(jid, 0.0))

            if amb is not None:
                desired = movement_to_phase(str(amb["approach"]), str(amb["movement"]))
                new_overrides[jid] = {
                    "ambulance_id": amb.get("id", ""),
                    "eta": float(amb["eta"]),
                    "desired_phase": desired,
                }
                if self.env is not None:
                    self.env.set_preemption(jid, True)
                    if t_in >= float(MIN_PREEMPT_GREEN):
                        adjusted_masks[jid] = [True] * NUM_PHASES
            else:
                if jid in self._active_overrides and self.env is not None:
                    self.env.set_preemption(jid, False)
                    # Mirror max_green release on the mask passed to inner so it won't pick stale cur
                    if t_in >= float(MAX_GREEN):
                        adjusted_masks[jid] = [i != cur for i in range(NUM_PHASES)]

        self._active_overrides = new_overrides

        adjusted_info = dict(info)
        adjusted_info["action_mask"] = adjusted_masks
        actions = dict(self.inner.act(obs, adjusted_info))

        for jid, ov in new_overrides.items():
            desired = int(ov["desired_phase"])
            mask = adjusted_masks[jid]
            cur = int(cur_phases.get(jid, 0))
            if mask[desired]:
                actions[jid] = desired
            elif mask[cur]:
                actions[jid] = cur
            else:
                actions[jid] = mask.index(True)

        return actions
