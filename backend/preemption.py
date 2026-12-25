"""Upgraded LiveEngine preemption wrapper backed by EmergencyScheduler (FSM + compatibility + blockage)."""

from __future__ import annotations

from typing import Any

from baselines.base import BaseController
from baselines.emergency import (
    EmergencyConfig,
    EmergencyRegistry,
    EmergencyScheduler,
    movement_to_phase,
)
from env.config import JUNCTIONS, MAX_GREEN, MIN_PREEMPT_GREEN, NUM_PHASES

__all__ = ["AmbulanceTracker", "LivePreemptionWrapper", "movement_to_phase"]


class AmbulanceTracker:
    """Backward-compatible wrapper around EmergencyRegistry for live UI telemetry."""

    def __init__(
        self,
        stall_speed_threshold: float = 0.5,
        min_progress_m: float = 2.0,
        stall_timeout_sec: float = 12.0,
        cooldown_sec: float = 10.0,
    ) -> None:
        self.cfg = EmergencyConfig(
            stall_speed_threshold=float(stall_speed_threshold),
            min_progress_m=float(min_progress_m),
            stall_timeout_sec=float(stall_timeout_sec),
            blocked_amb_cooldown_sec=float(cooldown_sec),
        )
        self.registry = EmergencyRegistry(config=self.cfg)
        self._last_telemetry: list[dict[str, Any]] = []

    def reset(self) -> None:
        self.registry.reset()
        self._last_telemetry.clear()

    def update_from_env(
        self,
        env: Any | None,
        sim_time: float,
        ambulances_info: list[dict[str, Any]],
        preempted_amb_ids: set[str] | None = None,
    ) -> tuple[list[dict[str, Any]], dict[tuple[str, str], bool], dict[str, float]]:
        outgoing_occ = getattr(env, "_last_outgoing_occ", None) if env is not None else None
        records = self.registry.update(env, sim_time, ambulances_info, outgoing_occ)
        p_ids = preempted_amb_ids or set()
        stalled_pairs: dict[tuple[str, str], bool] = {}
        wait_by_id: dict[str, float] = {}
        telemetry: list[dict[str, Any]] = []

        for vid in sorted(records.keys()):
            rec = records[vid]
            if vid in p_ids and not rec.blocked:
                rec.received_priority = True
            t_row = rec.to_telemetry()
            telemetry.append(t_row)
            wait_by_id[vid] = round(float(rec.waiting_time), 1)
            if rec.next_junction:
                stalled_pairs[(vid, rec.next_junction)] = bool(rec.blocked)

        self._last_telemetry = telemetry
        return telemetry, stalled_pairs, wait_by_id

    @property
    def telemetry(self) -> list[dict[str, Any]]:
        return list(self._last_telemetry)


class LivePreemptionWrapper(BaseController):
    """Safety-bounded multi-ambulance preemption controller for live backend & eval.

    Fixes the prior LiveEngine performance regression by replacing the global
    12 s post-clear junction cooldown with:
      1. Zero cooldown on normal ``cleared`` release so waiting ambulances proceed immediately.
      2. Per-(ambulance, junction) cooldown for blocked/spillback vehicles so healthy
         ambulances on unblocked compatible/conflicting movements are never starved.
      3. Cross-street fairness cooldown ONLY after hitting ``max_hold_sec``.
      4. SUMO <request foes>-verified compatible movement grouping and explicit safety FSM.
    """

    def __init__(
        self,
        inner: BaseController,
        env: Any | None = None,
        config: EmergencyConfig | None = None,
        eta_threshold: float | None = None,
        max_hold_sec: float | None = None,
        stall_timeout_sec: float | None = None,
        cooldown_sec: float | None = None,
        spillback_occ_threshold: float | None = None,
        name: str | None = None,
    ) -> None:
        self.inner = inner
        self.env = env
        self.name = name or f"{getattr(inner, 'name', 'policy')}_preempt"
        self.uses_sumo_actuated = bool(getattr(inner, "uses_sumo_actuated", False))

        base_cfg = config or EmergencyConfig()
        self.cfg = EmergencyConfig(
            eta_threshold_sec=base_cfg.eta_threshold_sec if eta_threshold is None else float(eta_threshold),
            max_hold_sec=base_cfg.max_hold_sec if max_hold_sec is None else float(max_hold_sec),
            max_hold_cooldown_sec=base_cfg.max_hold_cooldown_sec if cooldown_sec is None else float(cooldown_sec),
            cleared_cooldown_sec=base_cfg.cleared_cooldown_sec,
            blocked_amb_cooldown_sec=base_cfg.blocked_amb_cooldown_sec if cooldown_sec is None else float(cooldown_sec),
            stall_speed_threshold=base_cfg.stall_speed_threshold,
            min_progress_m=base_cfg.min_progress_m,
            stall_timeout_sec=base_cfg.stall_timeout_sec if stall_timeout_sec is None else float(stall_timeout_sec),
            spillback_occ_threshold=(
                base_cfg.spillback_occ_threshold
                if spillback_occ_threshold is None
                else float(spillback_occ_threshold)
            ),
            spillback_dist_guard_m=base_cfg.spillback_dist_guard_m,
            large_vehicle_len_m=base_cfg.large_vehicle_len_m,
            leader_lookahead_m=base_cfg.leader_lookahead_m,
            starvation_wait_sec=base_cfg.starvation_wait_sec,
            reroute_enabled=base_cfg.reroute_enabled,
            max_reroute_attempts=base_cfg.max_reroute_attempts,
            w_urgency=base_cfg.w_urgency,
            w_inv_eta=base_cfg.w_inv_eta,
            w_wait=base_cfg.w_wait,
            w_wait_cap_sec=base_cfg.w_wait_cap_sec,
            w_dist=base_cfg.w_dist,
            w_sticky=base_cfg.w_sticky,
            w_starvation_boost=base_cfg.w_starvation_boost,
            w_blocked_penalty=base_cfg.w_blocked_penalty,
            w_compatible_bonus=base_cfg.w_compatible_bonus,
        )
        self.scheduler = EmergencyScheduler(config=self.cfg)
        self.tracker = _RegistryTrackerAdapter(self.scheduler.registry)
        self._active_overrides: dict[str, dict[str, Any]] = {}
        self._last_sim_time: float = 0.0

    def bind_env(self, env: Any | None) -> None:
        self.env = env

    @property
    def active_junctions(self) -> list[str]:
        return sorted(self._active_overrides.keys())

    @property
    def preempted_junctions_details(self) -> list[dict[str, Any]]:
        return self.scheduler.preempted_junctions_details(self._last_sim_time)

    @property
    def ambulance_telemetry(self) -> list[dict[str, Any]]:
        return self.scheduler.registry.telemetry()

    @property
    def stall_releases(self) -> int:
        return self.scheduler.stall_releases

    @property
    def max_hold_releases(self) -> int:
        return self.scheduler.max_hold_releases

    @property
    def spillback_releases(self) -> int:
        return self.scheduler.spillback_releases

    @property
    def cleared_releases(self) -> int:
        return self.scheduler.cleared_releases

    @property
    def total_junction_steps(self) -> int:
        return self.scheduler.total_junction_steps

    @property
    def preempted_junction_steps(self) -> int:
        return self.scheduler.preempted_junction_steps

    def diagnostics(self) -> dict[str, Any]:
        return self.scheduler.diagnostics()

    def reset_preemption_state(self) -> None:
        if self.env is not None:
            for jid in JUNCTIONS:
                self.env.set_preemption(jid, False)
        self._active_overrides.clear()
        self._last_sim_time = 0.0
        self.scheduler.reset()

    def release_all(self) -> None:
        self.reset_preemption_state()

    def reset(self) -> None:
        self.inner.reset()
        self.reset_preemption_state()

    def act(self, obs: dict[str, Any], info: dict[str, Any]) -> dict[str, int]:
        sim_time = float(info.get("t", 0.0))
        self._last_sim_time = sim_time
        masks = info.get("action_mask", {})
        cur_phases = info.get("current_phase", {})
        time_in_phase = info.get("time_in_phase", {})

        new_overrides = self.scheduler.schedule_step(self.env, sim_time, info)

        adjusted_masks: dict[str, list[bool]] = {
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
            elif jid in self._active_overrides:
                if self.env is not None:
                    self.env.set_preemption(jid, False)
                    if t_in >= float(MAX_GREEN):
                        adjusted_masks[jid] = [i != cur for i in range(NUM_PHASES)]

        self._active_overrides = new_overrides

        adjusted_info = dict(info)
        adjusted_info["action_mask"] = adjusted_masks
        actions = dict(self.inner.act(obs, adjusted_info))

        for jid, ov in new_overrides.items():
            desired = int(ov["phase_id"])
            mask = adjusted_masks[jid]
            cur = int(cur_phases.get(jid, 0))
            if mask[desired]:
                actions[jid] = desired
            elif mask[cur]:
                actions[jid] = cur
            else:
                actions[jid] = mask.index(True)

        return actions


class _RegistryTrackerAdapter:
    """Thin adapter so sim_process.py can read registry telemetry cleanly without double-updating."""

    def __init__(self, registry: EmergencyRegistry) -> None:
        self._registry = registry

    def update_from_env(
        self,
        env: Any | None,
        sim_time: float,
        ambulances_info: list[dict[str, Any]],
        preempted_amb_ids: set[str] | None = None,
    ) -> tuple[list[dict[str, Any]], dict[tuple[str, str], bool], dict[str, float]]:
        outgoing_occ = getattr(env, "_last_outgoing_occ", None) if env is not None else None
        records = self._registry.update(env, sim_time, ambulances_info, outgoing_occ)
        p_ids = preempted_amb_ids or set()
        telemetry: list[dict[str, Any]] = []
        stalled: dict[tuple[str, str], bool] = {}
        waits: dict[str, float] = {}
        for vid in sorted(records.keys()):
            rec = records[vid]
            if vid in p_ids and not rec.blocked:
                rec.received_priority = True
            telemetry.append(rec.to_telemetry())
            waits[vid] = round(float(rec.waiting_time), 1)
            if rec.next_junction:
                stalled[(vid, rec.next_junction)] = bool(rec.blocked)
        return telemetry, stalled, waits

    @property
    def telemetry(self) -> list[dict[str, Any]]:
        return self._registry.telemetry()
