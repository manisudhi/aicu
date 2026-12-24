"""Max-pressure signal controller (upstream minus downstream pressure per phase)."""

from __future__ import annotations

from typing import Any

from baselines.base import BaseController
from env.config import APPROACH_ORDER, JUNCTIONS, NUM_PHASES


class MaxPressureController(BaseController):
    """Selects the valid phase maximizing upstream minus downstream pressure.

    Uses ``info["phase_pressure"]`` computed from exact SUMO movement queues when
    available, with a fallback estimate directly from ``obs`` if called standalone.
    """

    name: str = "maxpressure"

    def reset(self) -> None:
        return None

    @staticmethod
    def _estimate_from_obs(obs_vec: Any) -> list[float]:
        # Fallback reading directly from observation layout (OBS_DIM = 107)
        # Approaches N=0, E=1, S=2, W=3; each 14 floats.
        # Zone 0-25 occ at +1, zone 25-75 occ at +4, zone 75-150 occ at +7, right occ at +10.
        # Downstream occ (N, E, S, W) at indices 56, 57, 58, 59.
        up_tl: dict[str, float] = {}
        up_r: dict[str, float] = {}
        for i, d in enumerate(APPROACH_ORDER):
            base = i * 14
            total_occ = float(obs_vec[base + 1] + obs_vec[base + 4] + obs_vec[base + 7])
            right_occ = float(obs_vec[base + 10])
            up_r[d] = right_occ
            up_tl[d] = max(0.0, total_occ - right_occ)

        dn = {d: float(obs_vec[56 + i]) for i, d in enumerate(APPROACH_ORDER)}
        return [
            (up_tl["E"] + up_tl["W"]) - 0.5 * (dn["E"] + dn["W"] + dn["N"] + dn["S"]),
            (up_tl["N"] + up_tl["S"]) - 0.5 * (dn["N"] + dn["S"] + dn["E"] + dn["W"]),
            (up_r["E"] + up_r["W"]) - 0.5 * (dn["N"] + dn["S"]),
            (up_r["N"] + up_r["S"]) - 0.5 * (dn["E"] + dn["W"]),
        ]

    def act(self, obs: dict[str, Any], info: dict[str, Any]) -> dict[str, int]:
        masks = info.get("action_mask", {})
        cur_phases = info.get("current_phase", {})
        phase_pressures = info.get("phase_pressure")
        actions: dict[str, int] = {}

        for jid in JUNCTIONS:
            mask = masks.get(jid, [True] * NUM_PHASES)
            cur = int(cur_phases.get(jid, 0))
            if phase_pressures is not None and jid in phase_pressures:
                scores = phase_pressures[jid]
            else:
                scores = self._estimate_from_obs(obs[jid])

            best_p = None
            best_score = float("-inf")
            for p in range(NUM_PHASES):
                if not mask[p]:
                    continue
                sc = float(scores[p])
                # Slight tie-break preference for keeping the current phase
                if p == cur:
                    sc += 1e-6
                if sc > best_score:
                    best_score = sc
                    best_p = p
            actions[jid] = int(best_p if best_p is not None else mask.index(True))
        return actions
