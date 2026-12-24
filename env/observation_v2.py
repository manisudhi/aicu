"""Opt-in v2 multi-ambulance observation builder (OBS_DIM_V2=131, STATE_DIM_V2=800).

The existing v1 observation (OBS_DIM=107, STATE_DIM=656) and all trained v1 checkpoints
(checkpoints/*_best.pt) remain 100% untouched and backward-compatible.

v2 adds 6 emergency-aware features per approach (N, E, S, W => +24 dims):
  +0: ambulance count on approach (norm by 4.0)
  +1: 2nd-nearest ambulance ETA (norm by 60.0; 0.0 when masked out by +2)
  +2: has_second_ambulance binary mask (1.0 if >= 2 ambulances on approach else 0.0)
  +3: max ambulance waiting time on approach (norm by 60.0)
  +4: ambulance blocked flag on approach (1.0 if any ambulance on approach is blocked else 0.0)
  +5: emergency priority active flag for nearest ambulance on approach (0.0 or 1.0)
"""

from __future__ import annotations

from typing import Any

import numpy as np

from env.config import (
    APPROACH_ORDER,
    JUNCTIONS,
    NORM_AMBULANCE_ETA_SEC,
    NUM_INTERNAL_LINKS,
    OBS_DIM,
)

OBS_V2_EXTRA_PER_APPROACH: int = 6
OBS_DIM_V2: int = OBS_DIM + len(APPROACH_ORDER) * OBS_V2_EXTRA_PER_APPROACH  # 107 + 24 = 131
STATE_DIM_V2: int = len(JUNCTIONS) * OBS_DIM_V2 + NUM_INTERNAL_LINKS  # 6*131 + 14 = 800
NORM_AMB_COUNT: float = 4.0
NORM_AMB_WAIT_SEC: float = 60.0


def _clip01(x: float) -> float:
    return 0.0 if x <= 0.0 else 1.0 if x >= 1.0 else float(x)


def upgrade_obs_to_v2(
    obs_v1: dict[str, np.ndarray],
    ambulances_info: list[dict[str, Any]],
    registry_records: dict[str, Any] | None = None,
    active_preempt_junctions: set[str] | None = None,
) -> dict[str, np.ndarray]:
    """Extend v1 obs dicts (107,) to v2 obs dicts (131,) with explicit zero+mask missing values."""
    by_j_app: dict[tuple[str, str], list[dict[str, Any]]] = {
        (j, d): [] for j in JUNCTIONS for d in APPROACH_ORDER
    }
    for amb in ambulances_info:
        jid = str(amb.get("next_junction", ""))
        app = str(amb.get("approach", ""))
        if (jid, app) in by_j_app:
            by_j_app[(jid, app)].append(amb)

    recs = registry_records or {}
    preempt_js = active_preempt_junctions or set()
    out: dict[str, np.ndarray] = {}

    for jid in JUNCTIONS:
        base = np.asarray(obs_v1[jid], dtype=np.float32)
        assert base.shape == (OBS_DIM,), f"Expected v1 obs ({OBS_DIM},), got {base.shape}"
        vec = np.zeros(OBS_DIM_V2, dtype=np.float32)
        vec[:OBS_DIM] = base
        offset = OBS_DIM
        for app_dir in APPROACH_ORDER:
            ambs = sorted(by_j_app[(jid, app_dir)], key=lambda a: float(a.get("eta", 999.0)))
            cnt = len(ambs)
            vec[offset] = _clip01(cnt / NORM_AMB_COUNT)
            if cnt >= 2:
                eta2 = float(ambs[1].get("eta", NORM_AMBULANCE_ETA_SEC))
                vec[offset + 1] = _clip01(eta2 / NORM_AMBULANCE_ETA_SEC)
                vec[offset + 2] = 1.0  # mask: 2nd ambulance present
            else:
                vec[offset + 1] = 0.0  # unambiguous zero when masked
                vec[offset + 2] = 0.0
            max_wait = 0.0
            any_blocked = 0.0
            has_prio = 0.0
            for a in ambs:
                aid = str(a.get("id", ""))
                rec = recs.get(aid)
                if rec is not None:
                    max_wait = max(max_wait, float(getattr(rec, "waiting_time", 0.0)))
                    if getattr(rec, "blocked", False):
                        any_blocked = 1.0
                    if getattr(rec, "received_priority", False):
                        has_prio = 1.0
                elif jid in preempt_js:
                    has_prio = 1.0
            vec[offset + 3] = _clip01(max_wait / NORM_AMB_WAIT_SEC)
            vec[offset + 4] = any_blocked
            vec[offset + 5] = has_prio
            offset += OBS_V2_EXTRA_PER_APPROACH
        np.nan_to_num(vec, copy=False, nan=0.0, posinf=1.0, neginf=0.0)
        out[jid] = vec
    return out


def build_state_v2(obs_v2: dict[str, np.ndarray], state_v1: np.ndarray) -> np.ndarray:
    """Assemble STATE_DIM_V2 (800,) from v2 obs and the 14 internal link occupancies of state_v1."""
    out = np.zeros(STATE_DIM_V2, dtype=np.float32)
    off = 0
    for jid in JUNCTIONS:
        out[off : off + OBS_DIM_V2] = obs_v2[jid]
        off += OBS_DIM_V2
    out[off : off + NUM_INTERNAL_LINKS] = state_v1[-NUM_INTERNAL_LINKS:]
    return out
