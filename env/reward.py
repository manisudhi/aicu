"""Per-junction reward computation with separate term breakdown and neighbor mixing."""

from __future__ import annotations

from env.config import (
    AMBULANCE_DELAY_WEIGHT,
    AMBULANCE_ETA_PROGRESS_WEIGHT,
    APPROACH_ORDER,
    BACKLOG_PENALTY,
    BOX_BLOCK_PENALTY,
    HALT_SPEED_THRESHOLD,
    JUNCTIONS,
    REWARD_MIX_BETA,
    REWARD_SCALE,
    SPILLBACK_OCC_THRESHOLD,
    SPILLBACK_PENALTY,
    STARVATION_PENALTY,
    STARVATION_SCALE_SEC,
    STARVATION_WAIT_THRESHOLD,
    SWITCH_COST,
)
from env.observation import VehicleSample, compute_vehicle_dist_and_approach


def init_reward_accumulators() -> dict[str, dict[str, float]]:
    return {
        jid: {
            "delay": 0.0,
            "ambulance_delay": 0.0,
            "ambulance_progress": 0.0,
            "box_block": 0.0,
            "spillback": 0.0,
            "backlog": 0.0,
            "starvation": 0.0,
            "switch_cost": 0.0,
        }
        for jid in JUNCTIONS
    }


def accumulate_second_rewards(
    acc: dict[str, dict[str, float]],
    dt: float,
    vehicles: list[VehicleSample],
    edge_to_approach: dict[str, tuple[str, str, bool, float, float]],
    internal_edge_to_junction: dict[str, str],
    tls_states: dict[str, str],
    tls_link_out_edges: dict[str, list[str]],
    outgoing_occ: dict[str, float],
    pending_by_junction: dict[str, int],
    prev_amb_eta: dict[str, tuple[str, float]],
) -> dict[str, tuple[str, float]]:
    """Accumulate one SUMO second of reward components into `acc`.

    Each vehicle on an incoming edge or inside a junction box is assigned to
    exactly one junction and counted once.
    """
    seen_vehicle: set[str] = set()
    curr_amb_eta: dict[str, tuple[str, float]] = {}

    for v in vehicles:
        if v.vid in seen_vehicle:
            continue

        jid: str | None = None
        dist = 0.0
        in_box = False

        if v.edge_id.startswith(":"):
            jid = internal_edge_to_junction.get(v.edge_id)
            in_box = True
        else:
            mapped = compute_vehicle_dist_and_approach(v, edge_to_approach)
            if mapped is not None:
                jid, _, dist = mapped

        if jid is None:
            continue

        seen_vehicle.add(v.vid)
        fs = max(v.free_speed, 1.0)
        delay_frac = 1.0 - (v.speed / fs)
        if delay_frac < 0.0:
            delay_frac = 0.0
        elif delay_frac > 1.0:
            delay_frac = 1.0

        # Non-ambulance passenger delay (negative reward)
        if not v.is_ambulance:
            acc[jid]["delay"] -= v.passengers * delay_frac * dt
        else:
            acc[jid]["ambulance_delay"] -= AMBULANCE_DELAY_WEIGHT * delay_frac * dt
            if not in_box:
                eta = dist / max(v.speed, fs * 0.5, 5.0)
                curr_amb_eta[v.vid] = (jid, eta)
                prev = prev_amb_eta.get(v.vid)
                if prev is not None and prev[0] == jid:
                    progress = max(-2.0, min(2.0, prev[1] - eta))
                    if progress > 0.0:
                        acc[jid]["ambulance_progress"] += (
                            AMBULANCE_ETA_PROGRESS_WEIGHT * progress
                        )

        # Halted inside junction box penalty
        if in_box and v.speed < HALT_SPEED_THRESHOLD:
            acc[jid]["box_block"] -= BOX_BLOCK_PENALTY * dt

        # Convex starvation penalty above threshold
        if not in_box and v.waiting_time > STARVATION_WAIT_THRESHOLD:
            excess = (v.waiting_time - STARVATION_WAIT_THRESHOLD) / STARVATION_SCALE_SEC
            acc[jid]["starvation"] -= STARVATION_PENALTY * (excess ** 2) * dt

    # Green toward a near-full exit link (>= 85% occupancy)
    for jid in JUNCTIONS:
        state = tls_states[jid]
        link_outs = tls_link_out_edges[jid]
        congested_green = 0
        seen_out: set[str] = set()
        for ch, out_edge in zip(state, link_outs):
            if ch in ("G", "g") and out_edge not in seen_out:
                if outgoing_occ.get(out_edge, 0.0) >= SPILLBACK_OCC_THRESHOLD:
                    congested_green += 1
                    seen_out.add(out_edge)
        if congested_green > 0:
            acc[jid]["spillback"] -= SPILLBACK_PENALTY * congested_green * dt

        # Vehicles waiting to be inserted at this junction's entry roads
        pending_cnt = pending_by_junction.get(jid, 0)
        if pending_cnt > 0:
            acc[jid]["backlog"] -= BACKLOG_PENALTY * pending_cnt * dt

    return curr_amb_eta


def finalize_step_rewards(
    acc: dict[str, dict[str, float]],
    switched: dict[str, bool],
    neighbors: dict[str, dict[str, str | None]],
    junction_approaches: dict[str, dict[str, dict]],
    link_pax: dict[str, float],
    beta: float = REWARD_MIX_BETA,
    reward_mode: str = "mixed",
    scale: float = REWARD_SCALE,
) -> tuple[dict[str, float], dict[str, float], dict[str, dict[str, float]]]:
    """Scale, mix neighbor rewards, and return (rewards, local_rewards, reward_terms)."""
    local_rewards: dict[str, float] = {}
    reward_terms: dict[str, dict[str, float]] = {}

    for jid in JUNCTIONS:
        t = acc[jid]
        if switched.get(jid, False):
            t["switch_cost"] -= SWITCH_COST
        raw_total = sum(t.values())
        local_r = raw_total / scale
        local_rewards[jid] = float(local_r)
        reward_terms[jid] = {k: float(v / scale) for k, v in t.items()}
        reward_terms[jid]["raw_total"] = float(raw_total)
        reward_terms[jid]["local_reward"] = float(local_r)

    if reward_mode == "local":
        mixed_rewards = dict(local_rewards)
    elif reward_mode == "global":
        g_val = float(sum(local_rewards.values()) / len(JUNCTIONS))
        mixed_rewards = {jid: g_val for jid in JUNCTIONS}
    else:
        mixed_rewards = {}
        for jid in JUNCTIONS:
            nbr_vals: list[float] = []
            nbr_weights: list[float] = []
            for app_dir in APPROACH_ORDER:
                nbr_id = neighbors[jid][app_dir]
                if nbr_id is None:
                    continue
                in_main = junction_approaches[jid][app_dir]["main_edge"]
                out_main = f"{jid}_to_{nbr_id}"
                flow_w = link_pax.get(in_main, 0.0) + link_pax.get(out_main, 0.0)
                nbr_vals.append(local_rewards[nbr_id])
                nbr_weights.append(flow_w)
            if nbr_vals:
                w_sum = sum(nbr_weights)
                if w_sum > 1e-6:
                    nbr_mean = sum(w * v for w, v in zip(nbr_weights, nbr_vals)) / w_sum
                else:
                    nbr_mean = sum(nbr_vals) / len(nbr_vals)
                mixed_rewards[jid] = float(local_rewards[jid] + beta * nbr_mean)
            else:
                mixed_rewards[jid] = float(local_rewards[jid])

    for jid in JUNCTIONS:
        reward_terms[jid]["mixed_reward"] = float(mixed_rewards[jid])

    return mixed_rewards, local_rewards, reward_terms
