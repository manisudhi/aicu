from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from backend.scenario_director import ALL_LIVE_SCENARIOS
from env.config import ALL_SCENARIOS, ROOT


@dataclass(frozen=True)
class ControllerSpec:
    id: str
    label: str
    category: str
    aliases: tuple[str, ...]
    required_paths: tuple[Path, ...]
    preemption: bool
    corridor: bool
    clearance: bool
    sublane_mode: bool | str


_CLEARANCE_PATH = ROOT / "checkpoints" / "phase2" / "clearance.json"

CONTROLLER_SPECS: tuple[ControllerSpec, ...] = (
    ControllerSpec(
        id="fixed",
        label="Fixed-Time",
        category="Baseline",
        aliases=("fixed", "fixed_time"),
        required_paths=(),
        preemption=False,
        corridor=False,
        clearance=False,
        sublane_mode=False,
    ),
    ControllerSpec(
        id="actuated",
        label="Actuated",
        category="Baseline",
        aliases=("actuated",),
        required_paths=(),
        preemption=False,
        corridor=False,
        clearance=False,
        sublane_mode=False,
    ),
    ControllerSpec(
        id="maxpressure",
        label="Max-Pressure",
        category="Baseline",
        aliases=("maxpressure", "max_pressure"),
        required_paths=(),
        preemption=False,
        corridor=False,
        clearance=False,
        sublane_mode=False,
    ),
    ControllerSpec(
        id="ippo",
        label="IPPO",
        category="RL Policy",
        aliases=("ippo",),
        required_paths=(ROOT / "checkpoints" / "ippo_best.pt",),
        preemption=False,
        corridor=False,
        clearance=False,
        sublane_mode=False,
    ),
    ControllerSpec(
        id="ippo_coop",
        label="Coop IPPO",
        category="RL Policy",
        aliases=("ippo_coop",),
        required_paths=(ROOT / "checkpoints" / "ippo_coop_best.pt",),
        preemption=False,
        corridor=False,
        clearance=False,
        sublane_mode=False,
    ),
    ControllerSpec(
        id="mappo",
        label="MAPPO",
        category="RL Policy",
        aliases=("mappo",),
        required_paths=(ROOT / "checkpoints" / "mappo_best.pt",),
        preemption=False,
        corridor=False,
        clearance=False,
        sublane_mode=False,
    ),
    ControllerSpec(
        id="ippo_live",
        label="IPPO + Priority",
        category="RL + Priority",
        aliases=("ippo_live",),
        required_paths=(ROOT / "checkpoints" / "ippo_best.pt",),
        preemption=True,
        corridor=False,
        clearance=False,
        sublane_mode=False,
    ),
    ControllerSpec(
        id="ippo_coop_live",
        label="Coop IPPO + Priority",
        category="RL + Priority",
        aliases=("ippo_coop_live",),
        required_paths=(ROOT / "checkpoints" / "ippo_coop_best.pt",),
        preemption=True,
        corridor=False,
        clearance=False,
        sublane_mode=False,
    ),
    ControllerSpec(
        id="mappo_preempt",
        label="MAPPO + Priority",
        category="RL + Priority",
        aliases=("mappo_preempt", "mappo_preempt_live", "mappo_live"),
        required_paths=(ROOT / "checkpoints" / "mappo_best.pt",),
        preemption=True,
        corridor=False,
        clearance=False,
        sublane_mode=False,
    ),
    ControllerSpec(
        id="p2_ippo_live",
        label="Sublane IPPO + Priority",
        category="Sublane + Priority",
        aliases=("p2_ippo_live",),
        required_paths=(ROOT / "checkpoints" / "phase2" / "ippo_best.pt", _CLEARANCE_PATH),
        preemption=True,
        corridor=False,
        clearance=True,
        sublane_mode=True,
    ),
    ControllerSpec(
        id="p2_ippo_coop_live",
        label="Sublane Coop IPPO + Priority",
        category="Sublane + Priority",
        aliases=("p2_ippo_coop_live",),
        required_paths=(ROOT / "checkpoints" / "phase2" / "ippo_coop_best.pt", _CLEARANCE_PATH),
        preemption=True,
        corridor=False,
        clearance=True,
        sublane_mode=True,
    ),
    ControllerSpec(
        id="p2_mappo_live",
        label="Sublane MAPPO + Priority",
        category="Sublane + Priority",
        aliases=("p2_mappo_live",),
        required_paths=(ROOT / "checkpoints" / "phase2" / "mappo_best.pt", _CLEARANCE_PATH),
        preemption=True,
        corridor=False,
        clearance=True,
        sublane_mode=True,
    ),
    ControllerSpec(
        id="corridor",
        label="IPPO Corridor",
        category="Corridor AI",
        aliases=("corridor", "p3_ippo", "p3_ippo_live"),
        required_paths=(ROOT / "checkpoints" / "phase3" / "ippo_best.pt", _CLEARANCE_PATH),
        preemption=True,
        corridor=True,
        clearance=True,
        sublane_mode="p3",
    ),
    ControllerSpec(
        id="p3_ippo_coop",
        label="Coop IPPO Corridor",
        category="Corridor AI",
        aliases=("p3_ippo_coop",),
        required_paths=(ROOT / "checkpoints" / "phase3" / "ippo_coop_best.pt", _CLEARANCE_PATH),
        preemption=True,
        corridor=True,
        clearance=True,
        sublane_mode="p3",
    ),
    ControllerSpec(
        id="p3_mappo",
        label="MAPPO Corridor",
        category="Corridor AI",
        aliases=("p3_mappo",),
        required_paths=(ROOT / "checkpoints" / "phase3" / "mappo_best.pt", _CLEARANCE_PATH),
        preemption=True,
        corridor=True,
        clearance=True,
        sublane_mode="p3",
    ),
    ControllerSpec(
        id="p4_mappo",
        label="Graph-MAPPO Corridor",
        category="Graph Corridor AI",
        aliases=("p4_mappo",),
        required_paths=(ROOT / "checkpoints" / "phase4" / "mappo_best.pt", _CLEARANCE_PATH),
        preemption=True,
        corridor=True,
        clearance=True,
        sublane_mode="graph",
    ),
    ControllerSpec(
        id="p5_ippo",
        label="Robust IPPO Corridor",
        category="Robust Corridor AI",
        aliases=("p5_ippo",),
        required_paths=(ROOT / "checkpoints" / "phase5" / "ippo_best.pt", _CLEARANCE_PATH),
        preemption=True,
        corridor=True,
        clearance=True,
        sublane_mode="p3",
    ),
    ControllerSpec(
        id="max_pressure_16p",
        label="Max-Pressure (16p)",
        category="V2 Baselines",
        aliases=("max_pressure_16p",),
        required_paths=(),
        preemption=False,
        corridor=False,
        clearance=False,
        sublane_mode="v2",
    ),
    ControllerSpec(
        id="blocker_aware_16p",
        label="Blocker-Aware (16p)",
        category="V2 Baselines",
        aliases=("blocker_aware_16p",),
        required_paths=(),
        preemption=True,
        corridor=False,
        clearance=True,
        sublane_mode="v2",
    ),
    ControllerSpec(
        id="cond_prot_24p",
        label="Cond-Protected (24p)",
        category="V2 Baselines",
        aliases=("cond_prot_24p",),
        required_paths=(),
        preemption=True,
        corridor=False,
        clearance=True,
        sublane_mode="v2",
    ),
    ControllerSpec(
        id="phase6_v2_preview",
        label="Phase 6 MARL (8h Ep2 Incomplete Preview)",
        category="Phase 6 MARL (V2)",
        aliases=("phase6_v2_preview", "phase6_v2"),
        required_paths=(ROOT / "checkpoints_v2_24p" / "epoch02_incomplete_best_validation.pt",),
        preemption=True,
        corridor=True,
        clearance=True,
        sublane_mode="v2_40f",
    ),
)

_SPEC_BY_ID: dict[str, ControllerSpec] = {spec.id: spec for spec in CONTROLLER_SPECS}

ALL_CONTROLLERS: tuple[str, ...] = tuple(spec.id for spec in CONTROLLER_SPECS)
BASELINE_CONTROLLERS: tuple[str, ...] = ("fixed", "actuated", "maxpressure")
CHECKPOINT_PATH = ROOT / "checkpoints" / "mappo_best.pt"

ACTIVE_CONTROLLER_MAP: dict[str, str] = {
    "fixed": "fixed_time",
    "maxpressure": "max_pressure",
    **{spec.id: spec.id for spec in CONTROLLER_SPECS if spec.id not in ("fixed", "maxpressure")},
}

CONTROLLER_ALIASES: dict[str, str] = {
    alias.lower(): spec.id
    for spec in CONTROLLER_SPECS
    for alias in spec.aliases
}

MIN_SPEED: float = 0.5
MAX_SPEED: float = 10.0


def resolve_controller_id(raw_name: str) -> str | None:
    """Resolve a canonical controller ID or alias, returning None if unknown."""
    if not isinstance(raw_name, str):
        return None
    return CONTROLLER_ALIASES.get(raw_name.strip().lower())


def get_controller_spec(controller_name: str) -> ControllerSpec | None:
    """Return the ControllerSpec for a controller ID or alias."""
    canonical = resolve_controller_id(controller_name)
    return _SPEC_BY_ID.get(canonical) if canonical is not None else None


def to_active_controller(controller_name: str) -> str:
    canonical = resolve_controller_id(controller_name) or controller_name
    return ACTIVE_CONTROLLER_MAP.get(canonical, canonical)


def checkpoint_exists() -> bool:
    return CHECKPOINT_PATH.exists()


def _is_v2_mode() -> bool:
    return os.environ.get("AICUXORA_V2", "0").strip() in ("1", "true", "yes")


def controller_assets_ready(cid: str) -> bool:
    """Return True if all local checkpoint/model assets required by cid exist."""
    spec = get_controller_spec(cid)
    if spec is None:
        return False
    v2_only = {"max_pressure_16p", "blocker_aware_16p", "cond_prot_24p", "phase6_v2_preview"}
    if _is_v2_mode():
        # Legacy v1 147/315/471-dim checkpoints are incompatible with V2 392-dim 24-phase env
        if spec.id not in BASELINE_CONTROLLERS and spec.id not in v2_only:
            return False
    elif spec.id in v2_only:
        return False
    return all(p.exists() for p in spec.required_paths)


def available_controllers() -> list[str]:
    """Return canonical IDs of all controllers whose local assets are present."""
    return [spec.id for spec in CONTROLLER_SPECS if controller_assets_ready(spec.id)]


def controller_catalog() -> list[dict[str, Any]]:
    """Return UI/API metadata for all controllers sorted by capability."""
    return [
        {
            "id": spec.id,
            "label": spec.label,
            "category": spec.category,
            "group": spec.category,
            "available": controller_assets_ready(spec.id),
            "supports_preemption": spec.preemption,
            "supports_corridor": spec.corridor,
            "supports_clearance": spec.clearance,
            "sublane_mode": spec.sublane_mode,
        }
        for spec in CONTROLLER_SPECS
    ]


def is_preemption_controller(controller_name: str) -> bool:
    """Return True for any direct-priority, sublane-priority, or corridor controller."""
    spec = get_controller_spec(controller_name)
    return bool(spec.preemption) if spec is not None else False


def build_error_message(message: str) -> dict[str, Any]:
    return {"type": "error", "message": str(message)}


def build_controller_ack_message(control_epoch: int, controller: str) -> dict[str, Any]:
    canonical = resolve_controller_id(controller) or controller
    return {
        "type": "controller_ack",
        "control_epoch": int(control_epoch),
        "controller": canonical,
        "active_controller": to_active_controller(canonical),
        "preemption_enabled": is_preemption_controller(canonical),
        "preempted_junctions": [],
    }


def build_reset_done_message(
    scenario: str,
    seed: int,
    control_epoch: int = 1,
    controller: str = "fixed",
) -> dict[str, Any]:
    canonical = resolve_controller_id(controller) or controller
    return {
        "type": "reset_done",
        "scenario": scenario,
        "seed": int(seed),
        "control_epoch": int(control_epoch),
        "controller": canonical,
        "active_controller": to_active_controller(canonical),
        "preemption_enabled": is_preemption_controller(canonical),
        "preempted_junctions": [],
    }


def parse_client_command(raw: str) -> tuple[dict[str, Any] | None, str | None]:
    try:
        data = json.loads(raw)
    except Exception:
        return None, "Invalid JSON payload."

    if not isinstance(data, dict):
        return None, "Command payload must be a JSON object."

    cmd = data.get("cmd")
    if not isinstance(cmd, str) or not cmd:
        return None, "Missing or invalid 'cmd' field."

    if cmd == "set_controller":
        val = data.get("value")
        canonical = resolve_controller_id(val) if isinstance(val, str) else None
        if canonical is None:
            return None, f"Unknown controller '{val}'. Expected one of {ALL_CONTROLLERS}."
        if not controller_assets_ready(canonical):
            spec = get_controller_spec(canonical)
            missing = [p.name for p in spec.required_paths if not p.exists()] if spec else []
            return None, f"Controller '{canonical}' requires missing assets: {', '.join(missing)}."
        return {"cmd": "set_controller", "value": canonical}, None

    if cmd == "spawn_ambulance":
        return {"cmd": "spawn_ambulance"}, None

    if cmd == "switch_scenario":
        scenario = data.get("scenario", data.get("value"))
        if not isinstance(scenario, str) or scenario not in ALL_LIVE_SCENARIOS:
            return None, f"Unknown scenario '{scenario}'. Expected one of {ALL_LIVE_SCENARIOS}."
        return {"cmd": "switch_scenario", "scenario": scenario}, None

    if cmd == "reset":
        scenario = data.get("scenario", "peak")
        seed = data.get("seed", 0)
        if not isinstance(scenario, str) or (scenario not in ALL_SCENARIOS and scenario not in ALL_LIVE_SCENARIOS):
            return None, f"Unknown scenario '{scenario}'. Expected one of {ALL_LIVE_SCENARIOS}."
        if isinstance(seed, bool) or not isinstance(seed, int):
            try:
                seed = int(seed)
            except (TypeError, ValueError):
                return None, f"Invalid seed '{seed}'."
        if seed < 0:
            return None, "Seed must be non-negative."
        return {"cmd": "reset", "scenario": scenario, "seed": seed}, None

    if cmd == "set_speed":
        val = data.get("value")
        if isinstance(val, bool):
            return None, "Speed value must be a number."
        try:
            speed = float(val)
        except (TypeError, ValueError):
            return None, f"Invalid speed value '{val}'."
        if not (MIN_SPEED <= speed <= MAX_SPEED):
            return None, f"Speed must be between {MIN_SPEED} and {MAX_SPEED}."
        return {"cmd": "set_speed", "value": speed}, None

    if cmd == "pause":
        val = data.get("value")
        if not isinstance(val, bool):
            return None, "Pause 'value' must be a boolean."
        return {"cmd": "pause", "value": val}, None

    return None, f"Unsupported command '{cmd}'."
