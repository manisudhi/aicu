"""Single source of truth for all environment, reward, baseline, and training settings."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NET_PATH = ROOT / "sumo_net" / "grid_2x3.net.xml"
TLS_PHASES_PATH = ROOT / "sumo_net" / "tls_phases.json"
DEMAND_MANIFEST_PATH = ROOT / "sumo_net" / "demand" / "manifest.json"
FIXED_TIME_PLAN_PATH = ROOT / "baselines" / "fixed_time_plan.json"

# Fixed contract ordering
JUNCTIONS: tuple[str, ...] = ("J1", "J2", "J3", "J4", "J5", "J6")
APPROACH_ORDER: tuple[str, ...] = ("N", "E", "S", "W")
NUM_PHASES: int = 8
PHASE_NAMES: dict[int, str] = {
    0: "EW_through_left",
    1: "NS_through_left",
    2: "EW_protected_right",
    3: "NS_protected_right",
    4: "N_all",
    5: "E_all",
    6: "S_all",
    7: "W_all",
}

# Scenarios (from Phase 1 demand generator)
SCENARIOS: tuple[str, ...] = (
    "cars_light",
    "mixed",
    "rush_asymmetric",
    "spillback_stress",
    "ambulance_frequent",
)
ALL_SCENARIOS: tuple[str, ...] = ("peak",) + SCENARIOS
TRAIN_SEEDS: tuple[int, ...] = (0, 1, 2, 3, 4)
TEST_SEEDS: tuple[int, ...] = (100, 101, 102, 103, 104)

# Simulation timing & safety (seconds)
SUMO_STEP_LENGTH: float = 1.0
LATERAL_RESOLUTION: float = 0.5
STEP_DURATION: int = 5
YELLOW_DURATION: int = 3
ALL_RED_DURATION: int = 2
MIN_GREEN: int = 10
MIN_PREEMPT_GREEN: int = 5
MAX_GREEN: int = 60
DEFAULT_HORIZON: int = 1800
TIME_TO_TELEPORT: int = -1  # disabled for training & evaluation
FREE_SPEED_DEFAULT: float = 13.89  # m/s (50 km/h)
HALT_SPEED_THRESHOLD: float = 0.1  # m/s

# Actuated baseline (SUMO built-in actuated TLS parameters)
ACTUATED_MAX_GAP: float = 3.0
ACTUATED_DETECTOR_GAP: float = 2.0
ACTUATED_PASSING_TIME: float = 2.0
ACTUATED_FREQ: float = 1.0

# Vehicle parameters (PCU values are modeling assumptions)
PCU_VALUES: dict[str, float] = {
    "two_wheeler": 0.5,
    "auto_rickshaw": 1.2,
    "car": 1.0,
    "bus": 3.0,
    "ambulance": 1.0,
}
DEFAULT_PASSENGERS: dict[str, float] = {
    "two_wheeler": 1.2,
    "auto_rickshaw": 2.5,
    "car": 2.0,
    "bus": 40.0,
    "ambulance": 1.0,
}
VEHICLE_LENGTH_DEFAULT: dict[str, float] = {
    "two_wheeler": 2.0,
    "auto_rickshaw": 2.7,
    "car": 4.2,
    "bus": 10.5,
    "ambulance": 5.0,
}

# Observation configuration
ZONE_BOUNDS_M: tuple[tuple[float, float], ...] = (
    (0.0, 25.0),
    (25.0, 75.0),
    (75.0, 150.0),
)
FRONT_ROW_ZONE_M: float = 12.0
RIGHT_TURN_ZONE_M: float = 40.0
INDICATOR_ZONE_M: float = 40.0
OBS_PER_APPROACH: int = 19
OBS_DOWNSTREAM: int = 4
OBS_PHASE_ONEHOT: int = 8
OBS_PHASE_TIMING: int = 3
OBS_GEOMETRY: int = 8
OBS_PER_NEIGHBOR: int = 12
OBS_DIM: int = (
    len(APPROACH_ORDER) * OBS_PER_APPROACH
    + OBS_DOWNSTREAM
    + OBS_PHASE_ONEHOT
    + OBS_PHASE_TIMING
    + OBS_GEOMETRY
    + len(APPROACH_ORDER) * OBS_PER_NEIGHBOR
)
NUM_INTERNAL_LINKS: int = 14
STATE_DIM: int = len(JUNCTIONS) * OBS_DIM + NUM_INTERNAL_LINKS

# Observation normalization scales
NORM_ZONE_PAX: dict[tuple[float, float], float] = {
    (0.0, 25.0): 60.0,
    (25.0, 75.0): 100.0,
    (75.0, 150.0): 140.0,
}
NORM_RIGHT_PAX: float = 40.0
NORM_LINK_PAX: float = 200.0
NORM_WAIT_SEC: float = 120.0
NORM_AMBULANCE_ETA_SEC: float = 60.0
NORM_EDGE_LENGTH_M: float = 300.0
NORM_LANE_COUNT: float = 4.0
# Approximate PCU capacity per meter per lane (~1 PCU per 6.5m per lane)
PCU_PER_METER_PER_LANE: float = 1.0 / 6.5

# Reward configuration
AMBULANCE_DELAY_WEIGHT: float = 200.0  # passenger-equivalents (spec: 150-250)
AMBULANCE_ETA_PROGRESS_WEIGHT: float = 10.0  # per second of ETA reduction
BOX_BLOCK_PENALTY: float = 25.0  # per halted vehicle inside junction box per s
SPILLBACK_OCC_THRESHOLD: float = 0.85
SPILLBACK_PENALTY: float = 30.0  # per green-to-full-exit link per s
BACKLOG_PENALTY: float = 5.0  # per pending vehicle targeting this junction per s
STARVATION_WAIT_THRESHOLD: float = 90.0  # seconds
STARVATION_SCALE_SEC: float = 30.0
STARVATION_PENALTY: float = 10.0  # convex term above 90s waiting
SWITCH_COST: float = 5.0  # small switching cost per phase change
REWARD_SCALE: float = 400.0  # divides raw 5s step reward to ~[-5, +1]
REWARD_MIX_BETA: float = 0.8  # r_i + beta * weighted_mean(neighbor rewards)
REWARD_MODE: str = "mixed"  # "mixed" | "local" | "global"

# Fixed-time tuning grid (used on TRAINING demand only)
FIXED_TIME_CYCLE_CANDIDATES: tuple[tuple[int, ...], ...] = (
    (20, 20, 10, 10, 0, 0, 0, 0),
    (25, 25, 10, 10, 0, 0, 0, 0),
    (25, 20, 10, 10, 0, 0, 0, 0),
    (30, 20, 10, 10, 0, 0, 0, 0),
    (30, 25, 10, 10, 0, 0, 0, 0),
    (20, 20, 10, 10, 10, 10, 10, 10),
    (15, 15, 10, 10, 10, 10, 10, 10),
    (0, 0, 0, 0, 15, 15, 15, 15),
    (0, 0, 0, 0, 20, 20, 20, 20),
    (0, 0, 0, 0, 20, 15, 20, 15),
)
FIXED_TIME_OFFSET_STEPS: tuple[int, ...] = (0, 10, 15, 20)

# Emergency coordination & multi-ambulance scheduler defaults
EMERGENCY_CONFIG: dict[str, float | int | bool] = {
    "eta_threshold_sec": 8.0,
    "max_hold_sec": 35.0,
    "max_hold_cooldown_sec": 10.0,       # fairness cooldown ONLY after hitting max_hold
    "cleared_cooldown_sec": 0.0,         # immediate re-evaluation for next waiting ambulance
    "blocked_amb_cooldown_sec": 10.0,    # per-(amb, junction) cooldown when blocked
    "stall_speed_threshold": 0.5,        # m/s
    "min_progress_m": 2.0,               # min displacement over stall window
    "stall_timeout_sec": 12.0,           # wait before declaring blockage while on green
    "spillback_occ_threshold": 0.88,     # downstream edge occupancy considered full
    "spillback_dist_guard_m": 25.0,      # allow finishing if almost crossing stop line
    "large_vehicle_len_m": 8.0,          # bus/large vehicle obstruction threshold
    "leader_lookahead_m": 30.0,          # TraCI getLeader lookahead distance
    "starvation_wait_sec": 25.0,         # boost waiting ambulances above this wait
    "reroute_enabled": False,            # safe SUMO reroute opt-in when route invalid
    "max_reroute_attempts": 1,
    # Priority weights (higher score = higher priority)
    "w_urgency": 2.0,
    "w_inv_eta": 25.0,
    "w_wait": 0.45,
    "w_wait_cap_sec": 45.0,
    "w_dist": 2.0,
    "w_sticky": 4.0,                     # avoid interrupting an already-crossing ambulance
    "w_starvation_boost": 8.0,           # extra boost above starvation_wait_sec
    "w_blocked_penalty": 100.0,          # prevent blocked vehicle from monopolizing green
    "w_compatible_bonus": 3.0,           # bonus per additional compatible ambulance in same phase
}

# Placeholder MARL defaults (used in Turn T4, centralized here per contract)
MARL_CONFIG: dict[str, float | int] = {
    "actor_hidden": 128,
    "actor_layers": 2,
    "mappo_critic_hidden": 256,
    "mappo_critic_layers": 2,
    "ippo_critic_hidden": 128,
    "ippo_critic_layers": 2,
    "gamma": 0.99,
    "gae_lambda": 0.95,
    "clip_eps": 0.15,
    "target_kl": 0.015,
    "actor_lr": 3e-4,
    "critic_lr": 1e-3,
    "entropy_start": 0.01,
    "entropy_end": 0.001,
    "max_grad_norm": 0.5,
}
