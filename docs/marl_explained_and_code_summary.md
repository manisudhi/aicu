# AICUXORA — How MARL Works & File-by-File Code Summary

---

## Part 1: Plain-English Guide (No Jargon)

### 1. The Big Idea
Instead of running traffic lights on fixed egg-timers, **AICUXORA** puts a trained "AI brain" in charge of the **6 intersections (`J1` to `J6`)** on a 2×3 left-hand city road network (like Indian city streets with bikes, autos, cars, buses, and ambulances).

Every **5 seconds**, each intersection looks at traffic around it, picks which lanes get a green light next, and gets scored on how well people and ambulances moved. Over thousands of practice rounds in the SUMO traffic simulator, it learns to keep buses and cars flowing smoothly while clearing paths for ambulances.

```mermaid
flowchart LR
    SIM["SUMO Traffic Simulator (6 intersections, 5s steps)"] -->|"107 numbers per junction"| DECIDER["Shared AI Decider (Actor)"]
    DECIDER -->|"Pick 1 of 4 light phases (masked for safety)"| SIM
    SIM -->|"Score: passenger wait, ambulance speed, gridlock"| COACH["Training Coach (Critic)"]
    COACH -->|"Adjust weights to get a better score next time"| DECIDER
```

---

### 2. What Each Intersection Sees & Can Do

#### What It Sees (`107` numbers per intersection)
Because all 6 intersections share one copied AI brain, the brain cannot tell `J1` apart by ID — it decides purely from local numbers (`env/observation.py`):
- **Incoming traffic (N, E, S, W)**: Vehicles grouped into **3 distance bands** (`0–25 m`, `25–75 m`, `75–150 m`), measuring passenger count, road fullness, and average speed.
- **Right-turn demand**: Vehicles queued in the right-turn pocket near the stop line (`≤ 60 m`).
- **Worst waiting time**: How long the longest-stuck vehicle has been waiting (`0..120 s`).
- **Ambulance alert**: Whether an ambulance is approaching (`0` or `1`) and how many seconds away it is.
- **Exit road fullness**: How packed the outgoing roads are (so it knows not to send cars into a full road).
- **Signal timer & road shape**: Current green phase, seconds spent green, road lengths, and pocket lanes.
- **Neighbor glimpse**: What the up to 4 neighboring intersections' lights are doing and whether traffic/ambulances are heading from them.

#### What It Can Choose (`4` Light Phases + Built-In Safety Rules)
Every 5 seconds, the AI picks one of 4 phases:
- `0`: East–West straight + left
- `1`: North–South straight + left
- `2`: East–West protected right turn
- `3`: North–South protected right turn

**Safety Rules (`env/traffic_env.py`)**: The AI is physically prevented (via an **action mask**) from making dangerous switches:
- Must keep a green light for at least **`10 seconds`** before switching.
- Must switch after **`60 seconds`** (unless emergency preemption is holding it open for an ambulance).
- Every phase change automatically plays **`3 s` yellow + `2 s` all-red** before the new green starts.

---

### 3. How the AI Is Scored (Reward Logic)
Each 5-second step, `env/reward.py` gives positive or negative points for each intersection:
- **Passenger delay (penalty)**: Every slowed vehicle loses points weighted by passengers (`bus = 40.0`, `auto_rickshaw = 2.5`, `car = 2.0`, `two_wheeler = 1.2`). Saving a delayed bus counts ~20× more than saving a single car!
- **Ambulance delay (huge penalty)**: Delaying an ambulance costs `200.0` per second (`AMBULANCE_DELAY_WEIGHT`), plus a **bonus** (`+10.0` per second of ETA saved) whenever the ambulance gets closer to clearing the junction.
- **Junction box blocking (penalty)**: `-25.0/s` for vehicles stuck inside the intersection box.
- **Spillback (penalty)**: `-30.0/s` per green direction feeding into an exit road that is already `>= 85%` full.
- **Entry backlog & starvation (penalties)**: `-5.0/s` for vehicles unable to enter the map, plus an accelerating penalty if any vehicle waits longer than `90 s`.
- **Small switch cost**: `-5.0` per light change to discourage flickering lights back and forth.

---

### 4. What Are MAPPO, IPPO, IPPO-coop, and the Other Controllers?

During practice (training), every AI system has two parts:
1. **The Decider (Actor)**: Looks at the 107 numbers for an intersection and picks a green light.
2. **The Coach (Critic)**: Estimates how good the current traffic situation is overall, helping the Decider figure out *which* choices helped vs hurt. *(Once training finishes, the Coach is discarded; only the small ~125 KB Decider runs during the live 3D demo!)*

| Controller | Type | Coach Style (Training) | Score Style | How It Behaves in Plain Terms |
|---|---|---|---|---|
| **Fixed-Time** | Rule (No AI) | None | None | Blind timer (`fixed_time_plan.json`). Ignores actual cars and ambulances. |
| **Actuated** | Rule (No AI) | None | None | Uses road sensors (`gap = 3 s`) to stretch green while cars keep arriving, then moves on. |
| **Max-Pressure** | Rule (No AI) | None | None | Picks whichever phase has the most queued cars upstream minus empty space downstream. Fast in light traffic; struggles under heavy spillback. |
| **IPPO** | AI (MARL) | **Local Coach** (sees only 1 intersection's `107` numbers) | **Selfish/Local** (only own intersection score) | Each intersection learns purely from its own score. Best overall passenger wait (`55.35 s`) at the 26,880-step training budget because its smaller Coach learns faster and ambulance penalties aren't diluted. |
| **IPPO-coop** | AI (MARL) | **Local Coach** (`107` numbers) | **Teamwork** (`own + 0.8 × neighbor avg`) | Same fast local Coach, but intersections also care about neighbors' traffic (`56.28 s` pax wait). |
| **MAPPO** | AI (MARL) | **Central Coach** (sees **all 6** intersections + 14 connecting roads = `656` numbers) | **Teamwork** (`own + 0.8 × neighbor avg`) | Full **Multi-Agent PPO**: a global Coach sees the whole city grid so intersections coordinate upstream/downstream waves (`62.04 s` pax wait, `23.24 s` amb delay). Needs more training samples than IPPO because the 656-input Coach is larger. |
| **MAPPO+Preempt** | Hybrid (AI + Safety Override) | Same as `MAPPO` | Same as `MAPPO` | Runs `MAPPO` for normal traffic, plus an emergency rule (`PreemptionWrapper`): when an ambulance is `≤ 15 s` away, it forces the signal phase toward the ambulance's lane (respecting yellow/all-red/`min_green=10 s`) and holds green until cleared. Achieves the fastest ambulance travel (`11.19 s` delay). |

---

### 5. How Training Works (`scripts/train.py`)
1. **6 Simulators Running in Parallel**: `VecTrafficEnv` (`marl/workers.py`) spawns 6 independent `libsumo` processes so the AI collects 6 intersections × 6 workers = 36 decisions per step.
2. **4-Stage School Curriculum** (from easy to hard, with 25% review of earlier stages so it doesn't forget):
   - Stage 0: `cars_light` (light car-only traffic)
   - Stage 1: `mixed` (Indian vehicle mix)
   - Stage 2: `rush_asymmetric` + `spillback_stress` (heavy uneven rush hour & gridlock stress)
   - Stage 3: `ambulance_frequent` (frequent emergency vehicles)
3. **Train vs Validation vs Test Split (Zero Cheating)**:
   - Practice uses only **training seeds `0, 1, 2, 3`**.
   - Every `2,688` steps, the model is frozen and checked on **validation seeds `4, 5`**. Whenever average passenger wait improves, `checkpoints/<algo>_best.pt` is saved atomically.
   - **Test seeds `100..104`** (`sumo_net/demand/test/`) are explicitly blocked by `VecTrafficEnv` during training and are only touched at final evaluation (`scripts/evaluate_all.py`).
4. **Learning Algorithm (PPO)**: Uses clipped updates (`clip_eps = 0.15`), Advantage estimation (`gamma = 0.99`, `gae_lambda = 0.95`), KL-divergence safety cutoff (`target_kl = 0.015`), and decaying exploration noise (`entropy: 0.01 → 0.001`) across `26,880` environment steps (`161,280` total agent steps per algorithm).

---

## Part 2: File-by-File Code Summary

### A. `marl/` — Multi-Agent RL Brain & Training Engine

| File | Key Symbols | Summary |
|---|---|---|
| [marl/\_\_init\_\_.py](file:///e:/New%20folder/AICUXORA/marl/__init__.py) | Exports `Actor`, `CentralCritic`, `LocalCritic`, `RunningMeanStd`, `PPOTrainer`, `load_policy_checkpoint` | Package entry point exposing the public MARL classes and checkpoint loader. |
| [marl/model.py](file:///e:/New%20folder/AICUXORA/marl/model.py) | `apply_action_mask`, `Actor`, `CentralCritic`, `LocalCritic`, `load_policy_checkpoint`, `select_policy_actions` | Defines the PyTorch MLPs with orthogonal initialization and `Tanh` activations: `Actor` (`107 → 2×128 → 4`), `CentralCritic` (`656 → 2×256 → 6`), and `LocalCritic` (`107 → 2×128 → 1`). `apply_action_mask` replaces forbidden phases with `torch.finfo(dtype).min` (raising on all-`False` masks). `load_policy_checkpoint` + `select_policy_actions` normalize obs and return deterministic `argmax` actions for inference. |
| [marl/normalize.py](file:///e:/New%20folder/AICUXORA/marl/normalize.py) | `RunningMeanStd` | Tracks parallel Welford running mean and variance across batches for observations, global state, and returns; normalizes with optional `[-10, 10]` clipping and exports plain tensor/float dicts compatible with `torch.load(..., weights_only=True)`. |
| [marl/buffer.py](file:///e:/New%20folder/AICUXORA/marl/buffer.py) | `RolloutBuffer` | Fixed-shape `(T, W, N, ...)` NumPy rollout storage for synchronized 6-agent transitions. `compute_gae()` computes Generalized Advantage Estimation (`gamma=0.99`, `gae_lambda=0.95`) backwards in time and properly bootstraps from `bootstrap_values` at episode time-limit truncations rather than zeroing out future returns. |
| [marl/ppo.py](file:///e:/New%20folder/AICUXORA/marl/ppo.py) | `PPOTrainer`, `VALID_ALGOS` | Core PPO trainer routing `ippo` (local critic + local reward), `ippo_coop` (local critic + mixed reward), and `mappo` (central critic + mixed reward). Handles de-normalized value prediction, unclipped explained variance, centered return normalization, minibatch PPO updates with gradient norm clipping (`0.5`), KL early-stopping (`1.5 * target_kl`), lightweight `_best.pt` export, and full RNG/optimizer `_resume.pt` state export/validation. |
| [marl/workers.py](file:///e:/New%20folder/AICUXORA/marl/workers.py) | `VecTrafficEnv`, `_worker_main` | Spawns persistent worker processes via `mp.get_context("spawn")`, each owning one headless `libsumo` `TrafficEnv` (`torch.set_num_threads(1)`). Packs `(W, 6, ...)` observations/states/masks/rewards, auto-resets finished episodes with truncation bootstrap observations, enforces `TEST_SEEDS` refusal at runtime, forwards worker stack traces, and escalates `close()` to `terminate()`/`kill()`. |
| [marl/infer.py](file:///e:/New%20folder/AICUXORA/marl/infer.py) | `MARLController` (`RLController`) | Subclasses `BaseController` for CPU deployment in evaluation and live demo. Validates `obs_dim == 107` and `num_actions == 4` from checkpoints (`weights_only=True`), runs `RunningMeanStd` normalization and masked `argmax` action selection via `select_policy_actions`. |

---

### B. `env/` — SUMO Traffic Environment, Observation, Reward & Metrics

| File | Key Symbols | Summary |
|---|---|---|
| [env/config.py](file:///e:/New%20folder/AICUXORA/env/config.py) | `JUNCTIONS`, `PHASE_NAMES`, `OBS_DIM`, `STATE_DIM`, `PCU_VALUES`, `DEFAULT_PASSENGERS`, `MARL_CONFIG` | Single source of truth for network constants (`6` junctions, `4` phases), timing (`STEP_DURATION=5`, `YELLOW=3`, `ALL_RED=2`, `MIN_GREEN=10`, `MAX_GREEN=60`, `TIME_TO_TELEPORT=-1`), train/test seed splits, modeling assumptions (PCU & passenger weights), observation scales (`OBS_DIM=107`, `STATE_DIM=656`), reward weights, and `MARL_CONFIG` hyperparameters. |
| [env/observation.py](file:///e:/New%20folder/AICUXORA/env/observation.py) | `VehicleSample`, `compute_vehicle_dist_and_approach`, `build_observations_and_state` | Converts each SUMO simulation snapshot into `OBS_DIM=107` normalized floats per junction (3 approach distance zones, right-turn pocket demand, max wait, ambulance flag & ETA, downstream occupancies, phase/timing flags, approach geometry, and 4 neighbor slots) plus `STATE_DIM=656` (all 6 observations concatenated + 14 directed inter-junction link occupancies). |
| [env/reward.py](file:///e:/New%20folder/AICUXORA/env/reward.py) | `init_reward_accumulators`, `accumulate_second_rewards`, `finalize_step_rewards` | Integrates per-second reward terms inside each 5s step (passenger delay, `-200` ambulance delay + `+10` ETA progress, `-25` box blocking, `-30` downstream spillback, `-5` entry backlog, convex starvation above `90 s`, `-5` switch cost), scales by `400.0`, and mixes neighbor rewards using traffic-flow weights with `beta=0.8` in `"mixed"` mode. |
| [env/metrics.py](file:///e:/New%20folder/AICUXORA/env/metrics.py) | `MetricsTracker` | Unified KPI calculator used identically by training validation, offline evaluation, and live 3D demo. Tracks speed-loss passenger delay, ambulance delay, ambulance corridor time, mean/max halted queue, throughput, pending backlog, and teleports while explicitly counting finished, active, and uninserted vehicles. |
| [env/traffic_env.py](file:///e:/New%20folder/AICUXORA/env/traffic_env.py) | `TrafficEnv` | Multi-agent SUMO wrapper (`reset()`, `step(actions)`, `global_state()`, `snapshot()`, `get_metrics()`, `set_preemption()`, `set_sumo_actuated()`, `spawn_ambulance()`). Enforces action masks (`MIN_GREEN`, `MAX_GREEN`, preemption bypass), drives `3 s` yellow + `2 s` all-red transitions per `5 s` step, sets `--time-to-teleport -1`, and fires per-second tick callbacks for the live 3D WebSocket stream. |

---

### C. `baselines/` — Rule-Based Controllers & Ambulance Preemption

| File | Key Symbols | Summary |
|---|---|---|
| [baselines/base.py](file:///e:/New%20folder/AICUXORA/baselines/base.py) | `BaseController` | Abstract contract (`reset()`, `act(obs, info)`) implemented by all AI and non-AI controllers. |
| [baselines/fixed_time.py](file:///e:/New%20folder/AICUXORA/baselines/fixed_time.py) | `FixedTimeController` | Cycles phases `0 → 1 → 2 → 3` using static green splits and junction offsets loaded from [fixed_time_plan.json](file:///e:/New%20folder/AICUXORA/baselines/fixed_time_plan.json), clipped to legal `action_mask`. |
| [baselines/actuated.py](file:///e:/New%20folder/AICUXORA/baselines/actuated.py) | `ActuatedController` | Signals `TrafficEnv.set_sumo_actuated(True)` to hand control over to SUMO's built-in inductive-loop actuated TLS program (`max_gap=3.0 s`). |
| [baselines/max_pressure.py](file:///e:/New%20folder/AICUXORA/baselines/max_pressure.py) | `MaxPressureController` | Picks the masked phase maximizing `upstream queue - downstream pressure` using `info["phase_pressure"]` (with a standalone observation fallback). |
| [baselines/preemption.py](file:///e:/New%20folder/AICUXORA/baselines/preemption.py) | `PreemptionWrapper`, `movement_to_phase` | Wraps any non-actuated `BaseController` (e.g., `MARLController` for `MAPPO+Preempt`). Detects approaching ambulances with `eta <= 15.0 s`, picks the smallest-ETA ambulance per junction, calls `env.set_preemption(jid, True)` solely to bypass `MAX_GREEN`, overrides the phase to the ambulance's movement while respecting `min_green`/yellow/all-red masks, and immediately releases on clearance. |

---

### D. Training, Curve Plotting & Evaluation Scripts

| File | Purpose |
|---|---|
| [scripts/train.py](file:///e:/New%20folder/AICUXORA/scripts/train.py) | Runs 4-stage curriculum training on seeds `(0..3)` with `VecTrafficEnv` + `RolloutBuffer` + `PPOTrainer`, evaluates deterministically on held-out train-split seeds `(4, 5)`, atomically saves `*_best.pt` and `*_resume.pt`, and logs [learning_curves.csv](file:///e:/New%20folder/AICUXORA/results/learning_curves.csv). |
| [scripts/plot_curves.py](file:///e:/New%20folder/AICUXORA/scripts/plot_curves.py) | Plots validation passenger wait, ambulance delay, critic explained variance, and `val_horizon`-matched `Fixed-Time` / `Max-Pressure` reference lines into [learning_curves.png](file:///e:/New%20folder/AICUXORA/results/learning_curves.png). |
| [scripts/evaluate_all.py](file:///e:/New%20folder/AICUXORA/scripts/evaluate_all.py) | Runs all 7 controllers (`fixed`, `actuated`, `maxpressure`, `ippo`, `ippo_coop`, `mappo`, `mappo_preempt`) across all 5 unseen test scenarios and 5 test seeds (`100..104`) at `1800 s`, checks `.rou.xml` SHA-256 identity, flags deadlocks, and writes [eval.csv](file:///e:/New%20folder/AICUXORA/results/eval.csv) & [eval_summary.json](file:///e:/New%20folder/AICUXORA/results/eval_summary.json). |
| [scripts/make_report.py](file:///e:/New%20folder/AICUXORA/scripts/make_report.py) | Generates [report.md](file:///e:/New%20folder/AICUXORA/results/report.md) and evaluation bar plots summarizing unseen test performance and honest limits. |
| [scripts/smoke_phase4.py](file:///e:/New%20folder/AICUXORA/scripts/smoke_phase4.py), [smoke_phase5.py](file:///e:/New%20folder/AICUXORA/scripts/smoke_phase5.py), [smoke_phase6.py](file:///e:/New%20folder/AICUXORA/scripts/smoke_phase6.py) | End-to-end automated verification tests for MARL training/resume, live inference & preemption, and full evaluation/report/demo checks. |
