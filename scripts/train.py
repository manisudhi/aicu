"""Train MAPPO, IPPO-coop, or IPPO with curriculum, validation selection, and resume."""

from __future__ import annotations

import argparse
import csv
import os
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from env.config import JUNCTIONS, NUM_PHASES, OBS_DIM, REWARD_MIX_BETA, STATE_DIM  # noqa: E402
from env.traffic_env import TrafficEnv  # noqa: E402
from marl.buffer import RolloutBuffer  # noqa: E402
from marl.model import select_policy_actions  # noqa: E402
from marl.ppo import PPOTrainer, VALID_ALGOS  # noqa: E402
from marl.workers import REWARD_TERM_KEYS, VecTrafficEnv  # noqa: E402

CHECKPOINTS_DIR = ROOT / "checkpoints"
RESULTS_DIR = ROOT / "results"
LEARNING_CURVES_CSV = RESULTS_DIR / "learning_curves.csv"

# Training seeds strictly disjoint from validation seeds and test seeds (100..104).
TRAIN_SEEDS: tuple[int, ...] = (0, 1, 2, 3)
# Held-out validation seeds generated/stored strictly under split="train" (NEVER test!).
VAL_SEEDS: tuple[int, ...] = (4, 5)
VAL_SCENARIOS: tuple[str, ...] = ("mixed", "rush_asymmetric", "ambulance_frequent")

# 4-stage curriculum: light cars -> mixed -> rush+spillback -> frequent ambulances
CURRICULUM_STAGES: tuple[dict[str, Any], ...] = (
    {"name": "cars_light", "scenarios": ("cars_light",), "replay": (), "wait_gate": 45.0, "step_frac": 0.20},
    {"name": "mixed", "scenarios": ("mixed",), "replay": ("cars_light",), "wait_gate": 60.0, "step_frac": 0.45},
    {"name": "rush_spillback", "scenarios": ("rush_asymmetric", "spillback_stress"), "replay": ("cars_light", "mixed"), "wait_gate": 75.0, "step_frac": 0.75},
    {"name": "ambulance_frequent", "scenarios": ("ambulance_frequent",), "replay": ("cars_light", "mixed", "rush_asymmetric", "spillback_stress"), "wait_gate": 0.0, "step_frac": 1.00},
)

CSV_COLUMNS = [
    "algo",
    "env_steps",
    "val_horizon",
    "curriculum_stage",
    "val_pax_wait",
    "val_pax_wait_std",
    "val_amb_delay",
    "val_corridor_time",
    "val_avg_queue",
    "val_throughput",
    "val_backlog",
    "val_teleports",
    "approx_kl",
    "entropy",
    "value_loss",
    "policy_loss",
    "explained_var",
    "reward_mean",
] + [f"term_{k}" for k in REWARD_TERM_KEYS]


def _get_git_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
        )
        return out.strip()
    except Exception:
        return "unknown"


def _sample_curriculum_episode(stage_idx: int, rng: random.Random, horizon: int) -> dict[str, Any]:
    stage = CURRICULUM_STAGES[stage_idx]
    if stage["replay"] and rng.random() < 0.25:
        scenario = rng.choice(stage["replay"])
    else:
        scenario = rng.choice(stage["scenarios"])
    seed = rng.choice(TRAIN_SEEDS)
    return {"scenario": scenario, "seed": seed, "horizon": horizon}


def evaluate_policy(
    trainer: PPOTrainer,
    scenarios: tuple[str, ...] = VAL_SCENARIOS,
    seeds: tuple[int, ...] = VAL_SEEDS,
    horizon: int = 300,
) -> dict[str, float]:
    """Deterministic validation strictly on held-out TRAINING-split seeds (never test)."""
    trainer.actor.eval()
    pax_waits: list[float] = []
    amb_delays: list[float] = []
    corr_times: list[float] = []
    avg_queues: list[float] = []
    throughputs: list[float] = []
    backlogs: list[float] = []
    teleports: list[float] = []

    for scenario in scenarios:
        for seed in seeds:
            env = TrafficEnv(scenario=scenario, seed=seed, gui=False, horizon=horizon, split="train", sublane=trainer.cfg.get('mode',False))
            try:
                obs, info = env.reset()
                done = False
                while not done:
                    actions = select_policy_actions(
                        trainer.actor,
                        trainer.obs_norm,
                        obs,
                        info["action_mask"],
                        device=trainer.device,
                        deterministic=True,
                    )
                    obs, _, done, info = env.step(actions)
                m = env.get_metrics()
                pax_waits.append(float(m["avg_passenger_wait"]))
                amb_delays.append(float(m["ambulance_delay"]))
                corr_times.append(float(m["corridor_time"]))
                avg_queues.append(float(m["avg_queue"]))
                throughputs.append(float(m["throughput"]))
                backlogs.append(float(m["backlog"]))
                teleports.append(float(m["teleports"]))
            finally:
                env.close()

    trainer.actor.train()
    return {
        "val_pax_wait": float(np.mean(pax_waits)),
        "val_pax_wait_std": float(np.std(pax_waits)),
        "val_amb_delay": float(np.mean(amb_delays)),
        "val_corridor_time": float(np.mean(corr_times)),
        "val_avg_queue": float(np.mean(avg_queues)),
        "val_throughput": float(np.mean(throughputs)),
        "val_backlog": float(np.mean(backlogs)),
        "val_teleports": float(np.mean(teleports)),
    }


def _atomic_torch_save(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _append_csv_row(csv_path: Path, row: dict[str, Any]) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not csv_path.exists()
    with csv_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        if write_header:
            writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in CSV_COLUMNS})


def train(
    algo: str,
    total_steps: int,
    num_workers: int,
    rollout_steps: int,
    horizon: int,
    val_horizon: int,
    eval_every: int,
    ppo_epochs: int,
    minibatch_size: int,
    resume: bool,
    seed: int,
    best_path: Path | None = None,
    resume_path: Path | None = None,
    csv_path: Path | None = None,
    sublane: bool | str = False,
    val_scenarios: tuple[str, ...] = VAL_SCENARIOS,
    val_seeds: tuple[int, ...] = VAL_SEEDS,
) -> dict[str, Any]:
    CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    best_ckpt_path = best_path or (CHECKPOINTS_DIR / f"{algo}_best.pt")
    resume_ckpt_path = resume_path or (CHECKPOINTS_DIR / f"{algo}_resume.pt")
    curves_csv = csv_path or LEARNING_CURVES_CSV

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    py_rng = random.Random(f"train:{algo}:{seed}")

    from env.sublane import DIM, GLOBAL
    from env.corridor import dimensions
    dim,glob = dimensions(sublane)
    cfg = dict(obs_dim=dim,state_dim=glob,mode=sublane) if sublane else {}
    trainer = PPOTrainer(algo=algo, config=cfg)
    git_commit = _get_git_commit()

    env_steps = 0
    stage_idx = 0
    best_val_wait = float("inf")
    last_eval_step = -eval_every

    if resume and resume_ckpt_path.exists():
        raw = torch.load(resume_ckpt_path, map_location=trainer.device, weights_only=False)
        extra = trainer.load_resume_state(raw)
        env_steps = int(extra.get("env_steps", 0))
        stage_idx = int(extra.get("stage_idx", 0))
        best_val_wait = float(extra.get("best_val_wait", float("inf")))
        last_eval_step = int(extra.get("last_eval_step", env_steps))
        if "py_rng_state" in extra:
            py_rng.setstate(extra["py_rng_state"])
        if "np_rng_state" in extra:
            np.random.set_state(extra["np_rng_state"])
        print(
            f"[RESUME] {algo} from env_steps={env_steps}, stage={stage_idx} "
            f"({CURRICULUM_STAGES[stage_idx]['name']}), best_val_wait={best_val_wait:.2f}s"
        )
    elif resume:
        print(f"[RESUME] No resume checkpoint at {resume_ckpt_path}; starting fresh.")

    print(
        f"[TRAIN] algo={algo} reward_mode={trainer.reward_mode} central_critic={trainer.is_central_critic} "
        f"device={trainer.device} workers={num_workers} rollout={rollout_steps} "
        f"horizon={horizon} target_steps={total_steps} git={git_commit}"
    )

    vec = VecTrafficEnv(
        num_workers=num_workers,
        horizon=horizon,
        reward_mode=trainer.reward_mode,
        beta=REWARD_MIX_BETA,
        sublane=sublane,
    )
    buf = RolloutBuffer(
        rollout_steps=rollout_steps,
        num_workers=num_workers,
        num_agents=len(JUNCTIONS),
        obs_dim=trainer.obs_dim,
        state_dim=trainer.state_dim,
        num_actions=NUM_PHASES,
    )

    t_start = time.monotonic()
    steps_this_run = 0
    last_train_stats: dict[str, float] = {}
    last_val_stats: dict[str, float] = {}

    try:
        init_eps = [_sample_curriculum_episode(stage_idx, py_rng, horizon) for _ in range(num_workers)]
        obs_raw, state_raw, masks = vec.reset_all(init_eps)

        while env_steps < total_steps:
            buf.reset()
            term_accum = {k: 0.0 for k in REWARD_TERM_KEYS}
            reward_sum = 0.0

            for _ in range(rollout_steps):
                # Update running normalizers with raw observations/states
                trainer.obs_norm.update(obs_raw.reshape(-1, trainer.obs_dim))
                if trainer.is_central_critic:
                    trainer.state_norm.update(state_raw.reshape(-1, trainer.state_dim))
                obs_n = trainer.obs_norm.normalize(obs_raw)
                state_n = trainer.state_norm.normalize(state_raw) if trainer.is_central_critic else state_raw

                actions, log_probs, values = trainer.act(obs_n, state_n, masks, deterministic=False)
                next_eps = [_sample_curriculum_episode(stage_idx, py_rng, horizon) for _ in range(num_workers)]
                res = vec.step(actions, next_eps)

                # Compute truncation bootstrap values only for truncated worker rows
                boot_vals = np.zeros((num_workers, len(JUNCTIONS)), dtype=np.float32)
                has_boot = res["truncs"].copy()
                if np.any(has_boot):
                    t_idx = np.nonzero(has_boot)[0]
                    t_obs_n = trainer.obs_norm.normalize(res["trunc_obs"][t_idx])
                    t_state_n = (
                        trainer.state_norm.normalize(res["trunc_state"][t_idx])
                        if trainer.is_central_critic
                        else res["trunc_state"][t_idx]
                    )
                    boot_vals[t_idx] = trainer.predict_values(t_obs_n, t_state_n)

                buf.add(
                    obs=obs_n,
                    state=state_n,
                    actions=actions,
                    action_masks=masks,
                    log_probs=log_probs,
                    rewards=res["rewards"],
                    values=values,
                    dones=np.zeros(num_workers, dtype=bool),  # horizon is truncation, never true terminal
                    truncs=res["truncs"],
                    bootstrap_values=boot_vals,
                    has_bootstrap=has_boot,
                )

                obs_raw = res["obs"]
                state_raw = res["state"]
                masks = res["mask"]
                reward_sum += float(np.mean(res["rewards"]))
                for k in REWARD_TERM_KEYS:
                    term_accum[k] += res["reward_terms"][k]
                env_steps += num_workers
                steps_this_run += num_workers

            # Bootstrap final step of rollout
            last_obs_n = trainer.obs_norm.normalize(obs_raw)
            last_state_n = trainer.state_norm.normalize(state_raw)
            last_vals = trainer.predict_values(last_obs_n, last_state_n)
            buf.compute_gae(last_values=last_vals, gamma=trainer.gamma, gae_lambda=trainer.gae_lambda)

            progress = min(1.0, env_steps / max(1, total_steps))
            stats = trainer.update(
                buf=buf,
                progress=progress,
                epochs=ppo_epochs,
                minibatch_size=minibatch_size,
            )
            stats["reward_mean"] = reward_sum / rollout_steps
            for k in REWARD_TERM_KEYS:
                stats[f"term_{k}"] = term_accum[k] / rollout_steps
            last_train_stats = stats

            elapsed = max(1e-3, time.monotonic() - t_start)
            sps = steps_this_run / elapsed
            print(
                f"  step={env_steps:5d}/{total_steps} | sps={sps:5.1f} | "
                f"stage={stage_idx}({CURRICULUM_STAGES[stage_idx]['name']}) | "
                f"rew={stats['reward_mean']:+.3f} | kl={stats['approx_kl']:.4f} | "
                f"ent={stats['entropy']:.3f} | vloss={stats['value_loss']:.4f} | "
                f"ev={stats['explained_var']:+.2f}"
            )

            # Periodic validation, best-model selection, and curriculum progression
            csv_row: dict[str, Any] | None = None
            if env_steps - last_eval_step >= eval_every or env_steps >= total_steps:
                last_eval_step = env_steps
                val = evaluate_policy(
                    trainer, scenarios=val_scenarios, seeds=val_seeds, horizon=val_horizon
                )
                last_val_stats = val
                improved = val["val_pax_wait"] < best_val_wait
                if improved:
                    best_val_wait = val["val_pax_wait"]
                    _atomic_torch_save(
                        trainer.export_best_checkpoint(
                            git_commit=git_commit,
                            env_steps=env_steps,
                            val_pax_wait=best_val_wait,
                        ),
                        best_ckpt_path,
                    )

                print(
                    f"  [VAL] step={env_steps:5d} | pax_wait={val['val_pax_wait']:.2f}±{val['val_pax_wait_std']:.2f}s "
                    f"(best={best_val_wait:.2f}s{' *NEW*' if improved else ''}) | "
                    f"amb_delay={val['val_amb_delay']:.2f}s | q={val['val_avg_queue']:.1f} | "
                    f"thru={val['val_throughput']:.0f} | back={val['val_backlog']:.1f} | "
                    f"tele={val['val_teleports']:.1f}"
                )

                csv_row = {
                    "algo": algo,
                    "env_steps": env_steps,
                    "val_horizon": val_horizon,
                    "curriculum_stage": stage_idx,
                    **val,
                    "approx_kl": round(stats["approx_kl"], 6),
                    "entropy": round(stats["entropy"], 6),
                    "value_loss": round(stats["value_loss"], 6),
                    "policy_loss": round(stats["policy_loss"], 6),
                    "explained_var": round(stats["explained_var"], 6),
                    "reward_mean": round(stats["reward_mean"], 6),
                }
                for k in REWARD_TERM_KEYS:
                    csv_row[f"term_{k}"] = round(stats[f"term_{k}"], 6)

                # Curriculum progression on step cap or validation criterion
                if stage_idx < len(CURRICULUM_STAGES) - 1:
                    stage_cfg = CURRICULUM_STAGES[stage_idx]
                    step_cap = int(stage_cfg["step_frac"] * total_steps)
                    val_gate = float(stage_cfg["wait_gate"])
                    if env_steps >= step_cap or (val_gate > 0.0 and val["val_pax_wait"] <= val_gate):
                        old_name = stage_cfg["name"]
                        stage_idx += 1
                        new_name = CURRICULUM_STAGES[stage_idx]["name"]
                        reason = "step_cap" if env_steps >= step_cap else f"val_wait<={val_gate:.1f}s"
                        print(f"  [CURRICULUM] Stage {stage_idx - 1} ({old_name}) -> {stage_idx} ({new_name}) [{reason}]")

            # Save resume state atomically BEFORE appending CSV to prevent duplicate rows on crash
            extra = {
                "env_steps": env_steps,
                "stage_idx": stage_idx,
                "best_val_wait": best_val_wait,
                "last_eval_step": last_eval_step,
                "py_rng_state": py_rng.getstate(),
                "np_rng_state": np.random.get_state(),
            }
            _atomic_torch_save(trainer.export_resume_state(extra), resume_ckpt_path)
            if csv_row is not None:
                _append_csv_row(curves_csv, csv_row)

    finally:
        vec.close()

    return {
        "algo": algo,
        "env_steps": env_steps,
        "stage_idx": stage_idx,
        "best_val_wait": best_val_wait,
        "last_train_stats": last_train_stats,
        "last_val_stats": last_val_stats,
        "best_ckpt_path": str(best_ckpt_path),
        "resume_ckpt_path": str(resume_ckpt_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train MAPPO / IPPO / IPPO-coop on 2x3 SUMO grid.")
    parser.add_argument("--algo", required=True, choices=VALID_ALGOS)
    parser.add_argument("--resume", action="store_true", help="Resume from checkpoints/<algo>_resume.pt.")
    parser.add_argument("--steps", type=int, default=3840, help="Total environment decision steps (each=5s).")
    parser.add_argument("--workers", type=int, default=4, help="Parallel spawned libsumo workers.")
    parser.add_argument("--rollout-steps", type=int, default=32, help="Decision steps per worker per PPO update.")
    parser.add_argument("--horizon", type=int, default=600, help="Training episode horizon (seconds).")
    parser.add_argument("--val-horizon", type=int, default=300, help="Validation episode horizon (seconds).")
    parser.add_argument("--eval-every", type=int, default=384, help="Validation interval in env steps.")
    parser.add_argument("--epochs", type=int, default=4, help="PPO update epochs per rollout.")
    parser.add_argument("--minibatch-size", type=int, default=256, help="Minibatch size (in agent-steps).")
    parser.add_argument("--seed", type=int, default=0, help="Training RNG seed.")
    args = parser.parse_args()

    train(
        algo=args.algo,
        total_steps=args.steps,
        num_workers=args.workers,
        rollout_steps=args.rollout_steps,
        horizon=args.horizon,
        val_horizon=args.val_horizon,
        eval_every=args.eval_every,
        ppo_epochs=args.epochs,
        minibatch_size=args.minibatch_size,
        resume=args.resume,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
