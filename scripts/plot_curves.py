"""Plot learning curves from results/learning_curves.csv with baseline reference lines."""

from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from baselines.fixed_time import FixedTimeController  # noqa: E402
from baselines.max_pressure import MaxPressureController  # noqa: E402
from env.config import MARL_CONFIG  # noqa: E402
from env.traffic_env import TrafficEnv  # noqa: E402
from scripts.train import VAL_SCENARIOS, VAL_SEEDS  # noqa: E402

RESULTS_DIR = ROOT / "results"
CSV_PATH = RESULTS_DIR / "learning_curves.csv"
PNG_PATH = RESULTS_DIR / "learning_curves.png"

ALGO_STYLE = {
    "mappo": ("#1d4ed8", "MAPPO (central critic + coop)"),
    "ippo_coop": ("#0f766e", "IPPO-coop (local critic + coop)"),
    "ippo": ("#b45309", "IPPO (local critic + local)"),
}


def eval_baseline_refs(horizon: int = 300) -> dict[str, dict[str, float]]:
    refs: dict[str, dict[str, float]] = {}
    for name, cls in (("fixed", FixedTimeController), ("maxpressure", MaxPressureController)):
        waits, ambs = [], []
        for scenario in VAL_SCENARIOS:
            for seed in VAL_SEEDS:
                ctrl = cls()
                ctrl.reset()
                env = TrafficEnv(scenario=scenario, seed=seed, horizon=horizon, split="train")
                try:
                    obs, info = env.reset()
                    done = False
                    while not done:
                        obs, _, done, info = env.step(ctrl.act(obs, info))
                    m = env.get_metrics()
                    waits.append(float(m["avg_passenger_wait"]))
                    ambs.append(float(m["ambulance_delay"]))
                finally:
                    env.close()
        refs[name] = {
            "pax_wait": float(np.mean(waits)),
            "pax_wait_std": float(np.std(waits)),
            "amb_delay": float(np.mean(ambs)),
        }
    return refs


def main(val_horizon: int | None = None) -> None:
    if not CSV_PATH.exists():
        raise FileNotFoundError(f"Missing {CSV_PATH}. Run scripts/train.py first.")

    # Deduplicate by (algo, env_steps), keeping latest row
    dedup: dict[tuple[str, int], dict[str, float]] = {}
    with CSV_PATH.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            algo = row["algo"]
            parsed = {k: float(v) for k, v in row.items() if k != "algo" and v != ""}
            dedup[(algo, int(parsed["env_steps"]))] = parsed

    if not dedup:
        raise ValueError(f"{CSV_PATH} contains no rows.")

    data: dict[str, list[dict[str, float]]] = defaultdict(list)
    for (algo, _), parsed in dedup.items():
        data[algo].append(parsed)
    for algo in data:
        data[algo].sort(key=lambda r: r["env_steps"])

    horizons = {
        int(r["val_horizon"]) for rows in data.values() for r in rows if "val_horizon" in r
    }
    if val_horizon is None:
        if len(horizons) == 1:
            val_horizon = next(iter(horizons))
        elif len(horizons) > 1:
            raise ValueError(f"Mixed val_horizon values in {CSV_PATH}: {sorted(horizons)}")
        else:
            val_horizon = 600

    refs = eval_baseline_refs(horizon=val_horizon)
    print(f"Validation refs (horizon={val_horizon}s, scenarios={VAL_SCENARIOS}, seeds={VAL_SEEDS}):")
    for k, v in refs.items():
        print(f"  {k:12s}: pax_wait={v['pax_wait']:.2f}±{v['pax_wait_std']:.2f}s | amb_delay={v['amb_delay']:.2f}s")

    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5), constrained_layout=True)
    fig.suptitle(
        "AICUXORA (PS-03) — MAPPO vs IPPO-coop vs IPPO Training & Validation Curves",
        fontsize=13,
        fontweight="bold",
    )

    # Panel 1: Validation Passenger Delay + reference lines
    ax = axes[0, 0]
    for algo, rows in data.items():
        color, label = ALGO_STYLE.get(algo, ("#444444", algo))
        xs = [r["env_steps"] for r in rows]
        ys = [r["val_pax_wait"] for r in rows]
        ax.plot(xs, ys, marker="o", markersize=3.5, linewidth=2.0, color=color, label=label)
    ax.axhline(refs["maxpressure"]["pax_wait"], color="#111827", linestyle="--", linewidth=1.4, label=f"MaxPressure ({refs['maxpressure']['pax_wait']:.1f}s)")
    ax.axhline(refs["fixed"]["pax_wait"], color="#6b7280", linestyle=":", linewidth=1.5, label=f"Fixed-Time ({refs['fixed']['pax_wait']:.1f}s)")
    ax.set_title("Validation Avg Passenger Wait (lower is better)")
    ax.set_xlabel("Env Steps (5 s each)")
    ax.set_ylabel("Seconds / passenger")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7.5)

    # Panel 2: Validation Ambulance Delay
    ax = axes[0, 1]
    for algo, rows in data.items():
        color, label = ALGO_STYLE.get(algo, ("#444444", algo))
        ax.plot([r["env_steps"] for r in rows], [r["val_amb_delay"] for r in rows], marker="o", markersize=3.5, color=color, label=algo)
    ax.axhline(refs["maxpressure"]["amb_delay"], color="#111827", linestyle="--", linewidth=1.2, label="MaxPressure")
    ax.axhline(refs["fixed"]["amb_delay"], color="#6b7280", linestyle=":", linewidth=1.3, label="Fixed-Time")
    ax.set_title("Validation Ambulance Delay")
    ax.set_xlabel("Env Steps")
    ax.set_ylabel("Seconds / ambulance")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7.5)

    # Panel 3: KL Divergence & Entropy
    ax = axes[0, 2]
    ax2 = ax.twinx()
    for algo, rows in data.items():
        color, _ = ALGO_STYLE.get(algo, ("#444444", algo))
        xs = [r["env_steps"] for r in rows]
        ax.plot(xs, [r["approx_kl"] for r in rows], color=color, linewidth=1.6, label=f"{algo} KL")
        ax2.plot(xs, [r["entropy"] for r in rows], color=color, linestyle="--", alpha=0.7, linewidth=1.2, label=f"{algo} ent")
    target_kl = float(MARL_CONFIG["target_kl"])
    ax.axhline(target_kl, color="#dc2626", linestyle=":", linewidth=1.0, label=f"target KL ({target_kl})")
    ax.set_title("Approx KL (solid) & Entropy (dashed)")
    ax.set_xlabel("Env Steps")
    ax.set_ylabel("Approx KL")
    ax2.set_ylabel("Entropy")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, loc="upper left")

    # Panel 4: Value Loss & Explained Variance
    ax = axes[1, 0]
    for algo, rows in data.items():
        color, _ = ALGO_STYLE.get(algo, ("#444444", algo))
        ax.plot([r["env_steps"] for r in rows], [r["value_loss"] for r in rows], color=color, linewidth=1.6, label=f"{algo} vloss")
    ax.set_title("Critic Value Loss (MSE on norm returns)")
    ax.set_xlabel("Env Steps")
    ax.set_ylabel("Value Loss")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7.5)

    # Panel 5: Teleports & Backlog
    ax = axes[1, 1]
    for algo, rows in data.items():
        color, _ = ALGO_STYLE.get(algo, ("#444444", algo))
        xs = [r["env_steps"] for r in rows]
        ax.plot(xs, [r["val_teleports"] for r in rows], color=color, linewidth=1.6, label=f"{algo} teleports")
        ax.plot(xs, [r["val_backlog"] for r in rows], color=color, linestyle=":", alpha=0.7, label=f"{algo} backlog")
    ax.set_title("Validation Teleports (solid) & Backlog (dotted)")
    ax.set_xlabel("Env Steps")
    ax.set_ylabel("Count")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7.5)

    # Panel 6: MAPPO Reward Terms Breakdown
    ax = axes[1, 2]
    target_algo = "mappo" if "mappo" in data else next(iter(data.keys()))
    rows = data[target_algo]
    xs = [r["env_steps"] for r in rows]
    for key in (
        "term_delay",
        "term_ambulance_delay",
        "term_ambulance_progress",
        "term_box_block",
        "term_spillback",
        "term_backlog",
        "term_starvation",
        "term_switch_cost",
    ):
        ax.plot(xs, [r.get(key, 0.0) for r in rows], linewidth=1.3, label=key.replace("term_", ""))
    ax.set_title(f"{target_algo.upper()} Reward Terms (scaled)")
    ax.set_xlabel("Env Steps")
    ax.set_ylabel("Scaled Reward Term")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, ncol=2)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(PNG_PATH, dpi=150)
    plt.close(fig)
    print(f"Saved learning curves plot to {PNG_PATH}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot MARL learning curves with baseline references.")
    parser.add_argument("--val-horizon", type=int, default=None, help="Override validation horizon (s).")
    args = parser.parse_args()
    main(val_horizon=args.val_horizon)
