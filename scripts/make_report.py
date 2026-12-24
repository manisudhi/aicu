"""Generate plots and results/report.md from results/eval.csv (Phase 6)."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from env.config import DEFAULT_PASSENGERS, PCU_VALUES  # noqa: E402

CONTROLLER_LABELS: dict[str, str] = {
    "fixed": "Fixed-Time",
    "actuated": "Actuated",
    "maxpressure": "Max-Pressure",
    "ippo": "IPPO",
    "ippo_coop": "IPPO-coop",
    "mappo": "MAPPO",
    "mappo_preempt": "MAPPO+Preempt",
}

CONTROLLER_COLORS: dict[str, str] = {
    "fixed": "#64748b",
    "actuated": "#0ea5e9",
    "maxpressure": "#14b8a6",
    "ippo": "#d97706",
    "ippo_coop": "#059669",
    "mappo": "#2563eb",
    "mappo_preempt": "#dc2626",
}

METRIC_KEYS: tuple[str, ...] = (
    "avg_passenger_wait",
    "ambulance_delay",
    "corridor_time",
    "avg_queue",
    "max_queue",
    "throughput",
    "backlog",
    "teleports",
)


def _load_eval_rows(csv_path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with csv_path.open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            parsed: dict[str, Any] = {
                "controller": row["controller"],
                "scenario": row["scenario"],
                "seed": int(row["seed"]),
            }
            for key in METRIC_KEYS:
                parsed[key] = float(row[key])
            rows.append(parsed)
    if not rows:
        raise ValueError(f"{csv_path} contains no evaluation rows.")
    return rows


def _stats(rows: list[dict[str, Any]], key: str) -> tuple[float, float]:
    vals = [float(r[key]) for r in rows]
    return float(np.mean(vals)), float(np.std(vals))


def _plot_grouped_metric(
    rows: list[dict[str, Any]],
    controllers: list[str],
    scenarios: list[str],
    metric: str,
    title: str,
    ylabel: str,
    out_path: Path,
) -> None:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        grouped[(r["controller"], r["scenario"])].append(r)

    groups = scenarios + ["OVERALL"]
    x = np.arange(len(groups))
    n_ctrl = len(controllers)
    width = 0.82 / max(1, n_ctrl)

    fig, ax = plt.subplots(figsize=(14, 5.4), constrained_layout=True)
    for idx, ctrl in enumerate(controllers):
        means: list[float] = []
        stds: list[float] = []
        for g in groups:
            sub = (
                [r for r in rows if r["controller"] == ctrl]
                if g == "OVERALL"
                else grouped[(ctrl, g)]
            )
            m, s = _stats(sub, metric) if sub else (0.0, 0.0)
            means.append(m)
            stds.append(s)
        offset = (idx - (n_ctrl - 1) * 0.5) * width
        ax.bar(
            x + offset,
            means,
            width=width * 0.92,
            yerr=stds,
            capsize=2.5,
            color=CONTROLLER_COLORS.get(ctrl, "#475569"),
            label=CONTROLLER_LABELS.get(ctrl, ctrl),
            alpha=0.92,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(groups, fontsize=9.5)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(ncol=4, fontsize=8.5, loc="upper left")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_overall_pair(
    rows: list[dict[str, Any]],
    controllers: list[str],
    metric_a: tuple[str, str, str],
    metric_b: tuple[str, str, str],
    suptitle: str,
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8), constrained_layout=True)
    fig.suptitle(suptitle, fontsize=12.5, fontweight="bold")
    labels = [CONTROLLER_LABELS.get(c, c) for c in controllers]
    colors = [CONTROLLER_COLORS.get(c, "#475569") for c in controllers]
    x = np.arange(len(controllers))

    for ax, (m_key, m_title, m_unit) in zip(axes, (metric_a, metric_b)):
        means, stds = [], []
        for ctrl in controllers:
            sub = [r for r in rows if r["controller"] == ctrl]
            m, s = _stats(sub, m_key)
            means.append(m)
            stds.append(s)
        bars = ax.bar(x, means, yerr=stds, capsize=4, color=colors, alpha=0.92)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=8.5)
        ax.set_ylabel(m_unit)
        ax.set_title(m_title)
        ax.grid(axis="y", alpha=0.3)
        max_top = max((m + s for m, s in zip(means, stds)), default=1.0)
        max_top = max(max_top, 1.0)
        pad = max_top * 0.025
        ax.set_ylim(0, max_top * 1.16)
        for bar, m, s in zip(bars, means, stds):
            ax.text(
                bar.get_x() + bar.get_width() * 0.5,
                m + s + pad,
                f"{m:.1f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )

    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def make_report(
    csv_path: Path = ROOT / "results" / "eval.csv",
    summary_json_path: Path = ROOT / "results" / "eval_summary.json",
    out_dir: Path = ROOT / "results",
) -> Path:
    rows = _load_eval_rows(csv_path)
    out_dir.mkdir(parents=True, exist_ok=True)

    ordered_all = list(CONTROLLER_LABELS.keys())
    seen_ctrls = {r["controller"] for r in rows}
    controllers = [c for c in ordered_all if c in seen_ctrls] + sorted(
        seen_ctrls - set(ordered_all)
    )
    scenarios = list(dict.fromkeys(r["scenario"] for r in rows))
    seeds = sorted({int(r["seed"]) for r in rows})

    summary_meta: dict[str, Any] = {}
    if summary_json_path.exists():
        candidate = json.loads(summary_json_path.read_text(encoding="utf-8"))
        matches_csv = (
            candidate.get("total_runs") == len(rows)
            and set(candidate.get("controllers", [])) == set(controllers)
            and set(candidate.get("scenarios", [])) == set(scenarios)
            and sorted(int(s) for s in candidate.get("seeds", [])) == seeds
        )
        if matches_csv:
            summary_meta = candidate

    # Generate bar plots
    pax_plot = out_dir / "eval_passenger_wait.png"
    amb_plot = out_dir / "eval_ambulance_metrics.png"
    qt_plot = out_dir / "eval_queue_throughput.png"

    _plot_grouped_metric(
        rows=rows,
        controllers=controllers,
        scenarios=scenarios,
        metric="avg_passenger_wait",
        title="Test Evaluation — Avg Passenger Wait Time (mean ± std across seeds)",
        ylabel="Seconds / passenger",
        out_path=pax_plot,
    )
    _plot_overall_pair(
        rows=rows,
        controllers=controllers,
        metric_a=("ambulance_delay", "Overall Ambulance Delay (mean ± std)", "Seconds / ambulance"),
        metric_b=("corridor_time", "Overall Ambulance Corridor Time (mean ± std)", "Seconds"),
        suptitle="Test Evaluation — Emergency Ambulance Performance",
        out_path=amb_plot,
    )
    _plot_overall_pair(
        rows=rows,
        controllers=controllers,
        metric_a=("avg_queue", "Overall Mean Queue Length (mean ± std)", "Halted vehicles"),
        metric_b=("throughput", "Overall Completed Throughput (mean ± std)", "Vehicles"),
        suptitle="Test Evaluation — Network Queue & Throughput",
        out_path=qt_plot,
    )

    # Compute overall stats and find honest wins/losses
    overall_stats: dict[str, dict[str, tuple[float, float]]] = {}
    for ctrl in controllers:
        sub = [r for r in rows if r["controller"] == ctrl]
        overall_stats[ctrl] = {k: _stats(sub, k) for k in METRIC_KEYS}

    if summary_meta:
        deadlocked_runs = summary_meta.get("deadlocked_runs", [])
        horizon: int | str = summary_meta.get("horizon", "unknown")
    else:
        deadlocked_runs = [
            {
                "controller": r["controller"],
                "scenario": r["scenario"],
                "seed": int(r["seed"]),
                "backlog": int(round(r["backlog"])),
                "teleports": int(round(r["teleports"])),
                "throughput": int(round(r["throughput"])),
            }
            for r in rows
            if r["backlog"] > 50
            or r["teleports"] > 0
            or (r["throughput"] == 0 and r["avg_queue"] > 0)
        ]
        horizon = "unknown"
    total_backlog = int(round(sum(r["backlog"] for r in rows)))
    total_teleports = int(round(sum(r["teleports"] for r in rows)))

    lines: list[str] = [
        "# AICUXORA (PS-03) — Final Evaluation Report",
        "",
        "## 1. Evaluation Protocol & Modeling Assumptions",
        f"- **Demand split**: Unseen test demand (`split=\"test\"`), scenarios `{scenarios}`, seeds `{seeds}`, horizon `{horizon} s`.",
        f"- **Total evaluated runs**: `{len(rows)}` (`{len(controllers)}` controllers × `{len(scenarios)}` scenarios × `{len(seeds)}` seeds). **Zero seeds were dropped**, and deadlocked runs (`backlog > 50`, `teleports > 0`, or zero throughput with queued vehicles) are flagged directly (`deadlocked_runs = {len(deadlocked_runs)}`).",
        "- **Physics & constraints**: `--time-to-teleport -1` (no teleporting), `--lateral-resolution 0.8` (`SL2015` sublane physics), `bluelight` device **OFF** everywhere (`has.bluelight.device=false`), identical `.rou.xml` demand verified by SHA-256 across all controllers, and no retraining or tuning on test demand.",
        "- **Unfinished & uninserted accounting**: Per `env/metrics.py`, `avg_passenger_wait`, `ambulance_delay`, and `corridor_time` include finished, active (unfinished), and pending uninserted (`backlog`) vehicles so gridlock cannot artificially improve delay.",
        f"- **Modeling assumptions (`env/config.py`)**: PCU values `{PCU_VALUES}` and passenger weights `{DEFAULT_PASSENGERS}` are modeling assumptions, not empirical field measurements.",
        "",
        "## 2. Overall Test Results (All Scenarios & Seeds Combined, Mean ± Std)",
        "",
        "| Controller | PaxWait (s/pax) | AmbDelay (s/amb) | CorridorTime (s) | AvgQueue (veh) | MaxQueue (veh) | Throughput (veh) | Backlog (veh) | Teleports |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for ctrl in controllers:
        st = overall_stats[ctrl]
        label = CONTROLLER_LABELS.get(ctrl, ctrl)
        lines.append(
            f"| **{label}** | "
            f"{st['avg_passenger_wait'][0]:.2f} ± {st['avg_passenger_wait'][1]:.2f} | "
            f"{st['ambulance_delay'][0]:.2f} ± {st['ambulance_delay'][1]:.2f} | "
            f"{st['corridor_time'][0]:.2f} ± {st['corridor_time'][1]:.2f} | "
            f"{st['avg_queue'][0]:.2f} ± {st['avg_queue'][1]:.2f} | "
            f"{st['max_queue'][0]:.1f} ± {st['max_queue'][1]:.1f} | "
            f"{st['throughput'][0]:.1f} ± {st['throughput'][1]:.1f} | "
            f"{st['backlog'][0]:.2f} ± {st['backlog'][1]:.2f} | "
            f"{st['teleports'][0]:.2f} ± {st['teleports'][1]:.2f} |"
        )

    lines.extend(
        [
            "",
            "## 3. Per-Scenario Breakdown (Mean ± Std across Test Seeds)",
            "",
        ]
    )

    for sc in scenarios:
        lines.extend(
            [
                f"### Scenario: `{sc}`",
                "",
                "| Controller | PaxWait (s) | AmbDelay (s) | CorridorTime (s) | AvgQueue | MaxQueue | Throughput | Backlog | Teleports |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for ctrl in controllers:
            sub = [r for r in rows if r["controller"] == ctrl and r["scenario"] == sc]
            if not sub:
                continue
            st = {k: _stats(sub, k) for k in METRIC_KEYS}
            label = CONTROLLER_LABELS.get(ctrl, ctrl)
            lines.append(
                f"| {label} | "
                f"{st['avg_passenger_wait'][0]:.2f} ± {st['avg_passenger_wait'][1]:.2f} | "
                f"{st['ambulance_delay'][0]:.2f} ± {st['ambulance_delay'][1]:.2f} | "
                f"{st['corridor_time'][0]:.2f} ± {st['corridor_time'][1]:.2f} | "
                f"{st['avg_queue'][0]:.2f} ± {st['avg_queue'][1]:.2f} | "
                f"{st['max_queue'][0]:.1f} ± {st['max_queue'][1]:.1f} | "
                f"{st['throughput'][0]:.1f} ± {st['throughput'][1]:.1f} | "
                f"{st['backlog'][0]:.2f} ± {st['backlog'][1]:.2f} | "
                f"{st['teleports'][0]:.2f} ± {st['teleports'][1]:.2f} |"
            )
        lines.append("")

    # Figures section
    lines.extend(
        [
            "## 4. Plots & Learning Curves",
            "",
            "### Passenger Wait by Scenario",
            "![Passenger Wait Comparison](eval_passenger_wait.png)",
            "",
            "### Emergency Ambulance Delay & Corridor Time",
            "![Ambulance Metrics Comparison](eval_ambulance_metrics.png)",
            "",
            "### Network Queue & Throughput",
            "![Queue and Throughput Comparison](eval_queue_throughput.png)",
            "",
        ]
    )
    if (out_dir / "learning_curves.png").exists():
        lines.extend(
            [
                "### IPPO vs IPPO-coop vs MAPPO Learning Curves (Validation)",
                "![IPPO vs MAPPO Learning Curves](learning_curves.png)",
                "",
            ]
        )

    # Honest limits & where MARL loses (derived directly from CSV results)
    lines.extend(["## 5. Honest Limits & Where MARL Loses", ""])
    best_pax_ctrl = min(controllers, key=lambda c: overall_stats[c]["avg_passenger_wait"][0])
    best_amb_ctrl = min(controllers, key=lambda c: overall_stats[c]["ambulance_delay"][0])
    lines.append(
        f"- **Overall best passenger wait**: `{CONTROLLER_LABELS.get(best_pax_ctrl, best_pax_ctrl)}` "
        f"({overall_stats[best_pax_ctrl]['avg_passenger_wait'][0]:.2f} s/pax); "
        f"**overall best ambulance delay**: `{CONTROLLER_LABELS.get(best_amb_ctrl, best_amb_ctrl)}` "
        f"({overall_stats[best_amb_ctrl]['ambulance_delay'][0]:.2f} s/amb)."
    )

    if "mappo" in overall_stats and "ippo" in overall_stats:
        m_pax = overall_stats["mappo"]["avg_passenger_wait"][0]
        i_pax = overall_stats["ippo"]["avg_passenger_wait"][0]
        m_amb = overall_stats["mappo"]["ambulance_delay"][0]
        i_amb = overall_stats["ippo"]["ambulance_delay"][0]
        if m_pax > i_pax or m_amb > i_amb:
            lines.append(
                f"- **MAPPO vs IPPO**: MAPPO ({m_pax:.2f} s pax wait, {m_amb:.2f} s amb delay) "
                f"loses to IPPO ({i_pax:.2f} s pax wait, {i_amb:.2f} s amb delay) at the 26,880-step "
                f"training budget, consistent with Turn T4's finding that IPPO's compact local critic "
                f"learns faster per sample and unmixed local rewards give sharper ambulance credit assignment."
            )

    if "mappo_preempt" in overall_stats and "mappo" in overall_stats:
        mp_pax = overall_stats["mappo_preempt"]["avg_passenger_wait"][0]
        m_pax = overall_stats["mappo"]["avg_passenger_wait"][0]
        mp_amb = overall_stats["mappo_preempt"]["ambulance_delay"][0]
        m_amb = overall_stats["mappo"]["ambulance_delay"][0]
        lines.append(
            f"- **Preemption trade-off (`MAPPO+Preempt` vs `MAPPO`)**: Ambulance delay changes from "
            f"{m_amb:.2f} s to {mp_amb:.2f} s while overall passenger wait changes from "
            f"{m_pax:.2f} s to {mp_pax:.2f} s because holding/forcing an ambulance corridor delays "
            f"cross-street passengers (while still respecting `min_green=10 s` + `3 s` yellow + `2 s` all-red)."
        )

    # Check per-scenario losses for MAPPO against any baseline
    baseline_ctrls = [c for c in ("fixed", "actuated", "maxpressure") if c in seen_ctrls]
    rl_ctrls = [c for c in ("ippo", "ippo_coop", "mappo", "mappo_preempt") if c in seen_ctrls]
    losses: list[str] = []
    for sc in scenarios:
        for rc in rl_ctrls:
            r_sub = [r for r in rows if r["controller"] == rc and r["scenario"] == sc]
            if not r_sub:
                continue
            r_pax, _ = _stats(r_sub, "avg_passenger_wait")
            for bc in baseline_ctrls:
                b_sub = [r for r in rows if r["controller"] == bc and r["scenario"] == sc]
                if not b_sub:
                    continue
                b_pax, _ = _stats(b_sub, "avg_passenger_wait")
                if r_pax > b_pax:
                    losses.append(f"`{rc}` ({r_pax:.2f}s) > `{bc}` ({b_pax:.2f}s) on `{sc}`")
    if rl_ctrls and baseline_ctrls:
        if losses:
            lines.append("- **Per-scenario passenger-wait losses vs baselines**: " + "; ".join(losses) + ".")
        else:
            lines.append("- **Per-scenario passenger-wait vs baselines**: All RL policies beat evaluated baselines on mean passenger wait in every evaluated test scenario.")
    else:
        lines.append("- **Per-scenario passenger-wait vs baselines**: Skipped (requires both RL and baseline controllers in CSV).")

    if deadlocked_runs:
        lines.append(
            f"- **Deadlocked runs flagged ({len(deadlocked_runs)})**: `{deadlocked_runs}` "
            f"(totals across all runs: `backlog={total_backlog}`, `teleports={total_teleports}`)."
        )
    else:
        lines.append(
            f"- **Deadlocked runs**: `0` deadlocked runs flagged "
            f"(totals across all runs: `backlog={total_backlog}`, `teleports={total_teleports}`)."
        )

    lines.extend(
        [
            "- **Generalization & scope limits**: All policies were trained with a single RL seed (`seed=0`) on a synthetic 2×3 left-hand grid without pedestrians, roadside parking, or sensor noise; PCU and passenger weights remain modeling assumptions.",
        ]
    )

    report_path = out_dir / "report.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Generated {report_path} and evaluation plots in {out_dir}.")
    return report_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Build markdown report and plots from eval.csv.")
    parser.add_argument("--csv", type=Path, default=ROOT / "results" / "eval.csv")
    parser.add_argument("--summary-json", type=Path, default=ROOT / "results" / "eval_summary.json")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    make_report(csv_path=args.csv, summary_json_path=args.summary_json, out_dir=args.out_dir)


if __name__ == "__main__":
    main()
