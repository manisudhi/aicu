"""Check the entire experiment matrix and summarize paired comparisons."""
import csv
from xml.etree import ElementTree
import numpy as np

from scripts.phase1 import OUT, CONTROLLERS, SUITES
from scripts.evaluate_v2 import ROOT, _file_sha256

METRICS = ("passenger_stopped_s", "avg_passenger_wait", "ambulance_stopped_s",
           "ambulance_delay", "corridor_time", "throughput")
EVENTS = ("conflict_green_events", "teleports", "deadlock_events", "invalid_route_events",
          "invalid_phase_requests", "preemption_timeout_events")


def report():
    with (OUT / "runs.csv").open() as f:
        rows = list(csv.DictReader(f))
    keys = [tuple(r[k] for k in ("split","scenario","seed","controller","duration_sec")) for r in rows]
    data = dict(zip(keys, rows))
    if len(data) != len(rows) or len({r["eval_id"] for r in rows}) != 1:
        raise ValueError("Duplicate or mixed runs")
    lines = ["# Phase 1 matched priority benchmark", "",
             f"{rows[0]['eval_id']} · {rows[0]['sumo_version']} · base {rows[0]['git_commit']} plus local Phase 1 edits.",
             "", "Run python -m scripts.phase1 from the repository root. Each controller runs alone and with the same LivePreemptionWrapper. Native actuated signals finish clearance before local takeover and restart on the same green after release.",
             "", "All 12 runs per case are checked against the route XML hash and ambulance count. Means weight episodes equally. Arrival counts are pooled. Times are seconds. Wait counts speed below 0.1 m/s plus pending insertion time. Delay counts fractional speed loss plus pending time. Passenger weights include ambulance weight 1. Legacy CSV fields avg_passenger_wait, avg_vehicle_wait and p95_wait are speed-loss metrics.",
             "", "Multi-ambulance demand ends at 300 s with 300 s additional clearance. Test and peak use fixed 1800 s windows. Incomplete trips contribute observed time only. Trip measures elapsed time from scheduled departure. Timeouts count scheduler releases. Deadlock flags use the backlog/teleport/zero-throughput heuristic.",
             "", "Paired differences subtract MAPPO with priority from the named policy with priority. Negative favors the named policy. Descriptive 95% paired bootstrap intervals resample five seeds within each scenario 10,000 times. These intervals exclude training variability.", ""]
    rng = np.random.default_rng(42)
    for split, scenarios, seeds, horizon in SUITES:
        groups = {ctrl: [] for ctrl in CONTROLLERS}
        for sc in scenarios:
            for seed in seeds:
                folder = "peak" if split == "peak_test" else split
                path = ROOT / "sumo_net/demand" / folder / f"{sc}_seed{seed}.rou.xml"
                digest = _file_sha256(path)
                count = sum(v.get("type") == "ambulance" for v in ElementTree.parse(path).findall("vehicle"))
                for ctrl in CONTROLLERS:
                    r = data.pop((split, sc, str(seed), ctrl, str(horizon)))
                    if r["demand_sha256"] != digest or int(r["ambulances"]) != count:
                        raise ValueError((path, ctrl, count, r["ambulances"]))
                    groups[ctrl].append(r)
        lines += [f"## {split} · {len(scenarios)*len(seeds)} pairs · {horizon} s", "",
                  "| Controller | Priority | Pax wait | Pax delay | Amb wait | Amb delay | Amb trip | Throughput | Amb arrived | Timeouts |",
                  "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        def series(ctrl, metric):
            return np.array([float(r[metric]) for r in groups[ctrl]])
        for ctrl in groups:
            live = ctrl.endswith("_live")
            if bool(series(ctrl, "priority_junction_steps").sum()) != live:
                raise ValueError(ctrl)
            means = " | ".join(f"{series(ctrl,m).mean():.2f}" for m in METRICS)
            arrived, total, timeouts = (int(series(ctrl,m).sum()) for m in ("amb_arrived","ambulances",EVENTS[-1]))
            lines.append(f"| {ctrl.removesuffix('_live')} | {'on' if live else 'off'} | {means} | {arrived}/{total} | {timeouts} |")
        lines.append("")
        samples = rng.integers(len(seeds), size=(10000, len(scenarios), len(seeds)))
        for policy in ("ippo", "ippo_coop"):
            lines.append(f"**{policy} vs MAPPO, both with priority**")
            lines.append("")
            for metric, label in zip(METRICS[:4], ("Passenger wait", "Passenger delay", "Ambulance wait", "Ambulance delay")):
                diff = series(policy + "_live", metric) - series("mappo_live", metric)
                boot = diff.reshape(len(scenarios), -1)[np.arange(len(scenarios))[:, None], samples].mean(axis=(1, 2))
                lo, hi = np.percentile(boot, [2.5, 97.5])
                lines.append(f"- {label} difference {diff.mean():+.2f} [{lo:+.2f}, {hi:+.2f}], lower in {(diff<0).sum()}/{len(diff)} pairs")
            lines.append("")
        lines.append("")
    if data:
        raise ValueError("Unexpected runs")
    lines += ["## Recorded events", ""] + [f"- {m} {sum(int(r[m]) for r in rows)}" for m in EVENTS]
    lines += ["", "## File hashes at report generation", ""]
    for file in [OUT/"runs.csv", *sorted((ROOT/"checkpoints").glob("*_best.pt")), ROOT/"sumo_net/grid_2x3.net.xml",
                 *(ROOT/f for f in ("scripts/phase1.py","scripts/evaluate_v2.py","env/traffic_env.py","env/metrics.py","backend/preemption.py","baselines/emergency.py"))]:
        lines.append(f"- {file.relative_to(ROOT).as_posix()} {_file_sha256(file)}")
    (OUT / "report.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


if __name__ == "__main__":
    report()
