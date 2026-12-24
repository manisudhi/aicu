from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

from backend.protocol import get_controller_spec
from env.config import ROOT

_ROW_RE = re.compile(r"^\|\s*(.+?)\s*\|\s*(.+?)\s*\|\s*$")


def _clean_cell(val: str) -> str:
    return val.replace("**", "").strip()


def _parse_num_pm(cell: str) -> tuple[float | None, float | None]:
    txt = _clean_cell(cell)
    if "±" in txt:
        parts = txt.split("±", 1)
        try:
            return round(float(parts[0].strip()), 2), round(float(parts[1].strip()), 2)
        except ValueError:
            return None, None
    try:
        return round(float(txt), 2), None
    except ValueError:
        return None, None


def _map_controller_name(raw_name: str) -> str:
    cleaned = _clean_cell(raw_name)
    display_map = {
        "Fixed-Time": "Fixed",
        "fixed": "Fixed",
        "fixed_live": "Fixed + Priority",
        "Actuated": "Actuated",
        "actuated": "Actuated",
        "actuated_live": "Actuated + Priority",
        "Max-Pressure": "Max-Pressure",
        "maxpressure": "Max-Pressure",
        "maxpressure_live": "Max-Pressure + Priority",
        "IPPO": "IPPO",
        "ippo_live": "IPPO + Priority",
        "IPPO-coop": "IPPO-coop",
        "ippo_coop_live": "Coop IPPO + Priority",
        "MAPPO": "MAPPO",
        "mappo_live": "MAPPO + Priority",
        "MAPPO+Preempt": "MAPPO+Preempt",
        "p3_ippo_advisory": "IPPO Corridor (Advisory)",
        "p3_ippo_coop_advisory": "Coop IPPO Corridor (Advisory)",
        "p3_mappo_advisory": "MAPPO Corridor (Advisory)",
    }
    if cleaned in display_map:
        return display_map[cleaned]
    spec = get_controller_spec(cleaned)
    if spec is not None:
        return spec.label
    return cleaned


def _checkpoint_prefix() -> str:
    ckpt = ROOT / "checkpoints" / "mappo_best.pt"
    if not ckpt.exists():
        return "unknown"
    h = hashlib.sha256()
    with ckpt.open("rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()[:12]


def _parse_table_rows(lines: list[str], start_idx: int) -> list[list[str]]:
    rows: list[list[str]] = []
    i = start_idx
    while i < len(lines):
        line = lines[i].strip()
        if not line:
            if rows:
                break
            i += 1
            continue
        if not line.startswith("|"):
            if rows:
                break
            i += 1
            continue
        cells = [_clean_cell(c) for c in line.strip("|").split("|")]
        i += 1
        if all(set(c) <= {"-", ":"} for c in cells if c):
            continue
        rows.append(cells)
    return rows


def _parse_held_out_suite(report_path: Path, summary_path: Path) -> dict[str, Any] | None:
    if not report_path.exists():
        return None
    lines = report_path.read_text(encoding="utf-8").splitlines()
    summary_meta: dict[str, Any] = {}
    if summary_path.exists():
        try:
            summary_meta = json.loads(summary_path.read_text(encoding="utf-8"))
        except Exception:
            summary_meta = {}

    total_runs = int(summary_meta.get("total_runs", 175))
    horizon = int(summary_meta.get("horizon", 1800))
    ckpt = _checkpoint_prefix()

    header_idx = None
    for idx, line in enumerate(lines):
        if line.strip().startswith("## 2."):
            header_idx = idx + 1
            break
    if header_idx is None:
        return None

    table = _parse_table_rows(lines, header_idx)
    if len(table) < 2:
        return None

    rows_out: list[dict[str, Any]] = []
    for raw in table[1:]:
        if len(raw) < 7:
            continue
        pax_wait, pax_std = _parse_num_pm(raw[1])
        amb_delay, amb_std = _parse_num_pm(raw[2])
        corridor_t, _ = _parse_num_pm(raw[3])
        queue_avg, queue_std = _parse_num_pm(raw[4])
        max_queue, _ = _parse_num_pm(raw[5])
        throughput, _ = _parse_num_pm(raw[6])
        rows_out.append(
            {
                "controller": _map_controller_name(raw[0]),
                "pax_wait": pax_wait,
                "pax_wait_std": pax_std,
                "amb_delay": amb_delay,
                "amb_delay_std": amb_std,
                "queue": queue_avg,
                "queue_std": queue_std,
                "corridor_time": corridor_t,
                "max_queue": max_queue,
                "throughput": throughput,
                "arrived": "-",
            }
        )

    return {
        "id": "held_out_baseline",
        "label": "Held-Out (175)",
        "title": "EVALUATION & PROVENANCE",
        "meta": f"SUMO / libsumo · sumo_net/grid_2x3.net.xml · {total_runs} runs · {horizon}s horizon · checkpoint {ckpt}",
        "footnote": "Held-out evaluation artifacts from the repository; live KPIs above come directly from SUMO.",
        "rows": rows_out,
    }


def _parse_final_suites(final_report_path: Path) -> list[dict[str, Any]]:
    if not final_report_path.exists():
        return []
    lines = final_report_path.read_text(encoding="utf-8").splitlines()
    suites: list[dict[str, Any]] = []
    wanted = {
        "test": "Corridor Test (25)",
        "peak_test": "Peak Test (5)",
        "multi_amb": "Multi-Amb (30)",
        "stress": "Stress Suite (20)",
        "unseen": "Unseen Suite (20)",
    }
    ckpt = _checkpoint_prefix()

    for idx, line in enumerate(lines):
        stripped = line.strip()
        if not stripped.startswith("## "):
            continue
        heading = stripped[3:].strip()
        suite_key = heading.split("·", 1)[0].strip()
        if suite_key not in wanted:
            continue
        table = _parse_table_rows(lines, idx + 1)
        if len(table) < 2:
            continue
        rows_out: list[dict[str, Any]] = []
        for raw in table[1:]:
            if len(raw) < 6:
                continue
            wait_sec, _ = _parse_num_pm(raw[1])
            pax_delay, _ = _parse_num_pm(raw[2])
            amb_delay, _ = _parse_num_pm(raw[3])
            amb_trip, _ = _parse_num_pm(raw[4])
            arrived = raw[5]
            rows_out.append(
                {
                    "controller": _map_controller_name(raw[0]),
                    "pax_wait": pax_delay,
                    "raw_wait": wait_sec,
                    "amb_delay": amb_delay,
                    "queue": None,
                    "corridor_time": amb_trip,
                    "arrived": arrived,
                }
            )
        suites.append(
            {
                "id": f"corridor_{suite_key}",
                "label": wanted[suite_key],
                "title": f"CORRIDOR BENCHMARK · {heading.upper()}",
                "meta": f"SUMO / libsumo · sumo_net/grid_2x3.net.xml · {heading} · checkpoint {ckpt}",
                "footnote": "Corridor evaluation suite (Pax delay, Ambulance delay, Amb trip & arrivals); Queue column N/A in this table.",
                "rows": rows_out,
            }
        )
    return suites


def load_evaluation_payload() -> dict[str, Any]:
    suites: list[dict[str, Any]] = []
    held_out = _parse_held_out_suite(
        ROOT / "results" / "report.md",
        ROOT / "results" / "eval_summary.json",
    )
    if held_out is not None:
        suites.append(held_out)
    suites.extend(_parse_final_suites(ROOT / "results" / "final" / "report.md"))
    default_id = suites[0]["id"] if suites else ""
    return {
        "default_suite_id": default_id,
        "suites": suites,
    }
