"""Phase 6 smoke test: short 7-controller eval, report/plot generation, run_demo --check."""

from __future__ import annotations

import csv
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.evaluate_all import CONTROLLERS, CSV_COLUMNS, run_evaluation  # noqa: E402
from scripts.make_report import make_report  # noqa: E402


def main() -> None:
    tmp_dir = Path(tempfile.mkdtemp(prefix="smoke_phase6_"))
    try:
        out_csv = tmp_dir / "eval.csv"
        out_json = tmp_dir / "eval_summary.json"

        print("[TEST 1] Short test evaluation (2 scenarios x 1 seed x 7 controllers, 120s)...")
        run_evaluation(
            controllers=CONTROLLERS,
            scenarios=("cars_light", "mixed"),
            seeds=(100,),
            horizon=120,
            workers=4,
            out_csv=out_csv,
            out_json=out_json,
        )
        assert out_csv.exists(), "Short eval.csv not created."
        assert out_json.exists(), "Short eval_summary.json not created."

        with out_csv.open("r", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            assert tuple(reader.fieldnames or ()) == CSV_COLUMNS, (
                f"Unexpected CSV columns: {reader.fieldnames}"
            )
            rows = list(reader)
        assert len(rows) == len(CONTROLLERS) * 2, f"Expected 14 rows, got {len(rows)}"
        expected_keys = {(c, s, 100) for c in CONTROLLERS for s in ("cars_light", "mixed")}
        actual_keys = {(r["controller"], r["scenario"], int(r["seed"])) for r in rows}
        assert actual_keys == expected_keys, f"Unexpected run keys: {expected_keys ^ actual_keys}"

        summary = json.loads(out_json.read_text(encoding="utf-8"))
        assert len(summary["demand_hashes"]) == 2
        print("  [OK] All 7 controllers evaluated with identical test demand and valid CSV schema.")

        print("[TEST 2] Report & bar plot generation...")
        report_path = make_report(csv_path=out_csv, summary_json_path=out_json, out_dir=tmp_dir)
        assert report_path.exists(), "report.md was not generated."
        for png in (
            "eval_passenger_wait.png",
            "eval_ambulance_metrics.png",
            "eval_queue_throughput.png",
        ):
            assert (tmp_dir / png).exists() and (tmp_dir / png).stat().st_size > 1024, (
                f"Missing or empty plot: {png}"
            )
        report_text = report_path.read_text(encoding="utf-8")
        assert "assumptions" in report_text.lower()
        assert "Honest Limits" in report_text
        print("  [OK] report.md and bar plots generated cleanly.")

        print("[TEST 3] run_demo.py --check ...")
        res = subprocess.run(
            [sys.executable, str(ROOT / "run_demo.py"), "--check"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, f"run_demo.py --check failed:\n{res.stdout}\n{res.stderr}"
        print(f"  {res.stdout.strip()}")

        print("\nPhase 6 smoke test PASSED.")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
