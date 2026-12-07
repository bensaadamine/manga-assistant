"""Push every past evaluation row (outputs/<series>/metrics.csv) to MLflow, once.

    python scripts/track_backfill.py

Images and per-case scores are attached when outputs/<series>/eval/<run_id>/ still exists.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from manga import tracking


def main() -> None:
    for metrics in sorted(Path("outputs").glob("*/metrics.csv")):
        series = metrics.parent.name
        for rec in csv.DictReader(metrics.open(encoding="utf-8")):
            if "base=" in rec.get("note", ""):      # dropped experiment
                continue
            run_dir = metrics.parent / "eval" / rec["run_id"]
            per_case = images = None
            if (run_dir / "per_case.json").exists():
                per_case = json.loads((run_dir / "per_case.json").read_text("utf-8"))["cases"]
                images = sorted(run_dir.glob("*.png"))
                if len(images) != len(per_case):
                    images = None
            print(f"{series}/{rec['run_id']}")
            tracking.log_eval(rec, series=series, config={"seed": rec["seed"]},
                              per_case=per_case, images=images)


if __name__ == "__main__":
    main()
