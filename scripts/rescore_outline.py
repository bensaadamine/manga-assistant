"""Add outline_dist / outline_cov to past runs from their saved images. No generation, no GPU.

    python scripts/rescore_outline.py            # every series in outputs/
    python scripts/track_backfill.py             # then sync MLflow

Updates outputs/<series>/metrics.csv and each run's per_case.json in place.
Do not run while an evaluate.py run is writing to the same series.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
from PIL import Image

from manga import evaluate, sketches
from manga.config import load


def main() -> None:
    for metrics in sorted(Path("outputs").glob("*/metrics.csv")):
        series = metrics.parent.name
        cfg = load(f"{series}_eval.yaml")
        reader = csv.DictReader(metrics.open(encoding="utf-8"))
        rows = list(reader)
        fields = list(reader.fieldnames) + [k for k in ("outline_dist", "outline_cov")
                                            if k not in reader.fieldnames]
        for rec in rows:
            run_dir = metrics.parent / "eval" / rec["run_id"]
            pc_file = run_dir / "per_case.json"
            if not pc_file.exists():
                continue
            pc = json.loads(pc_file.read_text("utf-8"))
            images = sorted(run_dir.glob("*.png"))
            if len(images) != len(pc["cases"]):
                print(f"{series}/{rec['run_id']}: {len(images)} images vs "
                      f"{len(pc['cases'])} cases, skipped")
                continue
            missing = {c["case"] for c in pc["cases"]
                       if not (Path(cfg.paths.outlines) / c["case"]).exists()}
            if missing:     # old run, outline since renamed or removed
                print(f"{series}/{rec['run_id']}: outline(s) gone {sorted(missing)}, skipped")
                continue
            ds, cs = [], []
            for case, img in zip(pc["cases"], images):
                outline = sketches.load_sketch(Path(cfg.paths.outlines) / case["case"])
                d, c = evaluate.outline_fidelity(outline, Image.open(img).convert("RGB"))
                case["outline_dist"], case["outline_cov"] = d, c
                if d == d:
                    ds.append(d)
                    cs.append(c)
            pc_file.write_text(json.dumps(pc, indent=2), encoding="utf-8")
            rec["outline_dist"] = round(float(np.mean(ds)), 2) if ds else ""
            rec["outline_cov"] = round(float(np.mean(cs)), 4) if cs else ""
            print(f"{series}/{rec['run_id']:24} outline_dist {rec['outline_dist']}  "
                  f"outline_cov {rec['outline_cov']}")
        with metrics.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            for rec in rows:
                w.writerow({k: rec.get(k, "") for k in fields})


if __name__ == "__main__":
    main()
