"""MLflow logging for evaluation runs. One MLflow run per metrics.csv row.

Local, no account: runs go to ./mlflow.db, images to ./mlruns/. Experiment
"manga-assistant", tag `series` per artist. Never fatal: if mlflow is missing,
a warning is printed and metrics.csv stays the record.

    mlflow ui --backend-store-uri sqlite:///mlflow.db     # -> http://localhost:5000
"""
from __future__ import annotations

import os
from pathlib import Path

URI = os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
EXPERIMENT = "manga-assistant"
NUMERIC = ("identity", "style_gap", "black_ratio", "midtone_ratio", "edge_density",
           "white_ratio", "pose_dist", "pose_kps", "fid", "outline_dist", "outline_cov")


def log_eval(record: dict, series: str, config: dict,
             per_case: list[dict] | None = None, images: list[Path] | None = None) -> None:
    try:
        import mlflow
    except ImportError:
        print("mlflow not installed -> skipped (pip install mlflow)")
        return
    mlflow.set_tracking_uri(URI)
    exp = mlflow.set_experiment(EXPERIMENT)
    # one MLflow run per run_id: a re-sync updates metrics, never duplicates
    found = mlflow.search_runs([exp.experiment_id], output_format="list",
                               filter_string=f"attributes.run_name = '{record['run_id']}'")
    if found:
        with mlflow.start_run(run_id=found[0].info.run_id) as run:
            mlflow.log_metrics({k: float(record[k]) for k in NUMERIC
                                if record.get(k) not in ("", None)})
        print(f"mlflow -> updated {record['run_id']}")
        return
    with mlflow.start_run(run_name=record["run_id"]) as run:
        mlflow.set_tags({"series": series, "baseline": record["baseline"],
                         "note": record.get("note", "")})
        mlflow.log_params({**config, "baseline": record["baseline"],
                           "lora": record["lora"] or "none", "n": record["n"]})
        mlflow.log_metrics({k: float(record[k]) for k in NUMERIC
                            if record.get(k) not in ("", None)})
        if per_case:
            cols = sorted({k for r in per_case for k in r})
            mlflow.log_table({c: [r.get(c) for r in per_case] for c in cols},
                             artifact_file="per_case.json")
        for p in images or []:
            mlflow.log_artifact(str(p), artifact_path="images")
    print(f"mlflow -> run {run.info.run_id} (mlflow ui --backend-store-uri {URI})")
