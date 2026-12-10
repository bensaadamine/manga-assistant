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


def log_training(series: str, params: dict, logdir: Path, checkpoints: list[Path],
                 started: float) -> None:
    """One MLflow run per LoRA training: its settings, the loss curve, the checkpoints.

    kohya writes TensorBoard event files under <out>/logs; only those written by
    this run (newer than `started`) are read. Weights are NOT uploaded: they are
    DVC's job. Their names go in as a tag so the run points at them.
    """
    try:
        import mlflow
        from mlflow.entities import Metric
    except ImportError:
        print("mlflow not installed -> skipped (pip install mlflow)")
        return
    mlflow.set_tracking_uri(URI)
    mlflow.set_experiment(EXPERIMENT)
    from datetime import datetime
    with mlflow.start_run(run_name=f"train_{series}_{datetime.now():%m%d_%H%M}") as run:
        mlflow.set_tags({"series": series, "kind": "train",
                         "checkpoints": ", ".join(p.name for p in checkpoints)})
        mlflow.log_params(params)
        metrics = _tensorboard_scalars(Path(logdir), started)
        client = mlflow.tracking.MlflowClient()
        batch = [Metric(tag.replace("/", "_"), v, ts, step)
                 for tag, rows in metrics.items() for step, v, ts in rows]
        for i in range(0, len(batch), 1000):          # log_batch caps at 1000 metrics
            client.log_batch(run.info.run_id, metrics=batch[i:i + 1000])
        if not metrics:
            print("mlflow: no kohya TensorBoard logs found -> params only")
    print(f"mlflow -> training run {run.info.run_id} (mlflow ui --backend-store-uri {URI})")


def _tensorboard_scalars(logdir: Path, started: float) -> dict[str, list[tuple]]:
    """{tag: [(step, value, timestamp_ms), ...]} from event files newer than `started`."""
    try:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    except ImportError:
        print("tensorboard not installed -> loss curve not logged")
        return {}
    out: dict[str, list[tuple]] = {}
    for f in logdir.rglob("events.out.tfevents.*"):
        if f.stat().st_mtime < started:
            continue
        acc = EventAccumulator(str(f), size_guidance={"scalars": 0})   # 0 = keep every step
        acc.Reload()
        for tag in acc.Tags().get("scalars", []):
            out.setdefault(tag, []).extend(
                (e.step, float(e.value), int(e.wall_time * 1000)) for e in acc.Scalars(tag))
    return out
