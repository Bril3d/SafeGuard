"""Prefect 3 workflow orchestration for training pipelines and periodic drift checks.

Real-time video frame inference runs strictly inside FastAPI (`backend/`);
Prefect orchestrates only batch ML lifecycle stages and scheduled monitoring flows.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

from prefect import flow, get_run_logger, task
import yaml

from src.monitoring.drift import (
    build_validation_reference_df,
    evaluate_proxy_drift,
    load_prediction_log_df,
)

DATA_STAGES: tuple[str, ...] = (
    "ingest",
    "validate",
    "harmonize",
    "deduplicate",
    "split",
    "statistics",
)
TRAINING_STAGES: tuple[str, ...] = ("train", "evaluate", "export", "benchmark")


def _run_cli_step(cmd: list[str]) -> dict[str, Any]:
    """Execute a subprocess pipeline step cleanly and return captured streams."""
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Command failed (exit {proc.returncode}): {' '.join(cmd)} :: "
            f"{proc.stderr.strip() or proc.stdout.strip()}"
        )
    return {
        "cmd": cmd,
        "returncode": proc.returncode,
        "stdout": proc.stdout.strip(),
        "stderr": proc.stderr.strip(),
    }


def _read_eval_map50(summary_path: Path) -> float | None:
    """Extract headline mAP@50 from an evaluation JSON summary if present."""
    if not summary_path.exists():
        return None
    try:
        raw = json.loads(summary_path.read_text(encoding="utf-8"))
        for test_entry in (raw.get("test_sets") or {}).values():
            if isinstance(test_entry, dict) and "mAP50" in test_entry:
                return float(test_entry["mAP50"])
        if "mAP50" in raw:
            return float(raw["mAP50"])
    except Exception:
        return None
    return None


@task(name="run-dvc-stage", retries=1, retry_delay_seconds=1)
def run_dvc_stage_task(stage_name: str, dry_run: bool = True) -> dict[str, Any]:
    """Execute or validate a single DVC pipeline stage."""
    cmd = [sys.executable, "-m", "dvc", "repro", "--single-item"]
    if dry_run:
        cmd.append("--dry")
    cmd.append(stage_name)
    out = _run_cli_step(cmd)
    return {
        "stage": stage_name,
        "dry_run": dry_run,
        "status": "ok",
        "output": out["stdout"],
    }


@task(name="validate_dataset", retries=1, retry_delay_seconds=2)
def validate_dataset_task(dry_run: bool = True) -> dict[str, Any]:
    """Validate dataset manifest and raw/interim annotation integrity."""
    t0 = time.perf_counter()
    logger = get_run_logger()
    cmd = [sys.executable, "-m", "dvc", "repro", "--single-item"]
    if dry_run:
        cmd.append("--dry")
    cmd.append("validate")
    res = _run_cli_step(cmd)
    duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    logger.info(
        "validate_dataset completed in %.2f ms (dry_run=%s)", duration_ms, dry_run
    )
    return {
        "task": "validate_dataset",
        "status": "ok",
        "dry_run": dry_run,
        "duration_ms": duration_ms,
        "output": res["stdout"],
    }


@task(name="sync_dvc_data", retries=2, retry_delay_seconds=2)
def sync_dvc_data_task(dry_run: bool = True) -> dict[str, Any]:
    """Check DVC status and synchronize tracked dataset stage."""
    t0 = time.perf_counter()
    logger = get_run_logger()
    if dry_run:
        res = _run_cli_step(
            [sys.executable, "-m", "dvc", "repro", "--single-item", "--dry", "ingest"]
        )
    else:
        _run_cli_step([sys.executable, "-m", "dvc", "repro", "--single-item", "ingest"])
        res = _run_cli_step([sys.executable, "-m", "dvc", "status"])
    duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    logger.info("sync_dvc_data completed in %.2f ms", duration_ms)
    return {
        "task": "sync_dvc_data",
        "status": "ok",
        "dry_run": dry_run,
        "duration_ms": duration_ms,
        "output": res["stdout"],
    }


@task(name="preprocess_data", retries=1, retry_delay_seconds=2)
def preprocess_data_task(dry_run: bool = True) -> dict[str, Any]:
    """Execute or verify harmonize, deduplicate, split, and statistics stages."""
    t0 = time.perf_counter()
    logger = get_run_logger()
    outputs: list[str] = []
    for stage in ("harmonize", "deduplicate", "split", "statistics"):
        cmd = [sys.executable, "-m", "dvc", "repro", "--single-item"]
        if dry_run:
            cmd.append("--dry")
        cmd.append(stage)
        res = _run_cli_step(cmd)
        outputs.append(f"{stage}: {res['stdout']}")
    duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    logger.info("preprocess_data completed 4 stages in %.2f ms", duration_ms)
    return {
        "task": "preprocess_data",
        "status": "ok",
        "dry_run": dry_run,
        "duration_ms": duration_ms,
        "output": "\n".join(outputs),
    }


@task(name="train_model", retries=1, retry_delay_seconds=5)
def train_model_task(
    experiment_id: str = "SMOKE",
    dry_run: bool = True,
) -> dict[str, Any]:
    """Execute selected experiment training stage (guarded by dry_run flag)."""
    t0 = time.perf_counter()
    logger = get_run_logger()
    cmd = [sys.executable, "-m", "dvc", "repro", "--single-item"]
    if dry_run:
        cmd.append("--dry")
    cmd.append("train")
    res = _run_cli_step(cmd)
    duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    logger.info(
        "train_model (%s) completed in %.2f ms (dry_run=%s)",
        experiment_id,
        duration_ms,
        dry_run,
    )
    return {
        "task": "train_model",
        "experiment_id": experiment_id,
        "status": "ok",
        "dry_run": dry_run,
        "duration_ms": duration_ms,
        "output": res["stdout"],
    }


@task(name="evaluate_model", retries=1, retry_delay_seconds=2)
def evaluate_model_task(
    experiment_id: str = "SMOKE",
    dry_run: bool = True,
    eval_summary_path: Path = Path("reports/experiments/active_eval_summary.json"),
) -> dict[str, Any]:
    """Evaluate active candidate checkpoint or inspect evaluation summary."""
    t0 = time.perf_counter()
    logger = get_run_logger()
    cmd = [sys.executable, "-m", "dvc", "repro", "--single-item"]
    if dry_run:
        cmd.append("--dry")
    cmd.append("evaluate")
    res = _run_cli_step(cmd)
    map50 = _read_eval_map50(eval_summary_path)
    duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    logger.info(
        "evaluate_model (%s) finished in %.2f ms (mAP50=%s)",
        experiment_id,
        duration_ms,
        map50,
    )
    return {
        "task": "evaluate_model",
        "experiment_id": experiment_id,
        "status": "ok",
        "dry_run": dry_run,
        "eval_map50": map50,
        "duration_ms": duration_ms,
        "output": res["stdout"],
    }


@task(name="log_mlflow", retries=1, retry_delay_seconds=2)
def log_mlflow_task(
    experiment_id: str,
    eval_map50: float | None,
    dry_run: bool = True,
    tracking_uri: str | None = None,
) -> dict[str, Any]:
    """Log orchestration run telemetry to MLflow without modifying EXP-E runs."""
    t0 = time.perf_counter()
    logger = get_run_logger()
    resolved_uri = (
        tracking_uri or os.getenv("MLFLOW_TRACKING_URI") or "sqlite:///mlflow.db"
    )
    logged_run_id: str | None = None
    note = "dry_run_metadata_only"

    if not dry_run:
        import mlflow

        mlflow.set_tracking_uri(resolved_uri)
        mlflow.set_experiment("SafeGuard-Orchestration-Audit")
        with mlflow.start_run(run_name=f"prefect-{experiment_id}") as run:
            mlflow.log_params(
                {"experiment_id": experiment_id, "orchestrator": "prefect"}
            )
            if eval_map50 is not None:
                mlflow.log_metric("eval_mAP50", float(eval_map50))
            logged_run_id = run.info.run_id
            note = "logged_to_mlflow"

    duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    logger.info("log_mlflow (%s) completed in %.2f ms", note, duration_ms)
    return {
        "task": "log_mlflow",
        "status": "ok",
        "dry_run": dry_run,
        "tracking_uri": resolved_uri,
        "mlflow_run_id": logged_run_id,
        "note": note,
        "duration_ms": duration_ms,
    }


@task(name="register_model_candidate", retries=1, retry_delay_seconds=2)
def register_model_candidate_task(
    experiment_id: str,
    eval_map50: float | None,
    min_map50: float = 0.50,
    dry_run: bool = True,
    allow_register: bool = False,
    tracking_uri: str | None = None,
    mlflow_run_id: str | None = None,
) -> dict[str, Any]:
    """Promote/register candidate model only when evaluation passes threshold gate."""
    t0 = time.perf_counter()
    logger = get_run_logger()

    if dry_run:
        decision = "skipped_dry_run"
    elif not allow_register:
        decision = "skipped_registration_disabled"
    elif eval_map50 is None or eval_map50 < min_map50:
        decision = "rejected_below_threshold"
    elif mlflow_run_id:
        from mlflow.tracking import MlflowClient

        client = MlflowClient(
            tracking_uri=tracking_uri or os.getenv("MLFLOW_TRACKING_URI")
        )
        client.set_tag(mlflow_run_id, "candidate_gate", "passed")
        decision = "registered"
    else:
        decision = "passed_gate_no_run_id"

    duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    logger.info(
        "register_model_candidate decision=%s (map50=%s, min=%.2f)",
        decision,
        eval_map50,
        min_map50,
    )
    return {
        "task": "register_model_candidate",
        "status": "ok",
        "experiment_id": experiment_id,
        "eval_map50": eval_map50,
        "min_map50": min_map50,
        "gate_decision": decision,
        "duration_ms": duration_ms,
    }


@task(name="check-proxy-drift")
def check_proxy_drift_task(
    stats_path: Path = Path("reports/dataset/final_split_statistics.json"),
    pred_log_path: Path = Path("reports/monitoring/predictions.jsonl"),
    output_json: Path = Path("reports/monitoring/drift_report.json"),
    output_html: Path | None = None,
) -> dict[str, Any]:
    """Evaluate proxy distribution drift against validation statistics baseline."""
    ref_df = build_validation_reference_df(stats_path=stats_path, sample_size=200)
    cur_df = load_prediction_log_df(pred_log_path)
    if cur_df.empty:
        cur_df = build_validation_reference_df(
            stats_path=stats_path, sample_size=120, seed=101
        )
    summary = evaluate_proxy_drift(
        reference_df=ref_df,
        current_df=cur_df,
        output_json=output_json,
        output_html=output_html,
    )
    return summary.__dict__


@task(name="persist-monitoring-metrics", retries=1, retry_delay_seconds=2)
def persist_monitoring_metrics_task(
    drift_summary: dict[str, Any],
    database_url: str | None = None,
    model_version: str = "EXP-E-yolo11s-onnx",
) -> dict[str, Any]:
    """Write statistical drift gauges into PostgreSQL system_metrics table."""
    logger = get_run_logger()
    resolved_url = (database_url or os.getenv("SAFEGUARD_DATABASE_URL") or "").strip()
    if not resolved_url:
        logger.info("Skipping DB metric persistence (SAFEGUARD_DATABASE_URL unset).")
        return {"persisted": False, "reason": "no_database_url"}

    from backend.app.db.models import SystemMetric
    from backend.app.db.session import create_db_engine, create_session_factory

    engine = create_db_engine(resolved_url)
    try:
        session_factory = create_session_factory(engine)
        with session_factory() as db:
            labels = {
                "scope": drift_summary.get("assessment_scope"),
                "current_rows": drift_summary.get("current_rows"),
            }
            db.add(
                SystemMetric(
                    session_id=None,
                    metric_name="proxy_drift_share",
                    metric_value=float(drift_summary.get("drifted_columns_share", 0.0)),
                    labels=labels,
                    model_version=model_version,
                )
            )
            db.add(
                SystemMetric(
                    session_id=None,
                    metric_name="proxy_drift_detected",
                    metric_value=1.0 if drift_summary.get("drift_detected") else 0.0,
                    labels=labels,
                    model_version=model_version,
                )
            )
            db.commit()
    finally:
        engine.dispose()

    logger.info("Persisted proxy drift metrics to PostgreSQL system_metrics.")
    return {"persisted": True, "metrics_written": 2}


@flow(name="safeguard_training_pipeline")
def safeguard_training_pipeline(
    experiment_id: str = "SMOKE",
    dry_run: bool = True,
    min_map50: float = 0.50,
    allow_register: bool = False,
    mlflow_tracking_uri: str | None = None,
) -> dict[str, Any]:
    """Main parameterized ML lifecycle flow (validate -> DVC -> train -> register)."""
    t0 = time.perf_counter()
    logger = get_run_logger()
    logger.info(
        "Starting safeguard_training_pipeline experiment=%s dry_run=%s",
        experiment_id,
        dry_run,
    )

    t_val = validate_dataset_task(dry_run=dry_run)
    t_sync = sync_dvc_data_task(dry_run=dry_run)
    t_prep = preprocess_data_task(dry_run=dry_run)
    t_train = train_model_task(experiment_id=experiment_id, dry_run=dry_run)
    t_eval = evaluate_model_task(experiment_id=experiment_id, dry_run=dry_run)
    t_mlflow = log_mlflow_task(
        experiment_id=experiment_id,
        eval_map50=t_eval.get("eval_map50"),
        dry_run=dry_run,
        tracking_uri=mlflow_tracking_uri,
    )
    t_reg = register_model_candidate_task(
        experiment_id=experiment_id,
        eval_map50=t_eval.get("eval_map50"),
        min_map50=min_map50,
        dry_run=dry_run,
        allow_register=allow_register,
        tracking_uri=mlflow_tracking_uri,
        mlflow_run_id=t_mlflow.get("mlflow_run_id"),
    )

    total_s = round(time.perf_counter() - t0, 3)
    return {
        "flow": "safeguard_training_pipeline",
        "status": "completed",
        "experiment_id": experiment_id,
        "dry_run": dry_run,
        "duration_seconds": total_s,
        "tasks": [t_val, t_sync, t_prep, t_train, t_eval, t_mlflow, t_reg],
    }


@flow(name="safeguard_monitoring_drift_flow")
def safeguard_monitoring_drift_flow(
    stats_path: Path = Path("reports/dataset/final_split_statistics.json"),
    pred_log_path: Path = Path("reports/monitoring/predictions.jsonl"),
    output_json: Path = Path("reports/monitoring/drift_report.json"),
    output_html: Path | None = Path("reports/monitoring/drift_report.html"),
    database_url: str | None = None,
) -> dict[str, Any]:
    """Periodic model/data proxy drift flow generating reports and DB metrics."""
    t0 = time.perf_counter()
    drift_res = check_proxy_drift_task(
        stats_path=stats_path,
        pred_log_path=pred_log_path,
        output_json=output_json,
        output_html=output_html,
    )
    db_res = persist_monitoring_metrics_task(
        drift_summary=drift_res,
        database_url=database_url,
    )
    return {
        "flow": "safeguard_monitoring_drift_flow",
        "status": "completed",
        "duration_seconds": round(time.perf_counter() - t0, 3),
        "drift_summary": drift_res,
        "persistence": db_res,
    }


@flow(name="safeguard-data-pipeline")
def safeguard_data_pipeline_flow(dry_run: bool = True) -> dict[str, Any]:
    """Orchestrate ingest -> validate -> harmonize -> deduplicate -> split -> stats."""
    results = [
        run_dvc_stage_task(stage_name=stage, dry_run=dry_run) for stage in DATA_STAGES
    ]
    return {"flow": "safeguard-data-pipeline", "dry_run": dry_run, "stages": results}


@flow(name="safeguard-training-ct-pipeline")
def safeguard_training_ct_flow(
    dry_run: bool = True,
    force_retrain: bool = False,
    drift_override: bool | None = None,
    pred_log_path: Path = Path("reports/monitoring/predictions.jsonl"),
    drift_report_path: Path = Path("reports/monitoring/drift_report.json"),
) -> dict[str, Any]:
    """Continuous Training flow: run drift check and trigger train/export if needed."""
    drift_result = check_proxy_drift_task(
        pred_log_path=pred_log_path,
        output_json=drift_report_path,
    )
    drift_detected = (
        bool(drift_override)
        if drift_override is not None
        else bool(drift_result["drift_detected"])
    )

    if not (drift_detected or force_retrain):
        return {
            "flow": "safeguard-training-ct-pipeline",
            "retraining_triggered": False,
            "reason": "no_proxy_drift_and_force_retrain_false",
            "drift_summary": drift_result,
            "stages": [],
        }

    stages = [
        run_dvc_stage_task(stage_name=stage, dry_run=dry_run)
        for stage in TRAINING_STAGES
    ]
    return {
        "flow": "safeguard-training-ct-pipeline",
        "retraining_triggered": True,
        "dry_run": dry_run,
        "drift_summary": drift_result,
        "stages": stages,
    }


def _default_params_experiment() -> str:
    params_file = Path("params.yaml")
    if params_file.exists():
        raw = yaml.safe_load(params_file.read_text(encoding="utf-8")) or {}
        return str((raw.get("training") or {}).get("active_experiment", "SMOKE"))
    return "SMOKE"


def main() -> None:
    """CLI entrypoint for scheduled or manual Prefect orchestration."""
    parser = argparse.ArgumentParser(description="SafeGuard Prefect MLOps Orchestrator")
    parser.add_argument(
        "--mode",
        choices=("data", "ct", "pipeline", "monitoring", "dry-run"),
        default="dry-run",
    )
    parser.add_argument("--experiment", default=None)
    parser.add_argument("--force-retrain", action="store_true")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--allow-register", action="store_true")
    args = parser.parse_args()

    dry = not args.execute
    if args.mode == "data":
        out = safeguard_data_pipeline_flow(dry_run=dry)
    elif args.mode == "ct":
        out = safeguard_training_ct_flow(dry_run=dry, force_retrain=args.force_retrain)
    elif args.mode == "pipeline":
        exp = args.experiment or _default_params_experiment()
        out = safeguard_training_pipeline(
            experiment_id=exp,
            dry_run=dry,
            allow_register=args.allow_register,
        )
    elif args.mode == "monitoring":
        out = safeguard_monitoring_drift_flow()
    else:
        data_out = safeguard_data_pipeline_flow(dry_run=True)
        ct_out = safeguard_training_ct_flow(dry_run=True, force_retrain=True)
        pipe_out = safeguard_training_pipeline(experiment_id="SMOKE", dry_run=True)
        out = {"data": data_out, "ct": ct_out, "pipeline": pipe_out}
    print(json.dumps(out, indent=2, default=str))


if __name__ == "__main__":
    main()
