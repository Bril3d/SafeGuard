"""TDD unit tests for Prefect workflow orchestration and Evidently drift checks."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import yaml

from src.monitoring.drift import evaluate_proxy_drift
from src.orchestration.prefect_flows import (
    DATA_STAGES,
    TRAINING_STAGES,
    safeguard_data_pipeline_flow,
    safeguard_training_ct_flow,
)


def test_evidently_proxy_drift_detects_severe_confidence_and_class_shift(
    tmp_path: Path,
) -> None:
    ref_df = pd.DataFrame(
        {
            "class_name": ["helmet", "person", "vest", "helmet", "person"] * 10,
            "confidence": [0.85, 0.88, 0.82, 0.86, 0.84] * 10,
            "bbox_area_norm": [0.003, 0.035, 0.008, 0.0025, 0.03] * 10,
        }
    )
    shifted_df = pd.DataFrame(
        {
            "class_name": ["no_helmet", "no_helmet", "gloves", "no_helmet", "person"]
            * 10,
            "confidence": [0.31, 0.29, 0.33, 0.28, 0.35] * 10,
            "bbox_area_norm": [0.0005, 0.0006, 0.0004, 0.0007, 0.005] * 10,
        }
    )

    out_json = tmp_path / "drift.json"
    out_html = tmp_path / "drift.html"
    summary = evaluate_proxy_drift(
        reference_df=ref_df,
        current_df=shifted_df,
        output_json=out_json,
        output_html=out_html,
        drift_share_threshold=0.5,
    )
    assert summary.assessment_scope == "proxy_statistical_only_without_ground_truth"
    assert summary.drift_detected is True
    assert summary.drifted_columns_share >= 0.5
    assert out_json.exists()
    assert out_html.exists()


def test_prefect_data_and_ct_flows_skip_and_trigger_cleanly(
    monkeypatch, tmp_path: Path
) -> None:
    executed: list[tuple[str, bool]] = []

    def _fake_stage(stage_name: str, dry_run: bool = True):
        executed.append((stage_name, dry_run))
        return {"stage": stage_name, "dry_run": dry_run, "status": "ok"}

    monkeypatch.setattr(
        "src.orchestration.prefect_flows.run_dvc_stage_task.fn", _fake_stage
    )
    # Run Prefect data flow cleanly via mock task callable.
    monkeypatch.setattr(
        "src.orchestration.prefect_flows.run_dvc_stage_task", _fake_stage
    )
    monkeypatch.setattr(
        "src.orchestration.prefect_flows.check_proxy_drift_task",
        lambda **_kwargs: {
            "drift_detected": False,
            "drifted_columns_share": 0.0,
        },
    )

    data_res = safeguard_data_pipeline_flow(dry_run=True)
    assert len(data_res["stages"]) == len(DATA_STAGES)
    assert [s for s, _ in executed] == list(DATA_STAGES)

    executed.clear()
    ct_skip = safeguard_training_ct_flow(
        dry_run=True, force_retrain=False, drift_override=False
    )
    assert ct_skip["retraining_triggered"] is False
    assert executed == []

    ct_run = safeguard_training_ct_flow(
        dry_run=True, force_retrain=False, drift_override=True
    )
    assert ct_run["retraining_triggered"] is True
    assert [s for s, _ in executed] == list(TRAINING_STAGES)


def test_safeguard_training_pipeline_runs_all_seven_tasks_and_gates_registration(
    monkeypatch,
) -> None:
    """Main Prefect training flow executes 7 ordered tasks and gates registration."""
    from src.orchestration.prefect_flows import safeguard_training_pipeline

    def _fake_cmd(cmd: list[str]):
        return {"cmd": cmd, "returncode": 0, "stdout": "ok", "stderr": ""}

    monkeypatch.setattr("src.orchestration.prefect_flows._run_cli_step", _fake_cmd)
    monkeypatch.setattr(
        "src.orchestration.prefect_flows._read_eval_map50",
        lambda _path: 0.42,
    )

    dry_out = safeguard_training_pipeline(
        experiment_id="SMOKE",
        dry_run=True,
        min_map50=0.50,
        allow_register=False,
    )
    assert dry_out["status"] == "completed"
    assert dry_out["duration_seconds"] >= 0.0
    task_names = [t["task"] for t in dry_out["tasks"]]
    assert task_names == [
        "validate_dataset",
        "sync_dvc_data",
        "preprocess_data",
        "train_model",
        "evaluate_model",
        "log_mlflow",
        "register_model_candidate",
    ]
    assert dry_out["tasks"][-1]["gate_decision"] == "skipped_dry_run"

    rejected_out = safeguard_training_pipeline(
        experiment_id="SMOKE",
        dry_run=False,
        min_map50=0.50,
        allow_register=True,
    )
    assert rejected_out["tasks"][-1]["gate_decision"] == "rejected_below_threshold"


def test_monitoring_drift_flow_persists_system_metrics(tmp_path: Path) -> None:
    """Periodic monitoring flow generates Evidently report and stores SystemMetric."""
    from sqlalchemy import select
    from backend.app.db.init_db import run_migrations
    from backend.app.db.models import SystemMetric
    from backend.app.db.session import create_db_engine, create_session_factory
    from src.orchestration.prefect_flows import safeguard_monitoring_drift_flow

    db_url = f"sqlite:///{(tmp_path / 'prefect_mon.db').as_posix()}"
    run_migrations(database_url=db_url)
    pred_log = tmp_path / "predictions.jsonl"
    out_json = tmp_path / "drift.json"
    out_html = tmp_path / "drift.html"

    res = safeguard_monitoring_drift_flow(
        pred_log_path=pred_log,
        output_json=out_json,
        output_html=out_html,
        database_url=db_url,
    )
    assert res["status"] == "completed"
    assert out_json.exists()
    assert out_html.exists()

    engine = create_db_engine(db_url)
    with create_session_factory(engine)() as db:
        metrics = list(db.scalars(select(SystemMetric)).all())
        names = {m.metric_name for m in metrics}
        assert "proxy_drift_share" in names
        assert "proxy_drift_detected" in names
    engine.dispose()


def test_prefect_yaml_defines_deployments_and_safe_defaults() -> None:
    """prefect.yaml registers main training and periodic drift deployments safely."""
    prefect_file = Path("prefect.yaml")
    assert prefect_file.exists()
    cfg = yaml.safe_load(prefect_file.read_text(encoding="utf-8"))
    deployments = {d["name"]: d for d in cfg.get("deployments", [])}
    assert "safeguard-training-manual" in deployments
    assert "safeguard-monitoring-periodic" in deployments

    train_dep = deployments["safeguard-training-manual"]
    assert train_dep["work_pool"]["name"] == "safeguard-pool"
    assert train_dep["parameters"]["dry_run"] is True
    assert train_dep["parameters"]["allow_register"] is False

    mon_dep = deployments["safeguard-monitoring-periodic"]
    assert mon_dep["work_pool"]["name"] == "safeguard-pool"
    assert len(mon_dep.get("schedules", [])) >= 1
