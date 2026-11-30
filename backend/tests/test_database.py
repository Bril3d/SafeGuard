"""TDD tests for Phase 1 SQLAlchemy models and Alembic migrations."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient
from sqlalchemy import inspect

from backend.app.config import get_settings
from backend.app.db.init_db import run_migrations
from backend.app.db.models import (
    AlertReview,
    ComplianceEventRecord,
    MonitoringSession,
    SystemMetric,
    VideoSource,
)
from backend.app.db.session import create_db_engine, create_session_factory
from backend.app.main import app


def test_alembic_upgrade_downgrade_and_idempotency(monkeypatch, tmp_path: Path) -> None:
    """Alembic cleanly migrates to head, downgrades to base, and re-upgrades."""
    db_file = tmp_path / "safeguard_mig.db"
    db_url = f"sqlite:///{db_file.as_posix()}"
    monkeypatch.setenv("SAFEGUARD_DATABASE_URL", db_url)
    get_settings.cache_clear()

    try:
        run_migrations(database_url=db_url, revision="head", direction="upgrade")
        # Calling upgrade head a second time must be a safe no-op.
        run_migrations(database_url=db_url, revision="head", direction="upgrade")

        engine = create_db_engine(db_url)
        inspector = inspect(engine)
        tables = set(inspector.get_table_names())
        assert {
            "video_sources",
            "monitoring_sessions",
            "compliance_events",
            "alert_reviews",
            "system_metrics",
            "alembic_version",
        }.issubset(tables)

        ce_cols = {col["name"] for col in inspector.get_columns("compliance_events")}
        assert {
            "id",
            "event_uid",
            "session_id",
            "track_id",
            "violation_type",
            "confidence",
            "event_timestamp",
            "video_timestamp",
            "frame_index",
            "bbox_xyxy",
            "detection_metadata",
            "original_frame_path",
            "evidence_frame_path",
            "video_clip_path",
            "model_version",
            "review_status",
            "created_at",
        }.issubset(ce_cols)

        ar_cols = {col["name"] for col in inspector.get_columns("alert_reviews")}
        assert {
            "id",
            "event_id",
            "review_action",
            "reviewer_id",
            "reviewed_at",
            "notes",
            "dismissal_reason",
        }.issubset(ar_cols)
        engine.dispose()

        run_migrations(database_url=db_url, revision="base", direction="downgrade")
        engine_after = create_db_engine(db_url)
        remaining = set(inspect(engine_after).get_table_names())
        assert "compliance_events" not in remaining
        assert "monitoring_sessions" not in remaining
        engine_after.dispose()
    finally:
        get_settings.cache_clear()


def test_models_persist_across_engine_restart(monkeypatch, tmp_path: Path) -> None:
    """Data across all 5 tables persists after disposing and recreating engine."""
    db_file = tmp_path / "safeguard_app.db"
    db_url = f"sqlite:///{db_file.as_posix()}"
    monkeypatch.setenv("SAFEGUARD_DATABASE_URL", db_url)
    get_settings.cache_clear()

    try:
        run_migrations(database_url=db_url)
        engine1 = create_db_engine(db_url)
        session_factory1 = create_session_factory(engine1)

        with session_factory1() as db:
            source = VideoSource(
                name="Site Demo Clip",
                source_type="demo_video",
                file_path="evidence/videos/demo.mp4",
                license_info="CC BY 4.0",
                duration_seconds=12.5,
                fps=25.0,
                width=1280,
                height=720,
            )
            db.add(source)
            db.flush()

            session = MonitoringSession(
                stream_id="demo-stream-1",
                session_type="demo_video",
                video_source_id=source.id,
                model_version="EXP-E-yolo11s-onnx",
                status="active",
                frames_processed=42,
                workers_observed=3,
                violations_count=1,
            )
            db.add(session)
            db.flush()

            event = ComplianceEventRecord(
                event_uid="evt-20261130-0001",
                session_id=session.id,
                track_id=7,
                violation_type="no_helmet",
                confidence=0.88,
                event_timestamp=1796076423.5,
                video_timestamp=4.2,
                frame_index=105,
                bbox_xyxy=[100.0, 50.0, 210.0, 340.0],
                detection_metadata={
                    "evidence_bbox_xyxy": [125.0, 52.0, 175.0, 98.0],
                    "confirmed_frames": 3,
                    "message": "Potential missing helmet on track #7",
                },
                original_frame_path=(
                    "evidence/sessions/demo-stream-1/evt-20261130-0001_orig.jpg"
                ),
                evidence_frame_path=(
                    "evidence/sessions/demo-stream-1/evt-20261130-0001_annotated.jpg"
                ),
                video_clip_path=None,
                model_version="EXP-E-yolo11s-onnx",
                review_status="pending",
            )
            db.add(event)
            db.flush()

            review = AlertReview(
                event_id=event.id,
                review_action="mark_false_alarm",
                reviewer_id="operator-1",
                notes="Hardhat obscured behind beam",
                dismissal_reason="occlusion",
            )
            event.review_status = "dismissed"
            db.add(review)

            metric = SystemMetric(
                session_id=session.id,
                metric_name="inference_ms",
                metric_value=49.7,
                labels={"provider": "CPUExecutionProvider"},
                model_version="EXP-E-yolo11s-onnx",
            )
            db.add(metric)
            db.commit()

        engine1.dispose()

        # Reconnect fresh engine simulating backend container restart
        engine2 = create_db_engine(db_url)
        session_factory2 = create_session_factory(engine2)
        with session_factory2() as db2:
            persisted = (
                db2.query(ComplianceEventRecord)
                .filter_by(event_uid="evt-20261130-0001")
                .one()
            )
            assert persisted.track_id == 7
            assert persisted.review_status == "dismissed"
            assert persisted.video_timestamp == 4.2
            assert persisted.evidence_frame_path.endswith("_annotated.jpg")
            assert persisted.session.session_type == "demo_video"
            assert persisted.session.video_source.license_info == "CC BY 4.0"
            assert len(persisted.reviews) == 1
            assert persisted.reviews[0].dismissal_reason == "occlusion"
            assert db2.query(SystemMetric).count() == 1
        engine2.dispose()
    finally:
        get_settings.cache_clear()


def test_settings_builds_postgres_url_and_health_hides_secrets(
    monkeypatch, tmp_path: Path
) -> None:
    """Env-based DB settings work without leaking passwords into /health."""
    db_file = tmp_path / "health_check.db"
    monkeypatch.setenv("SAFEGUARD_MODEL_PATH", "")
    monkeypatch.setenv("SAFEGUARD_DATABASE_URL", "")
    monkeypatch.setenv("SAFEGUARD_POSTGRES_HOST", "db.internal")
    monkeypatch.setenv("SAFEGUARD_POSTGRES_PORT", "5432")
    monkeypatch.setenv("SAFEGUARD_POSTGRES_DB", "safeguard_app")
    monkeypatch.setenv("SAFEGUARD_POSTGRES_USER", "safeguard_user")
    monkeypatch.setenv("SAFEGUARD_POSTGRES_PASSWORD", "super-secret-pw-999")
    get_settings.cache_clear()

    try:
        settings = get_settings()
        resolved = settings.resolved_database_url
        expected_url = (
            "postgresql+psycopg://safeguard_user:super-secret-pw-999"
            "@db.internal:5432/safeguard_app"
        )
        assert resolved == expected_url

        # Now point runtime to SQLite so TestClient starts cleanly without live PG host
        monkeypatch.setenv("SAFEGUARD_DATABASE_URL", f"sqlite:///{db_file.as_posix()}")
        get_settings.cache_clear()
        with TestClient(app) as client:
            res = client.get("/health")
            assert res.status_code == 200
            assert "super-secret-pw-999" not in res.text
    finally:
        get_settings.cache_clear()
