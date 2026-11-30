"""Initial SafeGuard application schema (Phase 1).

Revision ID: 0001_initial_safeguard
Revises:
Create Date: 2026-11-30 23:12:00
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa

revision = "0001_initial_safeguard"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "video_sources",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("name", sa.String(length=160), nullable=False),
        sa.Column("source_type", sa.String(length=32), nullable=False),
        sa.Column("file_path", sa.String(length=512), nullable=True),
        sa.Column("source_url", sa.String(length=512), nullable=True),
        sa.Column("license_info", sa.String(length=255), nullable=True),
        sa.Column("description", sa.Text(), nullable=True),
        sa.Column("duration_seconds", sa.Float(), nullable=True),
        sa.Column("fps", sa.Float(), nullable=True),
        sa.Column("width", sa.Integer(), nullable=True),
        sa.Column("height", sa.Integer(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_video_sources_source_type", "video_sources", ["source_type"], unique=False
    )

    op.create_table(
        "monitoring_sessions",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("stream_id", sa.String(length=64), nullable=False),
        sa.Column("session_type", sa.String(length=32), nullable=False),
        sa.Column("video_source_id", sa.Integer(), nullable=True),
        sa.Column("model_version", sa.String(length=128), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("frames_processed", sa.Integer(), nullable=False),
        sa.Column("workers_observed", sa.Integer(), nullable=False),
        sa.Column("violations_count", sa.Integer(), nullable=False),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("ended_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("metadata_json", sa.JSON(), nullable=False),
        sa.ForeignKeyConstraint(
            ["video_source_id"], ["video_sources.id"], ondelete="SET NULL"
        ),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_monitoring_sessions_stream_id",
        "monitoring_sessions",
        ["stream_id"],
        unique=True,
    )
    op.create_index(
        "ix_monitoring_sessions_session_type",
        "monitoring_sessions",
        ["session_type"],
        unique=False,
    )
    op.create_index(
        "ix_monitoring_sessions_status", "monitoring_sessions", ["status"], unique=False
    )

    op.create_table(
        "compliance_events",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("event_uid", sa.String(length=64), nullable=False),
        sa.Column("session_id", sa.Integer(), nullable=False),
        sa.Column("track_id", sa.Integer(), nullable=False),
        sa.Column("violation_type", sa.String(length=64), nullable=False),
        sa.Column("confidence", sa.Float(), nullable=False),
        sa.Column("event_timestamp", sa.Float(), nullable=False),
        sa.Column("video_timestamp", sa.Float(), nullable=True),
        sa.Column("frame_index", sa.Integer(), nullable=False),
        sa.Column("bbox_xyxy", sa.JSON(), nullable=False),
        sa.Column("detection_metadata", sa.JSON(), nullable=False),
        sa.Column("original_frame_path", sa.String(length=512), nullable=True),
        sa.Column("evidence_frame_path", sa.String(length=512), nullable=True),
        sa.Column("video_clip_path", sa.String(length=512), nullable=True),
        sa.Column("model_version", sa.String(length=128), nullable=False),
        sa.Column("review_status", sa.String(length=32), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(
            ["session_id"], ["monitoring_sessions.id"], ondelete="CASCADE"
        ),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_compliance_events_event_uid",
        "compliance_events",
        ["event_uid"],
        unique=True,
    )
    op.create_index(
        "ix_compliance_events_session_id",
        "compliance_events",
        ["session_id"],
        unique=False,
    )
    op.create_index(
        "ix_compliance_events_track_id", "compliance_events", ["track_id"], unique=False
    )
    op.create_index(
        "ix_compliance_events_violation_type",
        "compliance_events",
        ["violation_type"],
        unique=False,
    )
    op.create_index(
        "ix_compliance_events_review_status",
        "compliance_events",
        ["review_status"],
        unique=False,
    )
    op.create_index(
        "ix_compliance_events_created_at",
        "compliance_events",
        ["created_at"],
        unique=False,
    )

    op.create_table(
        "alert_reviews",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("event_id", sa.Integer(), nullable=False),
        sa.Column("review_action", sa.String(length=32), nullable=False),
        sa.Column("reviewer_id", sa.String(length=128), nullable=False),
        sa.Column("reviewed_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("notes", sa.Text(), nullable=True),
        sa.Column("dismissal_reason", sa.String(length=128), nullable=True),
        sa.ForeignKeyConstraint(
            ["event_id"], ["compliance_events.id"], ondelete="CASCADE"
        ),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_alert_reviews_event_id", "alert_reviews", ["event_id"], unique=False
    )

    op.create_table(
        "system_metrics",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("session_id", sa.Integer(), nullable=True),
        sa.Column("recorded_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("metric_name", sa.String(length=128), nullable=False),
        sa.Column("metric_value", sa.Float(), nullable=False),
        sa.Column("labels", sa.JSON(), nullable=False),
        sa.Column("model_version", sa.String(length=128), nullable=False),
        sa.ForeignKeyConstraint(
            ["session_id"], ["monitoring_sessions.id"], ondelete="SET NULL"
        ),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_system_metrics_session_id", "system_metrics", ["session_id"], unique=False
    )
    op.create_index(
        "ix_system_metrics_recorded_at", "system_metrics", ["recorded_at"], unique=False
    )
    op.create_index(
        "ix_system_metrics_metric_name", "system_metrics", ["metric_name"], unique=False
    )


def downgrade() -> None:
    op.drop_index("ix_system_metrics_metric_name", table_name="system_metrics")
    op.drop_index("ix_system_metrics_recorded_at", table_name="system_metrics")
    op.drop_index("ix_system_metrics_session_id", table_name="system_metrics")
    op.drop_table("system_metrics")

    op.drop_index("ix_alert_reviews_event_id", table_name="alert_reviews")
    op.drop_table("alert_reviews")

    op.drop_index("ix_compliance_events_created_at", table_name="compliance_events")
    op.drop_index("ix_compliance_events_review_status", table_name="compliance_events")
    op.drop_index("ix_compliance_events_violation_type", table_name="compliance_events")
    op.drop_index("ix_compliance_events_track_id", table_name="compliance_events")
    op.drop_index("ix_compliance_events_session_id", table_name="compliance_events")
    op.drop_index("ix_compliance_events_event_uid", table_name="compliance_events")
    op.drop_table("compliance_events")

    op.drop_index("ix_monitoring_sessions_status", table_name="monitoring_sessions")
    op.drop_index(
        "ix_monitoring_sessions_session_type", table_name="monitoring_sessions"
    )
    op.drop_index("ix_monitoring_sessions_stream_id", table_name="monitoring_sessions")
    op.drop_table("monitoring_sessions")

    op.drop_index("ix_video_sources_source_type", table_name="video_sources")
    op.drop_table("video_sources")
