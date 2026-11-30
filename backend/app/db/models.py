"""SQLAlchemy 2.0 ORM models for SafeGuard operational persistence."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from sqlalchemy import DateTime, Float, ForeignKey, Integer, JSON, String, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def utc_now() -> datetime:
    """Return timezone-aware UTC timestamp."""
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    """Declarative base for SafeGuard operational tables."""


class VideoSource(Base):
    """Registered live webcam or demo video source metadata."""

    __tablename__ = "video_sources"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(160), nullable=False)
    source_type: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    file_path: Mapped[str | None] = mapped_column(String(512), nullable=True)
    source_url: Mapped[str | None] = mapped_column(String(512), nullable=True)
    license_info: Mapped[str | None] = mapped_column(String(255), nullable=True)
    description: Mapped[str | None] = mapped_column(Text, nullable=True)
    duration_seconds: Mapped[float | None] = mapped_column(Float, nullable=True)
    fps: Mapped[float | None] = mapped_column(Float, nullable=True)
    width: Mapped[int | None] = mapped_column(Integer, nullable=True)
    height: Mapped[int | None] = mapped_column(Integer, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, nullable=False
    )

    sessions: Mapped[list[MonitoringSession]] = relationship(
        back_populates="video_source"
    )


class MonitoringSession(Base):
    """Persisted monitoring run distinguishing webcam vs demo video sessions."""

    __tablename__ = "monitoring_sessions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    stream_id: Mapped[str] = mapped_column(
        String(64), unique=True, nullable=False, index=True
    )
    session_type: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    video_source_id: Mapped[int | None] = mapped_column(
        ForeignKey("video_sources.id", ondelete="SET NULL"), nullable=True
    )
    model_version: Mapped[str] = mapped_column(String(128), nullable=False)
    status: Mapped[str] = mapped_column(
        String(32), default="active", nullable=False, index=True
    )
    frames_processed: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    workers_observed: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    violations_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    started_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, nullable=False
    )
    ended_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    metadata_json: Mapped[dict[str, Any]] = mapped_column(
        JSON, default=dict, nullable=False
    )

    video_source: Mapped[VideoSource | None] = relationship(back_populates="sessions")
    events: Mapped[list[ComplianceEventRecord]] = relationship(
        back_populates="session", cascade="all, delete-orphan"
    )
    metrics: Mapped[list[SystemMetric]] = relationship(back_populates="session")


class ComplianceEventRecord(Base):
    """Persisted PPE compliance event referencing filesystem evidence paths."""

    __tablename__ = "compliance_events"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    event_uid: Mapped[str] = mapped_column(
        String(64), unique=True, nullable=False, index=True
    )
    session_id: Mapped[int] = mapped_column(
        ForeignKey("monitoring_sessions.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    track_id: Mapped[int] = mapped_column(Integer, nullable=False, index=True)
    violation_type: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    event_timestamp: Mapped[float] = mapped_column(Float, nullable=False)
    video_timestamp: Mapped[float | None] = mapped_column(Float, nullable=True)
    frame_index: Mapped[int] = mapped_column(Integer, nullable=False)
    bbox_xyxy: Mapped[list[float]] = mapped_column(JSON, nullable=False)
    detection_metadata: Mapped[dict[str, Any]] = mapped_column(
        JSON, default=dict, nullable=False
    )
    original_frame_path: Mapped[str | None] = mapped_column(String(512), nullable=True)
    evidence_frame_path: Mapped[str | None] = mapped_column(String(512), nullable=True)
    video_clip_path: Mapped[str | None] = mapped_column(String(512), nullable=True)
    model_version: Mapped[str] = mapped_column(String(128), nullable=False)
    review_status: Mapped[str] = mapped_column(
        String(32), default="pending", nullable=False, index=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, nullable=False, index=True
    )

    session: Mapped[MonitoringSession] = relationship(back_populates="events")
    reviews: Mapped[list[AlertReview]] = relationship(
        back_populates="event",
        cascade="all, delete-orphan",
        order_by="AlertReview.reviewed_at.desc()",
    )


class AlertReview(Base):
    """Auditable human review record for a compliance event."""

    __tablename__ = "alert_reviews"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    event_id: Mapped[int] = mapped_column(
        ForeignKey("compliance_events.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    review_action: Mapped[str] = mapped_column(String(32), nullable=False)
    reviewer_id: Mapped[str] = mapped_column(String(128), nullable=False)
    reviewed_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, nullable=False
    )
    notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    dismissal_reason: Mapped[str | None] = mapped_column(String(128), nullable=True)

    event: Mapped[ComplianceEventRecord] = relationship(back_populates="reviews")


class SystemMetric(Base):
    """Persisted operational metrics snapshots linked optionally to a session."""

    __tablename__ = "system_metrics"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    session_id: Mapped[int | None] = mapped_column(
        ForeignKey("monitoring_sessions.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    recorded_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, nullable=False, index=True
    )
    metric_name: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    metric_value: Mapped[float] = mapped_column(Float, nullable=False)
    labels: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    model_version: Mapped[str] = mapped_column(String(128), nullable=False)

    session: Mapped[MonitoringSession | None] = relationship(back_populates="metrics")
