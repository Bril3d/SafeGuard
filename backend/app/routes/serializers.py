"""Shared Pydantic serialization helpers for persistent sessions and alerts."""

from __future__ import annotations

from backend.app.db.models import (
    ComplianceEventRecord,
    MonitoringSession,
    VideoSource,
)
from backend.app.schemas import (
    AlertReviewSchema,
    MonitoringSessionSchema,
    PersistentAlertSchema,
    VideoSourceSchema,
)


def serialize_video_source(rec: VideoSource) -> VideoSourceSchema:
    """Convert SQLAlchemy VideoSource ORM model to strict Pydantic schema."""
    return VideoSourceSchema(
        id=rec.id,
        name=rec.name,
        source_type=rec.source_type,
        file_path=rec.file_path,
        source_url=rec.source_url,
        license_info=rec.license_info,
        description=rec.description,
        duration_seconds=rec.duration_seconds,
        fps=rec.fps,
        width=rec.width,
        height=rec.height,
        stream_url=(
            f"/api/monitoring/video-sources/{rec.id}/stream" if rec.file_path else None
        ),
        created_at=rec.created_at,
    )


def serialize_session(rec: MonitoringSession) -> MonitoringSessionSchema:
    """Convert SQLAlchemy MonitoringSession ORM model to strict Pydantic schema."""
    return MonitoringSessionSchema(
        id=rec.id,
        stream_id=rec.stream_id,
        session_type=rec.session_type,
        video_source_id=rec.video_source_id,
        model_version=rec.model_version,
        status=rec.status,
        frames_processed=rec.frames_processed,
        workers_observed=rec.workers_observed,
        violations_count=rec.violations_count,
        started_at=rec.started_at,
        ended_at=rec.ended_at,
        metadata_json=dict(rec.metadata_json or {}),
    )


def serialize_alert(rec: ComplianceEventRecord) -> PersistentAlertSchema:
    """Convert SQLAlchemy ComplianceEventRecord ORM model to strict Pydantic schema."""
    session = rec.__dict__.get("session")
    reviews_raw = rec.__dict__.get("reviews") or []
    return PersistentAlertSchema(
        id=rec.id,
        event_uid=rec.event_uid,
        session_id=rec.session_id,
        stream_id=session.stream_id if session is not None else None,
        session_type=session.session_type if session is not None else None,
        track_id=rec.track_id,
        violation_type=rec.violation_type,
        confidence=rec.confidence,
        event_timestamp=rec.event_timestamp,
        video_timestamp=rec.video_timestamp,
        frame_index=rec.frame_index,
        bbox_xyxy=[float(v) for v in rec.bbox_xyxy],
        detection_metadata=dict(rec.detection_metadata or {}),
        original_frame_url=(
            f"/api/alerts/{rec.event_uid}/evidence/original"
            if rec.original_frame_path
            else None
        ),
        evidence_frame_url=(
            f"/api/alerts/{rec.event_uid}/evidence/annotated"
            if rec.evidence_frame_path
            else None
        ),
        video_clip_url=(
            f"/api/alerts/{rec.event_uid}/evidence/clip"
            if rec.video_clip_path
            else None
        ),
        model_version=rec.model_version,
        review_status=rec.review_status,
        created_at=rec.created_at,
        reviews=[
            AlertReviewSchema(
                id=rev.id,
                review_action=rev.review_action,
                reviewer_id=rev.reviewer_id,
                reviewed_at=rev.reviewed_at,
                notes=rev.notes,
                dismissal_reason=rev.dismissal_reason,
            )
            for rev in reviews_raw
        ],
    )
