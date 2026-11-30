"""SQLAlchemy persistence repository for sessions, compliance alerts, and reviews."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import uuid

import cv2
from sqlalchemy import func, select
from sqlalchemy.orm import Session, joinedload, sessionmaker

from backend.app.db.models import (
    AlertReview,
    ComplianceEventRecord,
    MonitoringSession,
    SystemMetric,
    VideoSource,
)
from src.compliance.alerts import ComplianceEvent

ACTION_TO_STATUS: dict[str, str] = {
    "confirm_violation": "confirmed",
    "mark_false_alarm": "dismissed",
}


class DuplicateStreamError(Exception):
    """Raised when attempting to register a session with an existing stream_id."""


class MonitoringRepository:
    """Thread-safe repository encapsulating SQLAlchemy CRUD operations."""

    def __init__(self, session_factory: sessionmaker[Session]) -> None:
        self._session_factory = session_factory

    def create_session(
        self,
        stream_id: str,
        session_type: str,
        model_version: str,
        video_source_id: int | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> MonitoringSession:
        """Create a new persistent monitoring session."""
        with self._session_factory() as db:
            existing = db.scalar(
                select(MonitoringSession).where(
                    MonitoringSession.stream_id == stream_id
                )
            )
            if existing is not None:
                raise DuplicateStreamError(
                    f"Monitoring session with stream_id '{stream_id}' already exists."
                )
            record = MonitoringSession(
                stream_id=stream_id,
                session_type=session_type,
                video_source_id=video_source_id,
                model_version=model_version,
                status="active",
                metadata_json=dict(metadata or {}),
            )
            db.add(record)
            db.commit()
            db.refresh(record)
            return record

    def ensure_active_session(
        self,
        stream_id: str,
        model_version: str,
        session_type: str = "webcam",
        video_source_id: int | None = None,
    ) -> MonitoringSession:
        """Fetch existing session by stream_id or create a new active session."""
        with self._session_factory() as db:
            record = db.scalar(
                select(MonitoringSession).where(
                    MonitoringSession.stream_id == stream_id
                )
            )
            if record is not None:
                return record
            record = MonitoringSession(
                stream_id=stream_id,
                session_type=session_type,
                video_source_id=video_source_id,
                model_version=model_version,
                status="active",
                metadata_json={},
            )
            db.add(record)
            db.commit()
            db.refresh(record)
            return record

    def update_session_status(
        self, session_id: int, new_status: str
    ) -> MonitoringSession | None:
        """Transition monitoring session status ('active', 'paused', 'stopped')."""
        with self._session_factory() as db:
            record = db.get(MonitoringSession, session_id)
            if record is None:
                return None
            record.status = new_status
            if new_status == "stopped":
                record.ended_at = datetime.now(timezone.utc)
            db.commit()
            db.refresh(record)
            return record

    def record_compliance_frame(
        self,
        stream_id: str,
        model_version: str,
        frames_processed: int,
        workers_observed: int,
        inference_ms: float,
        new_events: list[
            tuple[ComplianceEvent, str | None, str | None, str | None, str | None]
        ],
        video_timestamp: float | None = None,
        session_type: str = "webcam",
        video_source_id: int | None = None,
    ) -> list[ComplianceEventRecord]:
        """Update session counters, persist new events, and record sampled metrics."""
        with self._session_factory() as db:
            session_row = db.scalar(
                select(MonitoringSession).where(
                    MonitoringSession.stream_id == stream_id
                )
            )
            if session_row is None:
                session_row = MonitoringSession(
                    stream_id=stream_id,
                    session_type=session_type,
                    video_source_id=video_source_id,
                    model_version=model_version,
                    status="active",
                    metadata_json={},
                )
                db.add(session_row)
                db.flush()

            session_row.frames_processed = max(
                session_row.frames_processed, frames_processed
            )
            session_row.workers_observed = max(
                session_row.workers_observed, workers_observed
            )
            session_row.violations_count += len(new_events)

            persisted_events: list[ComplianceEventRecord] = []
            for evt, event_uid, orig_path, ann_path, clip_path in new_events:
                uid = event_uid or f"evt-{uuid.uuid4().hex[:12]}"
                rec = ComplianceEventRecord(
                    event_uid=uid,
                    session_id=session_row.id,
                    track_id=evt.track_id,
                    violation_type=evt.violation_category,
                    confidence=evt.confidence,
                    event_timestamp=evt.timestamp,
                    video_timestamp=video_timestamp,
                    frame_index=evt.frame_index,
                    bbox_xyxy=list(evt.bbox_xyxy),
                    detection_metadata={
                        "stream_event_id": evt.event_id,
                        "event_type": evt.event_type,
                        "severity": evt.severity,
                        "confirmed_frames": evt.confirmed_frames,
                        "evidence_bbox_xyxy": evt.evidence_bbox_xyxy,
                        "message": evt.message,
                    },
                    original_frame_path=orig_path,
                    evidence_frame_path=ann_path,
                    video_clip_path=clip_path,
                    model_version=model_version,
                    review_status="pending",
                )
                db.add(rec)
                persisted_events.append(rec)

            # Record inference latency periodically (every 10 frames or on alert)
            if frames_processed == 1 or frames_processed % 10 == 0 or new_events:
                db.add(
                    SystemMetric(
                        session_id=session_row.id,
                        metric_name="inference_ms",
                        metric_value=round(float(inference_ms), 3),
                        labels={
                            "stream_id": stream_id,
                            "session_type": session_row.session_type,
                        },
                        model_version=model_version,
                    )
                )

            db.commit()
            for rec in persisted_events:
                db.refresh(rec)
            return persisted_events

    def list_sessions(
        self,
        session_type: str | None = None,
        status: str | None = None,
        limit: int = 50,
    ) -> list[MonitoringSession]:
        """List monitoring sessions newest first."""
        with self._session_factory() as db:
            stmt = select(MonitoringSession).order_by(
                MonitoringSession.started_at.desc(), MonitoringSession.id.desc()
            )
            if session_type:
                stmt = stmt.where(MonitoringSession.session_type == session_type)
            if status:
                stmt = stmt.where(MonitoringSession.status == status)
            stmt = stmt.limit(max(1, limit))
            return list(db.scalars(stmt).all())

    def get_session_detail(
        self, session_id: int
    ) -> tuple[MonitoringSession, list[ComplianceEventRecord]] | None:
        """Fetch a monitoring session with its compliance events."""
        with self._session_factory() as db:
            session_row = db.get(MonitoringSession, session_id)
            if session_row is None:
                return None
            events = list(
                db.scalars(
                    select(ComplianceEventRecord)
                    .options(joinedload(ComplianceEventRecord.reviews))
                    .where(ComplianceEventRecord.session_id == session_id)
                    .order_by(ComplianceEventRecord.created_at.desc())
                )
                .unique()
                .all()
            )
            return session_row, events

    def list_alerts(
        self,
        review_status: str | None = None,
        session_id: int | None = None,
        violation_type: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> tuple[list[ComplianceEventRecord], int, dict[str, int]]:
        """List persisted alerts, total matching count, and status counts."""
        with self._session_factory() as db:
            count_stmt = select(
                ComplianceEventRecord.review_status,
                func.count(ComplianceEventRecord.id),
            ).group_by(ComplianceEventRecord.review_status)
            if session_id is not None:
                count_stmt = count_stmt.where(
                    ComplianceEventRecord.session_id == session_id
                )

            counts: dict[str, int] = {"pending": 0, "confirmed": 0, "dismissed": 0}
            for st, cnt in db.execute(count_stmt).all():
                counts[str(st)] = int(cnt)

            base = (
                select(ComplianceEventRecord)
                .options(
                    joinedload(ComplianceEventRecord.session),
                    joinedload(ComplianceEventRecord.reviews),
                )
                .order_by(
                    ComplianceEventRecord.created_at.desc(),
                    ComplianceEventRecord.id.desc(),
                )
            )
            total_stmt = select(func.count(ComplianceEventRecord.id))

            if review_status:
                base = base.where(ComplianceEventRecord.review_status == review_status)
                total_stmt = total_stmt.where(
                    ComplianceEventRecord.review_status == review_status
                )
            if session_id is not None:
                base = base.where(ComplianceEventRecord.session_id == session_id)
                total_stmt = total_stmt.where(
                    ComplianceEventRecord.session_id == session_id
                )
            if violation_type:
                base = base.where(
                    ComplianceEventRecord.violation_type == violation_type
                )
                total_stmt = total_stmt.where(
                    ComplianceEventRecord.violation_type == violation_type
                )

            total = int(db.scalar(total_stmt) or 0)
            rows = list(
                db.scalars(base.offset(max(0, offset)).limit(max(1, limit)))
                .unique()
                .all()
            )
            return rows, total, counts

    def _find_event(
        self, db: Session, event_identifier: str
    ) -> ComplianceEventRecord | None:
        stmt = (
            select(ComplianceEventRecord)
            .options(
                joinedload(ComplianceEventRecord.session),
                joinedload(ComplianceEventRecord.reviews),
            )
            .where(ComplianceEventRecord.event_uid == event_identifier)
        )
        found = db.scalars(stmt).unique().first()
        if found is None and event_identifier.isdigit():
            stmt_id = (
                select(ComplianceEventRecord)
                .options(
                    joinedload(ComplianceEventRecord.session),
                    joinedload(ComplianceEventRecord.reviews),
                )
                .where(ComplianceEventRecord.id == int(event_identifier))
            )
            found = db.scalars(stmt_id).unique().first()
        return found

    def get_alert(self, event_identifier: str) -> ComplianceEventRecord | None:
        """Retrieve a single persisted compliance alert by event_uid or numeric id."""
        with self._session_factory() as db:
            return self._find_event(db, event_identifier)

    def add_review(
        self,
        event_identifier: str,
        review_action: str,
        reviewer_id: str,
        notes: str | None = None,
        dismissal_reason: str | None = None,
    ) -> ComplianceEventRecord | None:
        """Append an auditable AlertReview and update the event's review_status."""
        if review_action not in ACTION_TO_STATUS:
            raise ValueError(
                f"Unsupported review_action '{review_action}'. "
                f"Expected one of {sorted(ACTION_TO_STATUS.keys())}."
            )
        new_status = ACTION_TO_STATUS[review_action]

        with self._session_factory() as db:
            event_row = self._find_event(db, event_identifier)
            if event_row is None:
                return None

            uid = event_row.event_uid
            review = AlertReview(
                event_id=event_row.id,
                review_action=review_action,
                reviewer_id=reviewer_id.strip() or "operator",
                notes=notes,
                dismissal_reason=dismissal_reason,
            )
            event_row.review_status = new_status
            db.add(review)
            db.commit()

        return self.get_alert(uid)

    def get_dashboard_summary(self) -> dict[str, Any]:
        """Compute persisted summary KPIs across sessions, alerts, and metrics."""
        with self._session_factory() as db:
            total_sessions = int(
                db.scalar(select(func.count(MonitoringSession.id))) or 0
            )
            active_sessions = int(
                db.scalar(
                    select(func.count(MonitoringSession.id)).where(
                        MonitoringSession.status == "active"
                    )
                )
                or 0
            )
            total_frames = int(
                db.scalar(select(func.sum(MonitoringSession.frames_processed))) or 0
            )
            total_workers = int(
                db.scalar(select(func.sum(MonitoringSession.workers_observed))) or 0
            )

            status_counts = {"pending": 0, "confirmed": 0, "dismissed": 0}
            for st, cnt in db.execute(
                select(
                    ComplianceEventRecord.review_status,
                    func.count(ComplianceEventRecord.id),
                ).group_by(ComplianceEventRecord.review_status)
            ).all():
                status_counts[str(st)] = int(cnt)

            by_violation: dict[str, int] = {}
            for vtype, cnt in db.execute(
                select(
                    ComplianceEventRecord.violation_type,
                    func.count(ComplianceEventRecord.id),
                ).group_by(ComplianceEventRecord.violation_type)
            ).all():
                by_violation[str(vtype)] = int(cnt)

            mean_inf_ms = db.scalar(
                select(func.avg(SystemMetric.metric_value)).where(
                    SystemMetric.metric_name == "inference_ms"
                )
            )
            return {
                "total_sessions": total_sessions,
                "active_sessions": active_sessions,
                "total_frames_processed": total_frames,
                "total_workers_observed": total_workers,
                "total_alerts": sum(status_counts.values()),
                "pending_alerts": status_counts["pending"],
                "confirmed_alerts": status_counts["confirmed"],
                "dismissed_alerts": status_counts["dismissed"],
                "alerts_by_violation_type": by_violation,
                "mean_recorded_inference_ms": (
                    round(float(mean_inf_ms), 2) if mean_inf_ms is not None else None
                ),
            }

    def register_video_source(
        self,
        name: str,
        file_path: str,
        source_type: str = "demo_video",
        source_url: str | None = None,
        license_info: str | None = None,
        description: str | None = None,
        duration_seconds: float | None = None,
        fps: float | None = None,
        width: int | None = None,
        height: int | None = None,
    ) -> VideoSource:
        """Persist or update a registered VideoSource record."""
        norm_path = str(Path(file_path).as_posix())
        with self._session_factory() as db:
            existing = db.scalar(
                select(VideoSource).where(VideoSource.file_path == norm_path)
            )
            if existing is not None:
                return existing
            row = VideoSource(
                name=name,
                source_type=source_type,
                file_path=norm_path,
                source_url=source_url,
                license_info=license_info,
                description=description,
                duration_seconds=duration_seconds,
                fps=fps,
                width=width,
                height=height,
            )
            db.add(row)
            db.commit()
            db.refresh(row)
            return row

    def list_video_sources(self) -> list[VideoSource]:
        """List registered video sources newest first."""
        with self._session_factory() as db:
            return list(
                db.scalars(
                    select(VideoSource).order_by(
                        VideoSource.created_at.desc(), VideoSource.id.desc()
                    )
                ).all()
            )

    def get_video_source(self, source_id: int) -> VideoSource | None:
        """Fetch a single VideoSource by ID."""
        with self._session_factory() as db:
            return db.get(VideoSource, source_id)

    def sync_sample_videos_dir(self, sample_dir: Path) -> int:
        """Scan sample_dir for verified MP4/WEBM/MOV/AVI clips and register them."""
        if not sample_dir.exists() or not sample_dir.is_dir():
            return 0
        registered = 0
        allowed_ext = {".mp4", ".webm", ".mov", ".avi", ".mkv"}
        for clip in sorted(sample_dir.iterdir()):
            if not clip.is_file() or clip.suffix.lower() not in allowed_ext:
                continue
            cap = cv2.VideoCapture(str(clip))
            if not cap.isOpened():
                cap.release()
                continue
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            frame_cnt = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            cap.release()
            if w <= 0 or h <= 0 or frame_cnt <= 0:
                continue
            duration = round(frame_cnt / fps, 2) if fps > 0 else None
            self.register_video_source(
                name=f"Sample Demo ({clip.name})",
                file_path=str(clip),
                source_type="demo_video",
                license_info=(
                    "User-supplied sample clip "
                    "(see docs/datasets/demo_video_sources.md)"
                ),
                description=f"Auto-registered sample video {w}x{h} @ {fps:.1f} FPS",
                duration_seconds=duration,
                fps=round(fps, 2) if fps > 0 else None,
                width=w,
                height=h,
            )
            registered += 1
        return registered
