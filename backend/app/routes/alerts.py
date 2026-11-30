"""Persistent compliance alerts, evidence retrieval, and operator review routes."""

from __future__ import annotations

from typing import Annotated, Literal

from fastapi import APIRouter, Body, HTTPException, Path, Query, status
from fastapi.responses import FileResponse

from backend.app.routes.dependencies import EvidenceStorageDep, MonitoringRepoDep
from backend.app.routes.serializers import serialize_alert
from backend.app.schemas import (
    AlertReviewActionResponse,
    AlertReviewCreateRequest,
    ErrorResponse,
    PersistentAlertSchema,
    PersistentAlertsListResponse,
)

router = APIRouter(
    prefix="/alerts",
    tags=["Compliance Alerts & Evidence"],
    responses={
        400: {"model": ErrorResponse, "description": "Invalid review request."},
        404: {"model": ErrorResponse, "description": "Alert or evidence not found."},
        422: {"model": ErrorResponse, "description": "Validation failure."},
    },
)


@router.get(
    "",
    summary="List persisted compliance alerts with status counts and evidence links",
)
def list_alerts(
    repo: MonitoringRepoDep,
    review_status: Annotated[
        Literal["pending", "confirmed", "dismissed"] | None,
        Query(description="Filter by 'pending', 'confirmed', or 'dismissed'."),
    ] = None,
    session_id: Annotated[
        int | None, Query(ge=1, description="Optional monitoring session filter.")
    ] = None,
    violation_type: Annotated[
        str | None, Query(max_length=64, description="Filter by violation class.")
    ] = None,
    limit: Annotated[int, Query(ge=1, le=200)] = 100,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> PersistentAlertsListResponse:
    """Return durable compliance events newest first without hiding dismissed alerts."""
    rows, total, counts = repo.list_alerts(
        review_status=review_status,
        session_id=session_id,
        violation_type=violation_type,
        limit=limit,
        offset=offset,
    )
    return PersistentAlertsListResponse(
        total=total,
        counts_by_status=counts,
        items=[serialize_alert(rec) for rec in rows],
    )


@router.get(
    "/{event_id}",
    summary="Fetch full persisted details and review audit log for an alert",
)
def get_alert_detail(
    repo: MonitoringRepoDep,
    event_id: Annotated[str, Path(min_length=1, max_length=64)],
) -> PersistentAlertSchema:
    """Retrieve a single compliance alert by event_uid or database ID."""
    rec = repo.get_alert(event_id)
    if rec is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Compliance alert '{event_id}' not found.",
        )
    return serialize_alert(rec)


@router.post(
    "/{event_id}/review",
    summary="Persist an operator confirmation or false-alarm dismissal review",
)
def review_alert(
    repo: MonitoringRepoDep,
    event_id: Annotated[str, Path(min_length=1, max_length=64)],
    body: Annotated[AlertReviewCreateRequest, Body()],
) -> AlertReviewActionResponse:
    """Record an auditable operator review while preserving all dismissed alerts."""
    try:
        updated = repo.add_review(
            event_identifier=event_id,
            review_action=body.review_action,
            reviewer_id=body.reviewer_id,
            notes=body.notes,
            dismissal_reason=body.dismissal_reason,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    if updated is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Compliance alert '{event_id}' not found.",
        )
    return AlertReviewActionResponse(event=serialize_alert(updated))


@router.get(
    "/{event_id}/evidence/{variant}",
    summary="Serve stored original image, annotated evidence frame, or optional clip",
)
def get_alert_evidence(
    repo: MonitoringRepoDep,
    storage: EvidenceStorageDep,
    event_id: Annotated[str, Path(min_length=1, max_length=64)],
    variant: Annotated[Literal["original", "annotated", "clip"], Path()],
) -> FileResponse:
    """Stream saved evidence image or video clip safely from persistent storage."""
    rec = repo.get_alert(event_id)
    if rec is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Compliance alert '{event_id}' not found.",
        )

    if variant == "original":
        rel_path, media_type = rec.original_frame_path, "image/jpeg"
    elif variant == "annotated":
        rel_path, media_type = rec.evidence_frame_path, "image/jpeg"
    else:
        rel_path, media_type = rec.video_clip_path, "video/mp4"

    resolved = storage.resolve_safe_path(rel_path)
    if resolved is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Evidence '{variant}' is not available for alert '{event_id}'.",
        )
    return FileResponse(path=resolved, media_type=media_type)
