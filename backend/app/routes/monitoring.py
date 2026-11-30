"""Persistent monitoring sessions and dashboard summary API routes."""

from __future__ import annotations

from collections import deque
from pathlib import Path
import time
from typing import Annotated
import uuid

import cv2
from fastapi import (
    APIRouter,
    Body,
    File,
    Form,
    HTTPException,
    Path as ApiPath,
    Query,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
    status,
)
from fastapi.responses import FileResponse
from starlette.concurrency import run_in_threadpool

from backend.app.routes.dependencies import (
    EvidenceStorageDep,
    MonitoringRepoDep,
    SettingsDep,
)
from backend.app.routes.serializers import (
    serialize_alert,
    serialize_session,
    serialize_video_source,
)
from backend.app.schemas import (
    DashboardSummaryResponse,
    ErrorResponse,
    MonitoringSessionCreateRequest,
    MonitoringSessionDetailResponse,
    MonitoringSessionSchema,
    MonitoringSessionsListResponse,
    VideoSourceSchema,
    VideoSourcesListResponse,
)
from backend.app.services.monitoring_repository import DuplicateStreamError
from backend.app.services.video_stream_service import (
    VideoValidationError,
    encode_preview_jpeg_b64,
    probe_video_file,
    validate_video_upload,
)

router = APIRouter(
    prefix="/monitoring",
    tags=["Monitoring Sessions"],
    responses={
        404: {"model": ErrorResponse, "description": "Monitoring session not found."},
        409: {"model": ErrorResponse, "description": "Duplicate session stream_id."},
        422: {"model": ErrorResponse, "description": "Validation failure."},
    },
)


@router.get(
    "/sessions",
    summary="List persisted monitoring sessions (live camera and demo video)",
)
def list_monitoring_sessions(
    repo: MonitoringRepoDep,
    session_type: Annotated[
        str | None, Query(description="Filter by 'webcam' or 'demo_video'.")
    ] = None,
    session_status: Annotated[
        str | None,
        Query(
            alias="status", description="Filter by 'active', 'paused', or 'stopped'."
        ),
    ] = None,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
) -> MonitoringSessionsListResponse:
    """Return persistent monitoring sessions ordered newest first."""
    items = repo.list_sessions(
        session_type=session_type, status=session_status, limit=limit
    )
    return MonitoringSessionsListResponse(
        total=len(items),
        items=[serialize_session(item) for item in items],
    )


@router.post(
    "/sessions",
    status_code=status.HTTP_201_CREATED,
    summary="Create and persist a new monitoring session",
)
def create_monitoring_session(
    repo: MonitoringRepoDep,
    settings: SettingsDep,
    body: Annotated[MonitoringSessionCreateRequest, Body()],
    model_version: Annotated[
        str | None, Query(max_length=128, description="Optional active model label.")
    ] = None,
) -> MonitoringSessionSchema:
    """Persist a new webcam or demo-video monitoring session."""
    version = model_version or settings.model_version
    try:
        rec = repo.create_session(
            stream_id=body.stream_id,
            session_type=body.session_type,
            model_version=version,
            video_source_id=body.video_source_id,
            metadata=body.metadata,
        )
    except DuplicateStreamError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc
    return serialize_session(rec)


@router.get(
    "/sessions/{session_id}",
    summary="Get a monitoring session with its persisted alerts",
)
def get_monitoring_session(
    repo: MonitoringRepoDep,
    session_id: Annotated[int, ApiPath(ge=1)],
) -> MonitoringSessionDetailResponse:
    """Fetch a single monitoring session and all linked compliance events."""
    result = repo.get_session_detail(session_id)
    if result is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Monitoring session {session_id} not found.",
        )
    sess, events = result
    return MonitoringSessionDetailResponse(
        session=serialize_session(sess),
        events=[serialize_alert(ev) for ev in events],
    )


@router.post(
    "/sessions/{session_id}/stop",
    summary="Mark a monitoring session as stopped",
)
def stop_monitoring_session(
    repo: MonitoringRepoDep,
    session_id: Annotated[int, ApiPath(ge=1)],
) -> MonitoringSessionSchema:
    """Stop an active or paused monitoring session cleanly."""
    updated = repo.update_session_status(session_id, "stopped")
    if updated is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Monitoring session {session_id} not found.",
        )
    return serialize_session(updated)


@router.post(
    "/sessions/{session_id}/pause",
    summary="Mark a monitoring session as paused",
)
def pause_monitoring_session(
    repo: MonitoringRepoDep,
    session_id: Annotated[int, ApiPath(ge=1)],
) -> MonitoringSessionSchema:
    """Pause an active monitoring session cleanly."""
    updated = repo.update_session_status(session_id, "paused")
    if updated is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Monitoring session {session_id} not found.",
        )
    return serialize_session(updated)


@router.get(
    "/dashboard-summary",
    summary="Get database-backed overview counts and alert status breakdown",
)
def get_dashboard_summary(repo: MonitoringRepoDep) -> DashboardSummaryResponse:
    """Return aggregated persisted KPIs for Overview and Analytics views."""
    data = repo.get_dashboard_summary()
    return DashboardSummaryResponse(**data)


@router.get(
    "/video-sources",
    summary="List registered sample or uploaded video sources",
)
def list_video_sources(repo: MonitoringRepoDep) -> VideoSourcesListResponse:
    """Return registered demo and sample video sources."""
    sources = repo.list_video_sources()
    return VideoSourcesListResponse(
        total=len(sources),
        items=[serialize_video_source(src) for src in sources],
    )


@router.post(
    "/video-sources",
    status_code=status.HTTP_201_CREATED,
    summary="Upload and register a sample construction video file",
)
def upload_video_source(
    repo: MonitoringRepoDep,
    storage: EvidenceStorageDep,
    settings: SettingsDep,
    file: Annotated[UploadFile, File(description="MP4/WEBM/MOV/AVI demo clip.")],
    name: Annotated[str | None, Form(max_length=160)] = None,
    license_info: Annotated[str | None, Form(max_length=255)] = None,
) -> VideoSourceSchema:
    """Validate, persist, probe, and register an uploaded demo video source."""
    payload = file.file.read()
    try:
        clean_name = validate_video_upload(
            filename=file.filename,
            content_type=file.content_type,
            payload=payload,
            max_bytes=settings.max_video_upload_bytes,
        )
        saved_path = storage.save_uploaded_video(clean_name, payload)
        try:
            meta = probe_video_file(saved_path)
        except VideoValidationError:
            saved_path.unlink(missing_ok=True)
            raise
    except VideoValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    rec = repo.register_video_source(
        name=(name or Path(clean_name).stem).strip(),
        file_path=str(saved_path),
        source_type="demo_video",
        license_info=(license_info or "Operator-uploaded sample clip").strip(),
        description=f"Uploaded video {meta.width}x{meta.height} @ {meta.fps} FPS",
        duration_seconds=meta.duration_seconds,
        fps=meta.fps,
        width=meta.width,
        height=meta.height,
    )
    return serialize_video_source(rec)


@router.get(
    "/video-sources/{source_id}/stream",
    summary="Serve a registered sample video file for preview playback",
)
def stream_video_source_file(
    repo: MonitoringRepoDep,
    source_id: Annotated[int, ApiPath(ge=1)],
) -> FileResponse:
    """Serve stored video file bytes safely."""
    src = repo.get_video_source(source_id)
    if src is None or not src.file_path:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Video source {source_id} not found.",
        )
    vid_path = Path(src.file_path)
    if not vid_path.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Video file for source {source_id} is unavailable.",
        )
    media = "video/webm" if vid_path.suffix.lower() == ".webm" else "video/mp4"
    return FileResponse(path=vid_path, media_type=media)


@router.websocket("/ws/video/{source_id}")
async def websocket_demo_video_stream(
    websocket: WebSocket,
    source_id: int,
    stride: Annotated[int, Query(ge=1, le=30)] = 3,
    conf: Annotated[float | None, Query(ge=0.01, le=1.0)] = None,
    iou: Annotated[float | None, Query(ge=0.05, le=0.95)] = None,
) -> None:
    """Stream demo video frames through ONNX -> ByteTrack -> Compliance -> DB."""
    await websocket.accept()
    app_state = websocket.app.state
    repo = getattr(app_state, "monitoring_repo", None)
    comp_service = getattr(app_state, "compliance_service", None)

    if repo is None or comp_service is None:
        await websocket.send_json(
            {"type": "error", "message": "Backend services unavailable."}
        )
        await websocket.close(code=1011)
        return

    src = repo.get_video_source(source_id)
    if src is None or not src.file_path or not Path(src.file_path).is_file():
        await websocket.send_json(
            {"type": "error", "message": f"Video source {source_id} unavailable."}
        )
        await websocket.close(code=1008)
        return

    cap = cv2.VideoCapture(str(src.file_path))
    if not cap.isOpened():
        await websocket.send_json(
            {"type": "error", "message": "Unable to open sample video file."}
        )
        await websocket.close(code=1011)
        return

    native_fps = float(cap.get(cv2.CAP_PROP_FPS) or src.fps or 25.0)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration_s = (
        round(float(total_frames) / native_fps, 2)
        if native_fps > 0 and total_frames > 0
        else src.duration_seconds
    )

    stream_id = f"demo-{source_id}-{uuid.uuid4().hex[:8]}"
    model_ver = str(getattr(app_state, "loaded_model_version", "unknown"))
    sess = repo.create_session(
        stream_id=stream_id,
        session_type="demo_video",
        model_version=model_ver,
        video_source_id=src.id,
        metadata={"video_name": src.name, "stride": stride},
    )

    ring_buffer: deque = deque(maxlen=25)
    raw_idx = 0
    processed_count = 0
    timestamps: list[float] = []
    session_status = "active"

    def _read_and_process() -> dict[str, object] | None:
        nonlocal raw_idx, processed_count
        frame = None
        read_idx = raw_idx
        while True:
            ok, candidate = cap.read()
            if not ok or candidate is None:
                return None
            read_idx = raw_idx
            raw_idx += 1
            if read_idx % stride == 0:
                frame = candidate
                break

        ring_buffer.append(frame.copy())
        video_ts = round(float(read_idx) / native_fps, 3) if native_fps > 0 else 0.0
        req_id = f"ws-{stream_id}-{processed_count + 1}"

        resp, persisted_meta = comp_service.process_bgr_frame(
            frame_bgr=frame,
            request_id=req_id,
            stream_id=stream_id,
            frame_id=f"vid-{read_idx}",
            conf_threshold=conf,
            iou_threshold=iou,
            timestamp=video_ts,
            video_timestamp=video_ts,
            session_type="demo_video",
            video_source_id=src.id,
            clip_frames_bgr=list(ring_buffer),
            clip_fps=max(2.0, min(15.0, native_fps / float(stride))),
        )
        processed_count += 1
        now = time.perf_counter()
        timestamps.append(now)
        recent = [t for t in timestamps if now - t <= 3.0]
        timestamps[:] = recent
        fps_now = (
            round((len(recent) - 1) / (recent[-1] - recent[0]), 1)
            if len(recent) >= 2 and recent[-1] > recent[0]
            else 0.0
        )

        return {
            "type": "frame",
            "session_id": sess.id,
            "stream_id": stream_id,
            "session_type": "demo_video",
            "session_status": session_status,
            "video_source_id": src.id,
            "frame_index": resp.frame_index,
            "video_timestamp": video_ts,
            "duration_seconds": duration_s,
            "fps": fps_now,
            "image_width": resp.image_width,
            "image_height": resp.image_height,
            "frame_jpeg_b64": encode_preview_jpeg_b64(frame),
            "detections": [d.model_dump() for d in resp.detections],
            "tracks": [t.model_dump() for t in resp.tracks],
            "associations": [a.model_dump() for a in resp.associations],
            "summary": resp.summary.model_dump(),
            "timings_ms": resp.timings_ms.model_dump(),
            "persisted_events": persisted_meta,
        }

    try:
        first_payload = await run_in_threadpool(_read_and_process)
        if first_payload is None:
            session_status = "stopped"
            await websocket.send_json(
                {
                    "type": "ended",
                    "session_id": sess.id,
                    "stream_id": stream_id,
                    "session_status": "stopped",
                }
            )
            return

        await websocket.send_json(first_payload)

        while True:
            cmd = await websocket.receive_json()
            action = str(cmd.get("action", "")).lower()

            if action == "stop":
                session_status = "stopped"
                repo.update_session_status(sess.id, "stopped")
                await websocket.send_json(
                    {
                        "type": "status",
                        "session_id": sess.id,
                        "stream_id": stream_id,
                        "session_status": "stopped",
                    }
                )
                break

            if action == "pause":
                session_status = "paused"
                repo.update_session_status(sess.id, "paused")
                await websocket.send_json(
                    {
                        "type": "status",
                        "session_id": sess.id,
                        "stream_id": stream_id,
                        "session_status": "paused",
                    }
                )
                continue

            if action == "resume":
                session_status = "active"
                repo.update_session_status(sess.id, "active")
                await websocket.send_json(
                    {
                        "type": "status",
                        "session_id": sess.id,
                        "stream_id": stream_id,
                        "session_status": "active",
                    }
                )
                continue

            if action == "next":
                if session_status != "active":
                    continue
                payload = await run_in_threadpool(_read_and_process)
                if payload is None:
                    session_status = "stopped"
                    repo.update_session_status(sess.id, "stopped")
                    await websocket.send_json(
                        {
                            "type": "ended",
                            "session_id": sess.id,
                            "stream_id": stream_id,
                            "session_status": "stopped",
                        }
                    )
                    break
                await websocket.send_json(payload)
    except WebSocketDisconnect:
        pass
    finally:
        cap.release()
        repo.update_session_status(sess.id, "stopped")
