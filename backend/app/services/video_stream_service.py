"""Video file validation, metadata probing, and bounded WebSocket streaming helpers."""

from __future__ import annotations

import base64
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

ALLOWED_VIDEO_EXTENSIONS: frozenset[str] = frozenset(
    {".mp4", ".webm", ".mov", ".avi", ".mkv"}
)
ALLOWED_VIDEO_MIME_PREFIXES: tuple[str, ...] = ("video/", "application/octet-stream")


class VideoValidationError(Exception):
    """Raised when an uploaded video file fails format, size, or OpenCV decode."""


@dataclass(frozen=True)
class VideoMetadata:
    """Probed stream dimensions and timing metadata for a video file."""

    width: int
    height: int
    fps: float
    frame_count: int
    duration_seconds: float | None


def probe_video_file(video_path: Path) -> VideoMetadata:
    """Validate OpenCV readability and extract resolution, FPS, and duration."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        raise VideoValidationError("Unable to open uploaded file as a readable video.")
    try:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        ok, first = cap.read()
        if not ok or first is None or width <= 0 or height <= 0:
            raise VideoValidationError("Uploaded video contains no readable frames.")
    finally:
        cap.release()

    duration = (
        round(float(frame_count) / fps, 2) if fps > 0.0 and frame_count > 0 else None
    )
    return VideoMetadata(
        width=width,
        height=height,
        fps=round(fps, 2) if fps > 0.0 else 25.0,
        frame_count=max(1, frame_count),
        duration_seconds=duration,
    )


def validate_video_upload(
    filename: str | None,
    content_type: str | None,
    payload: bytes,
    max_bytes: int,
) -> str:
    """Validate uploaded video filename extension, MIME type, and byte limit."""
    if not payload:
        raise VideoValidationError("Uploaded video file is empty.")
    if len(payload) > max_bytes:
        raise VideoValidationError(
            f"Uploaded video exceeds maximum limit of {max_bytes} bytes."
        )

    clean_name = filename or "uploaded_video.mp4"
    ext = Path(clean_name).suffix.lower()
    if ext not in ALLOWED_VIDEO_EXTENSIONS:
        raise VideoValidationError(
            f"Unsupported video extension '{ext}'. Allowed: MP4, WEBM, MOV, AVI, MKV."
        )

    mime = (content_type or "").split(";")[0].strip().lower()
    if mime and not any(
        mime.startswith(prefix) for prefix in ALLOWED_VIDEO_MIME_PREFIXES
    ):
        raise VideoValidationError(f"Unsupported video media type '{mime}'.")
    return clean_name


def encode_preview_jpeg_b64(
    frame_bgr: np.ndarray,
    max_width: int = 960,
    jpeg_quality: int = 80,
) -> str:
    """Resize BGR frame cleanly for responsive WebSocket UI transport."""
    h, w = frame_bgr.shape[:2]
    if max_width > 0 and w > max_width:
        scale = float(max_width) / float(w)
        out = cv2.resize(
            frame_bgr,
            (max_width, max(1, int(round(h * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        out = frame_bgr
    ok, buf = cv2.imencode(
        ".jpg",
        out,
        [int(cv2.IMWRITE_JPEG_QUALITY), max(30, min(95, jpeg_quality))],
    )
    if not ok:
        raise RuntimeError("Failed to encode preview JPEG frame.")
    return base64.b64encode(buf.tobytes()).decode("ascii")
