"""Persistent filesystem storage for alert evidence frames and clips."""

from __future__ import annotations

import base64
from pathlib import Path
import re
import uuid

import cv2
import numpy as np

_SAFE_SEGMENT_RE = re.compile(r"[^a-zA-Z0-9._-]+")


def _sanitize_segment(raw: str) -> str:
    cleaned = _SAFE_SEGMENT_RE.sub("_", raw.strip()).strip("._")
    return cleaned or "default"


class EvidenceStorage:
    """Stores original/annotated alert images and resolves safe paths for serving."""

    def __init__(self, root_dir: Path, max_original_width: int = 1280) -> None:
        self.root_dir = Path(root_dir)
        self.root_dir.mkdir(parents=True, exist_ok=True)
        self.max_original_width = max(320, max_original_width)

    def save_event_images(
        self,
        stream_id: str,
        event_uid: str,
        original_frame_bgr: np.ndarray | None,
        annotated_b64: str | None,
        jpeg_quality: int = 85,
    ) -> tuple[str | None, str | None]:
        """Persist original and annotated JPEG evidence images; return rel paths."""
        safe_stream = _sanitize_segment(stream_id)
        safe_uid = _sanitize_segment(event_uid)
        session_dir = self.root_dir / "sessions" / safe_stream
        session_dir.mkdir(parents=True, exist_ok=True)

        orig_rel: str | None = None
        ann_rel: str | None = None

        if original_frame_bgr is not None and original_frame_bgr.size > 0:
            h, w = original_frame_bgr.shape[:2]
            if w > self.max_original_width:
                scale = float(self.max_original_width) / float(w)
                frame_out = cv2.resize(
                    original_frame_bgr,
                    (self.max_original_width, max(1, int(round(h * scale)))),
                    interpolation=cv2.INTER_AREA,
                )
            else:
                frame_out = original_frame_bgr
            ok, encoded = cv2.imencode(
                ".jpg",
                frame_out,
                [int(cv2.IMWRITE_JPEG_QUALITY), max(30, min(95, jpeg_quality))],
            )
            if ok:
                orig_file = session_dir / f"{safe_uid}_orig.jpg"
                orig_file.write_bytes(encoded.tobytes())
                orig_rel = orig_file.relative_to(self.root_dir).as_posix()

        if annotated_b64:
            try:
                raw_bytes = base64.b64decode(annotated_b64.encode("ascii"))
                ann_file = session_dir / f"{safe_uid}_annotated.jpg"
                ann_file.write_bytes(raw_bytes)
                ann_rel = ann_file.relative_to(self.root_dir).as_posix()
            except Exception:
                ann_rel = None

        return orig_rel, ann_rel

    def save_video_clip(
        self,
        stream_id: str,
        event_uid: str,
        frames_bgr: list[np.ndarray],
        fps: float = 10.0,
        max_width: int = 640,
    ) -> str | None:
        """Encode bounded surrounding frames to an MP4 evidence clip on disk."""
        if not frames_bgr:
            return None

        first = frames_bgr[0]
        if first.size == 0 or first.ndim != 3:
            return None

        h, w = first.shape[:2]
        scale = min(1.0, float(max_width) / float(w)) if max_width > 0 else 1.0
        out_w = max(2, int(round(w * scale)) // 2 * 2)
        out_h = max(2, int(round(h * scale)) // 2 * 2)

        safe_stream = _sanitize_segment(stream_id)
        safe_uid = _sanitize_segment(event_uid)
        session_dir = self.root_dir / "sessions" / safe_stream
        session_dir.mkdir(parents=True, exist_ok=True)
        clip_path = session_dir / f"{safe_uid}_clip.mp4"

        writer = cv2.VideoWriter(
            str(clip_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            max(1.0, min(30.0, fps)),
            (out_w, out_h),
        )
        if not writer.isOpened():
            return None
        try:
            for frame in frames_bgr:
                if frame.shape[1] != out_w or frame.shape[0] != out_h:
                    frame_resized = cv2.resize(
                        frame, (out_w, out_h), interpolation=cv2.INTER_AREA
                    )
                else:
                    frame_resized = frame
                writer.write(frame_resized)
        finally:
            writer.release()

        if not clip_path.is_file() or clip_path.stat().st_size == 0:
            clip_path.unlink(missing_ok=True)
            return None
        return clip_path.relative_to(self.root_dir).as_posix()

    def save_uploaded_video(self, filename: str, payload: bytes) -> Path:
        """Store an uploaded sample video safely inside root_dir/videos."""
        videos_dir = self.root_dir / "videos"
        videos_dir.mkdir(parents=True, exist_ok=True)
        safe_name = _sanitize_segment(Path(filename).stem)
        ext = Path(filename).suffix.lower()
        if ext not in {".mp4", ".webm", ".mov", ".avi", ".mkv"}:
            ext = ".mp4"
        dest = videos_dir / f"{safe_name}_{uuid.uuid4().hex[:8]}{ext}"
        dest.write_bytes(payload)
        return dest

    def resolve_safe_path(self, stored_path: str | None) -> Path | None:
        """Resolve a stored relative path safely inside root_dir."""
        if not stored_path:
            return None
        root_resolved = self.root_dir.resolve()
        candidate = Path(stored_path)
        resolved = (
            candidate.resolve()
            if candidate.is_absolute()
            else (root_resolved / candidate).resolve()
        )
        if not resolved.is_relative_to(root_resolved):
            return None
        if not resolved.is_file():
            return None
        return resolved
