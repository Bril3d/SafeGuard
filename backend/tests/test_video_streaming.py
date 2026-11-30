"""TDD tests for Phase 5 sample video registration and WebSocket live pipeline."""

from __future__ import annotations

from pathlib import Path

import cv2
from fastapi.testclient import TestClient
import numpy as np
import pytest

from backend.app.config import get_settings
from backend.app.main import app


def _write_test_mp4(path: Path, frames: int = 10, fps: float = 10.0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (640, 480)
    )
    assert writer.isOpened(), "Failed to initialize OpenCV mp4v test video"
    for i in range(frames):
        frame = np.full((480, 640, 3), fill_value=(30 + i * 5, 80, 120), dtype=np.uint8)
        writer.write(frame)
    writer.release()


def _make_person_no_helmet_session_class():
    raw_out = np.zeros((1, 9, 8400), dtype=np.float32)
    raw_out[0, :4, 0] = [320.0, 280.0, 120.0, 300.0]
    raw_out[0, 4 + 0, 0] = 0.91
    raw_out[0, :4, 1] = [320.0, 160.0, 50.0, 50.0]
    raw_out[0, 4 + 4, 1] = 0.85

    class _FakeNodeArg:
        def __init__(self, name: str, shape: list[int], dtype: str) -> None:
            self.name = name
            self.shape = shape
            self.type = dtype

    class _FakeSession:
        def __init__(self, model_path: str, providers: list[str]) -> None:
            self.model_path = model_path
            self._providers = providers

        def get_inputs(self) -> list[_FakeNodeArg]:
            return [_FakeNodeArg("images", [1, 3, 640, 640], "tensor(float)")]

        def get_outputs(self) -> list[_FakeNodeArg]:
            return [_FakeNodeArg("output0", [1, 9, 8400], "tensor(float)")]

        def get_providers(self) -> list[str]:
            return ["CPUExecutionProvider"]

        def run(self, *_args, **_kwargs):
            return [raw_out]

    return _FakeSession


def test_video_source_registration_and_upload_validation(
    monkeypatch, tmp_path: Path
) -> None:
    """Bundled sample directory auto-registers and custom upload validates format."""
    sample_dir = tmp_path / "samples"
    _write_test_mp4(sample_dir / "site_clip.mp4", frames=10, fps=10.0)
    upload_mp4 = tmp_path / "uploaded_clip.mp4"
    _write_test_mp4(upload_mp4, frames=6, fps=12.0)

    monkeypatch.setenv("SAFEGUARD_MODEL_PATH", "")
    monkeypatch.setenv("SAFEGUARD_SAMPLE_VIDEO_DIR", str(sample_dir))
    get_settings.cache_clear()

    try:
        with TestClient(app) as client:
            list_res = client.get("/api/monitoring/video-sources")
            assert list_res.status_code == 200
            items = list_res.json()["items"]
            assert len(items) == 1
            assert items[0]["source_type"] == "demo_video"
            assert items[0]["width"] == 640
            assert items[0]["height"] == 480
            assert items[0]["fps"] == pytest.approx(10.0, abs=0.2)

            bad_upload = client.post(
                "/api/monitoring/video-sources",
                files={"file": ("evil.txt", b"not a video", "text/plain")},
            )
            assert bad_upload.status_code == 400

            ok_upload = client.post(
                "/api/monitoring/video-sources",
                data={"name": "Gate 2 Demo", "license_info": "CC BY 4.0"},
                files={
                    "file": (
                        "uploaded_clip.mp4",
                        upload_mp4.read_bytes(),
                        "video/mp4",
                    )
                },
            )
            assert ok_upload.status_code == 201
            assert ok_upload.json()["name"] == "Gate 2 Demo"
            assert ok_upload.json()["license_info"] == "CC BY 4.0"

            after_items = client.get("/api/monitoring/video-sources").json()["items"]
            assert len(after_items) == 2
    finally:
        get_settings.cache_clear()


def test_websocket_demo_video_streams_onnx_tracking_and_persists_alerts(
    monkeypatch, tmp_path: Path
) -> None:
    """Demo video runs ONNX -> ByteTrack -> Compliance -> DB -> Evidence + Clip."""
    sample_dir = tmp_path / "samples"
    _write_test_mp4(sample_dir / "site.mp4", frames=10, fps=10.0)
    fake_onnx = tmp_path / "detector.onnx"
    fake_onnx.write_bytes(b"onnx-placeholder")

    monkeypatch.setattr(
        "backend.app.inference.ort.InferenceSession",
        _make_person_no_helmet_session_class(),
    )
    monkeypatch.setenv("SAFEGUARD_MODEL_PATH", str(fake_onnx))
    monkeypatch.setenv("SAFEGUARD_SAMPLE_VIDEO_DIR", str(sample_dir))
    monkeypatch.setenv("SAFEGUARD_COMPLIANCE_CONFIRM_FRAMES", "3")
    monkeypatch.setenv("SAFEGUARD_COMPLIANCE_COOLDOWN_SECONDS", "10.0")
    get_settings.cache_clear()

    try:
        with TestClient(app) as client:
            src_id = client.get("/api/monitoring/video-sources").json()["items"][0][
                "id"
            ]
            emitted_uids: list[str] = []

            with client.websocket_connect(
                f"/api/monitoring/ws/video/{src_id}?stride=1"
            ) as ws:
                # Frame 1 automatically sent after connection
                msg1 = ws.receive_json()
                assert msg1["type"] == "frame"
                assert msg1["session_type"] == "demo_video"
                assert msg1["summary"]["tracked_persons"] == 1
                assert len(msg1["tracks"]) == 1
                assert msg1["frame_jpeg_b64"]

                ws.send_json({"action": "pause"})
                pause_msg = ws.receive_json()
                assert pause_msg["type"] == "status"
                assert pause_msg["session_status"] == "paused"

                ws.send_json({"action": "resume"})
                resume_msg = ws.receive_json()
                assert resume_msg["type"] == "status"
                assert resume_msg["session_status"] == "active"

                for _ in range(4):
                    ws.send_json({"action": "next"})
                    f_msg = ws.receive_json()
                    assert f_msg["type"] == "frame"
                    for ev in f_msg.get("persisted_events", []):
                        emitted_uids.append(ev["event_uid"])

                ws.send_json({"action": "stop"})
                stop_msg = ws.receive_json()
                assert stop_msg["session_status"] == "stopped"

            assert len(emitted_uids) == 1
            uid = emitted_uids[0]

            sessions = client.get(
                "/api/monitoring/sessions?session_type=demo_video"
            ).json()["items"]
            assert len(sessions) == 1
            assert sessions[0]["status"] == "stopped"
            assert sessions[0]["frames_processed"] >= 5

            detail = client.get(f"/api/alerts/{uid}").json()
            assert detail["violation_type"] == "no_helmet"
            assert detail["video_timestamp"] is not None
            assert detail["video_clip_url"] == f"/api/alerts/{uid}/evidence/clip"

            clip_res = client.get(f"/api/alerts/{uid}/evidence/clip")
            assert clip_res.status_code == 200
            assert clip_res.headers["content-type"] == "video/mp4"
    finally:
        get_settings.cache_clear()


def test_real_construction_mp4_processes_cleanly_through_onnx_pipeline(
    monkeypatch,
) -> None:
    """Smoke-test real construction.mp4 sample via production ONNX pipeline."""
    sample_mp4 = Path("data/samples/construction.mp4")
    onnx_path = Path("models/production/safeguard_yolo11s.onnx")
    if not sample_mp4.exists() or not onnx_path.exists():
        pytest.skip("Real construction.mp4 or production ONNX model not present.")

    monkeypatch.setenv("SAFEGUARD_MODEL_PATH", str(onnx_path))
    monkeypatch.setenv("SAFEGUARD_SAMPLE_VIDEO_DIR", str(sample_mp4.parent))
    get_settings.cache_clear()

    try:
        with TestClient(app) as client:
            sources = client.get("/api/monitoring/video-sources").json()["items"]
            demo = next(
                s for s in sources if "construction.mp4" in (s.get("file_path") or "")
            )
            with client.websocket_connect(
                f"/api/monitoring/ws/video/{demo['id']}?stride=25"
            ) as ws:
                msg = ws.receive_json()
                assert msg["type"] == "frame"
                assert msg["summary"]["tracked_persons"] >= 1
                ws.send_json({"action": "stop"})
                stop_msg = ws.receive_json()
                assert stop_msg["session_status"] == "stopped"
    finally:
        get_settings.cache_clear()
