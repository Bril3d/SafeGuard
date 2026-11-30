"""TDD integration tests for Phase 2 sessions, evidence, and alert reviews."""

from __future__ import annotations

import io
from pathlib import Path

from fastapi.testclient import TestClient
import numpy as np
from PIL import Image

from backend.app.config import get_settings
from backend.app.main import app


def _make_person_no_helmet_session_class():
    raw_out = np.zeros((1, 9, 8400), dtype=np.float32)
    raw_out[0, :4, 0] = [320.0, 280.0, 120.0, 300.0]
    raw_out[0, 4 + 0, 0] = 0.93
    raw_out[0, :4, 1] = [320.0, 160.0, 50.0, 50.0]
    raw_out[0, 4 + 4, 1] = 0.87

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


def _make_jpeg_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (640, 480), color=(40, 90, 140)).save(buf, format="JPEG")
    return buf.getvalue()


def test_persistent_sessions_events_evidence_and_restart_restoration(
    monkeypatch, tmp_path: Path
) -> None:
    """Compliance events, sessions, and evidence files survive backend restart."""
    fake_onnx = tmp_path / "detector.onnx"
    fake_onnx.write_bytes(b"onnx-placeholder")
    db_url = f"sqlite:///{(tmp_path / 'persist.db').as_posix()}"
    evidence_dir = tmp_path / "evidence_store"

    monkeypatch.setattr(
        "backend.app.inference.ort.InferenceSession",
        _make_person_no_helmet_session_class(),
    )
    monkeypatch.setenv("SAFEGUARD_MODEL_PATH", str(fake_onnx))
    monkeypatch.setenv("SAFEGUARD_MODEL_VERSION", "EXP-E-yolo11s-onnx")
    monkeypatch.setenv("SAFEGUARD_DATABASE_URL", db_url)
    monkeypatch.setenv("SAFEGUARD_EVIDENCE_DIR", str(evidence_dir))
    monkeypatch.setenv("SAFEGUARD_COMPLIANCE_CONFIRM_FRAMES", "3")
    monkeypatch.setenv("SAFEGUARD_COMPLIANCE_COOLDOWN_SECONDS", "10.0")
    get_settings.cache_clear()

    try:
        with TestClient(app) as client1:
            create_sess = client1.post(
                "/api/monitoring/sessions",
                json={"stream_id": "cam-yard-1", "session_type": "webcam"},
            )
            assert create_sess.status_code == 201
            session_id = create_sess.json()["id"]
            assert create_sess.json()["status"] == "active"

            jpg = _make_jpeg_bytes()
            for idx, ts in enumerate((1.0, 2.0, 3.0, 5.0), start=1):
                res = client1.post(
                    f"/predict/compliance?stream_id=cam-yard-1"
                    f"&timestamp={ts}&frame_id=f-{idx}",
                    files={"file": (f"f{idx}.jpg", jpg, "image/jpeg")},
                )
                assert res.status_code == 200

            stop_res = client1.post(f"/api/monitoring/sessions/{session_id}/stop")
            assert stop_res.status_code == 200
            assert stop_res.json()["status"] == "stopped"

        # Simulate complete server restart via a brand-new TestClient lifespan
        with TestClient(app) as client2:
            sessions_res = client2.get("/api/monitoring/sessions")
            assert sessions_res.status_code == 200
            sess_items = sessions_res.json()["items"]
            assert len(sess_items) == 1
            assert sess_items[0]["stream_id"] == "cam-yard-1"
            assert sess_items[0]["session_type"] == "webcam"
            assert sess_items[0]["frames_processed"] == 4
            assert sess_items[0]["workers_observed"] == 1
            assert sess_items[0]["violations_count"] == 1

            sess_detail = client2.get(f"/api/monitoring/sessions/{session_id}")
            assert sess_detail.status_code == 200
            assert len(sess_detail.json()["events"]) == 1

            alerts_res = client2.get("/api/alerts")
            assert alerts_res.status_code == 200
            alerts_body = alerts_res.json()
            assert alerts_body["total"] == 1
            assert alerts_body["counts_by_status"] == {
                "pending": 1,
                "confirmed": 0,
                "dismissed": 0,
            }
            alert = alerts_body["items"][0]
            event_uid = alert["event_uid"]
            assert alert["review_status"] == "pending"
            assert alert["violation_type"] == "no_helmet"
            assert alert["model_version"] == "EXP-E-yolo11s-onnx"

            detail_res = client2.get(f"/api/alerts/{event_uid}")
            assert detail_res.status_code == 200
            assert detail_res.json()["detection_metadata"]["confirmed_frames"] == 3

            orig_img = client2.get(f"/api/alerts/{event_uid}/evidence/original")
            assert orig_img.status_code == 200
            assert orig_img.headers["content-type"] == "image/jpeg"
            assert len(orig_img.content) > 500

            ann_img = client2.get(f"/api/alerts/{event_uid}/evidence/annotated")
            assert ann_img.status_code == 200
            assert ann_img.headers["content-type"] == "image/jpeg"
            assert len(ann_img.content) > 500

            missing_clip = client2.get(f"/api/alerts/{event_uid}/evidence/clip")
            assert missing_clip.status_code == 404

            summary_res = client2.get("/api/monitoring/dashboard-summary")
            assert summary_res.status_code == 200
            summary = summary_res.json()
            assert summary["total_sessions"] == 1
            assert summary["total_alerts"] == 1
            assert summary["pending_alerts"] == 1
            assert summary["total_workers_observed"] == 1
    finally:
        get_settings.cache_clear()


def test_alert_review_persistence_filtering_and_error_cases(
    monkeypatch, tmp_path: Path
) -> None:
    """Confirm and dismiss reviews persist auditably without deleting dismissed rows."""
    fake_onnx = tmp_path / "detector.onnx"
    fake_onnx.write_bytes(b"onnx-placeholder")
    db_url = f"sqlite:///{(tmp_path / 'reviews.db').as_posix()}"

    monkeypatch.setattr(
        "backend.app.inference.ort.InferenceSession",
        _make_person_no_helmet_session_class(),
    )
    monkeypatch.setenv("SAFEGUARD_MODEL_PATH", str(fake_onnx))
    monkeypatch.setenv("SAFEGUARD_DATABASE_URL", db_url)
    monkeypatch.setenv("SAFEGUARD_EVIDENCE_DIR", str(tmp_path / "ev"))
    monkeypatch.setenv("SAFEGUARD_COMPLIANCE_CONFIRM_FRAMES", "1")
    monkeypatch.setenv("SAFEGUARD_COMPLIANCE_COOLDOWN_SECONDS", "1.0")
    get_settings.cache_clear()

    try:
        with TestClient(app) as client:
            jpg = _make_jpeg_bytes()
            for ts in (1.0, 3.0):
                res = client.post(
                    f"/predict/compliance?stream_id=cam-rev&timestamp={ts}",
                    files={"file": ("f.jpg", jpg, "image/jpeg")},
                )
                assert res.status_code == 200

            items = client.get("/api/alerts").json()["items"]
            assert len(items) == 2
            ev1, ev2 = items[0]["event_uid"], items[1]["event_uid"]

            r_confirm = client.post(
                f"/api/alerts/{ev1}/review",
                json={
                    "review_action": "confirm_violation",
                    "reviewer_id": "safety-lead",
                    "notes": "Verified uncovered head in yard zone",
                },
            )
            assert r_confirm.status_code == 200
            assert r_confirm.json()["event"]["review_status"] == "confirmed"
            assert len(r_confirm.json()["event"]["reviews"]) == 1

            r_dismiss = client.post(
                f"/api/alerts/{ev2}/review",
                json={
                    "review_action": "mark_false_alarm",
                    "reviewer_id": "safety-lead",
                    "dismissal_reason": "hood_or_cap_misclassification",
                    "notes": "Shadow artifact in low light",
                },
            )
            assert r_dismiss.status_code == 200
            assert r_dismiss.json()["event"]["review_status"] == "dismissed"

            # Filtering must keep dismissed records accessible
            dismissed_only = client.get("/api/alerts?review_status=dismissed").json()
            assert dismissed_only["total"] == 1
            assert dismissed_only["items"][0]["event_uid"] == ev2

            confirmed_only = client.get("/api/alerts?review_status=confirmed").json()
            assert confirmed_only["total"] == 1
            assert confirmed_only["items"][0]["event_uid"] == ev1

            assert client.get("/api/alerts/evt-does-not-exist").status_code == 404
            assert client.get("/api/monitoring/sessions/99999").status_code == 404
            bad_action = client.post(
                f"/api/alerts/{ev1}/review",
                json={"review_action": "delete_everything", "reviewer_id": "op"},
            )
            assert bad_action.status_code == 422
    finally:
        get_settings.cache_clear()
