# SafeGuard Application Completion Implementation Plan

**Goal:** Extend the existing SafeGuard architecture with PostgreSQL + Alembic persistence, durable evidence-backed compliance alerts and review history, live Prefect flows/deployments/worker UI integration, real-time sample-video streaming through the existing ONNX/ByteTrack/compliance pipeline, and full-stack React + Playwright + Pytest validation.

**Architecture:** Preserve strict separation between online ONNX inference runtime (`backend/`), core CV/tracking/compliance logic (`src/tracking/`, `src/compliance/`), offline training/MLflow (`mlflow.db`, `mlruns/`, `models/production/`), and operational PostgreSQL storage (`postgres_data` + file-based `evidence_data`). Database queries use portable SQLAlchemy 2.0 models + Alembic migrations so CI runs CPU-only against SQLite while Docker Compose runs PostgreSQL 16.

**Normative Constraints & Safeguards:**
- Preserve `EXP-E`, `data/processed/*` splits, `models/production/safeguard_yolo11s.onnx`, `mlflow.db`, and `mlruns/` unmodified.
- Store image/clip paths and metadata in PostgreSQL (`video_sources`, `monitoring_sessions`, `compliance_events`, `alert_reviews`, `system_metrics`), never binary blobs or raw frame floods.
- Configure DB credentials strictly via environment variables (`POSTGRES_*` / `SAFEGUARD_DATABASE_URL`), excluded via `.gitignore`.
- Preserve all existing endpoints (`/health`, `/model/metadata`, `/classes`, `/predict*`, `/compliance*`, `/metrics`) and keep all 45 existing `pytest` checks passing.

---

## Repository Audit Findings (Pre-Implementation Baseline)

1. **Application DB**: No `alembic.ini`, `sqlalchemy`, `psycopg`, or Postgres container exists yet. Compliance alerts/analytics reside purely in in-memory `CompliancePipelineService._streams` and reset on container restart.
2. **Evidence & Clips**: `src/compliance/alerts.py` encodes annotated JPEG base64 (`evidence_frame_b64`) only; raw original frames are discarded, and no persistent filesystem paths or optional surrounding video clips are saved.
3. **API Routing**: Nginx (`frontend/nginx.conf`) and Vite (`frontend/vite.config.ts`) strip `/api` when forwarding to `backend:8000`. New `/api/monitoring/*` and `/api/alerts/*` routes must work seamlessly both directly on `:8000/api/...` and behind `:3000/api/...`.
4. **Prefect**: Docker Compose runs `prefect` server (`:4200`) with zero deployments, zero work-pool/worker containers, and `src/orchestration/prefect_flows.py` only defines `safeguard_data_pipeline_flow` and `safeguard_training_ct_flow` (missing `safeguard_training_pipeline` with the 7 named stages + deployment registration).
5. **Sample Videos**: Scanning `frontend/public`, `data`, `reports`, `assets`, and `docs` found **zero** `.mp4`/`.avi`/`.mov`/`.webm`/`.mkv` video files (`false`). No fabricated video may be committed; verified upload/registration + optional user-verified licensed clip is required.

---

## Phase-by-Phase Execution Plan

### Phase 1 — Application Database (PostgreSQL + SQLAlchemy + Alembic)
- **Files to Modify / Create**:
  - Modify: `backend/requirements.txt`, `requirements-dev.txt`, `backend/app/config.py`, `backend/Dockerfile`, `docker-compose.yml`, `.env.example`
  - Create: `alembic.ini`, `backend/alembic/env.py`, `backend/alembic/script.py.mako`, `backend/alembic/versions/0001_initial_safeguard_schema.py`
  - Create: `backend/app/db/__init__.py`, `backend/app/db/session.py`, `backend/app/db/models.py`, `backend/app/db/init_db.py`
- **Schema**:
  1. `video_sources` (`id`, `name`, `source_type` [`webcam` | `demo_video`], `file_path`, `source_url`, `license_info`, `duration_seconds`, `fps`, `width`, `height`, `created_at`)
  2. `monitoring_sessions` (`id`, `stream_id`, `session_type` [`webcam` | `demo_video`], `video_source_id` FK, `model_version`, `status`, `frames_processed`, `workers_observed`, `violations_count`, `started_at`, `ended_at`, `metadata_json`)
  3. `compliance_events` (`id`, `event_uid` unique, `session_id` FK, `track_id`, `violation_type`, `confidence`, `event_timestamp`, `video_timestamp`, `frame_index`, `bbox_xyxy_json`, `detection_metadata_json`, `original_frame_path`, `evidence_frame_path`, `video_clip_path`, `model_version`, `review_status` [`pending` | `confirmed` | `dismissed`], `created_at`)
  4. `alert_reviews` (`id`, `event_id` FK, `review_action` [`confirm_violation` | `mark_false_alarm`], `reviewer_id`, `reviewed_at`, `notes`, `dismissal_reason`)
  5. `system_metrics` (`id`, `session_id` nullable FK, `recorded_at`, `metric_name`, `metric_value`, `labels_json`, `model_version`)
- **Docker Compose**: Add `postgres:16-alpine` service with healthcheck (`pg_isready`), persistent `postgres_data:/var/lib/postgresql/data` volume, `evidence_data:/app/evidence` volume, and `alembic upgrade head` in backend startup/entrypoint.
- **Acceptance Tests (`backend/tests/test_database.py`)**: Alembic `upgrade head` & `downgrade base` roundtrip; CRUD & FK integrity across all 5 tables; restart persistence check across fresh SQLAlchemy engine/session.

### Phase 2 — Persistent Monitoring, Evidence Capture & API Endpoints
- **Files to Modify / Create**:
  - Modify: `src/compliance/alerts.py`, `backend/app/services/compliance_service.py`, `backend/app/schemas.py`, `backend/app/routes/dependencies.py`, `backend/app/main.py`
  - Create: `backend/app/services/evidence_storage.py`, `backend/app/services/monitoring_repository.py`, `backend/app/routes/monitoring.py`, `backend/app/routes/alerts.py`
- **Behavior**:
  - Save both original frame (`orig.jpg`), annotated bounding-box frame (`annotated.jpg`), and optional rolling clip (`clip.mp4`) under `SAFEGUARD_EVIDENCE_DIR` (backed by persistent `evidence_data`).
  - Persist `monitoring_sessions`, deduplicated `compliance_events`, and `system_metrics` snapshots while preserving cooldown deduplication and session-scoped `ByteTrack` track IDs.
  - Endpoints (exposed under canonical `/api/...` + proxy compatibility):
    - `GET /api/monitoring/sessions`, `POST /api/monitoring/sessions`, `GET /api/monitoring/sessions/{session_id}`, `POST /api/monitoring/sessions/{session_id}/stop`
    - `GET /api/alerts`, `GET /api/alerts/{event_id}`, `POST /api/alerts/{event_id}/review`
    - `GET /api/alerts/{event_id}/evidence/{variant}` (`original` | `annotated` | `clip`)
    - `GET /api/monitoring/dashboard-summary`
- **Acceptance Tests (`backend/tests/test_persistent_alerts_api.py`)**: Session create/list/detail, duplicate suppression across consecutive frames, evidence JPEG file creation & HTTP retrieval, review creation preserving dismissed events, restart restoration.

### Phase 3 — Evidence-Based Alert History Redesign (Frontend)
- **Files to Modify / Create**:
  - Modify: `frontend/src/types/api.ts`, `frontend/src/services/api.ts`, `frontend/src/components/pages/AlertHistoryPage.tsx`, `frontend/src/App.tsx`
  - Create: `frontend/src/components/alerts/AlertDetailModal.tsx`
- **Behavior**:
  - Fetch persistent alerts & sessions from `/api/alerts` and `/api/monitoring/sessions`.
  - Display evidence thumbnail, violation type, anonymous track ID, confidence, date/time, session badge, and status pill (`pending`, `confirmed`, `dismissed`).
  - Detail drawer/modal renders original vs. annotated frame tabs, optional video clip player, video timestamp, bbox & metadata, model version, and full audit review log.
  - Actions `"Confirm violation"` / `"Mark false alarm"` with reviewer ID, notes, and dismissal reason.

### Phase 4 — Prefect Orchestration (Flows, Work Pool, Worker & Deployments)
- **Files to Modify / Create**:
  - Modify: `src/orchestration/prefect_flows.py`, `docker-compose.yml`, `docker/training.Dockerfile`
  - Create: `prefect.yaml` (and worker entrypoint script `scripts/start_prefect_worker.py`)
- **Flows & Tasks**:
  - Main flow `safeguard_training_pipeline` with 7 explicit `@task` units (`validate_dataset`, `sync_dvc_data`, `preprocess_data`, `train_model`, `evaluate_model`, `log_mlflow`, `register_model_candidate`), structured Prefect logs, retries, parameterized config (`experiment_id`, `dry_run`, `register_threshold_map50`), duration & status tracking.
  - Periodic flow `safeguard_monitoring_drift_flow` executing Evidently proxy drift evaluation + persisting `system_metrics` summary without touching live frame inference.
  - Configure `safeguard-pool` work pool + `prefect-worker` service in Docker Compose so both deployments (`safeguard-training-pipeline/manual`, `safeguard-monitoring-drift/scheduled`) and real runs (with safe dry-run / monitoring execution) appear visibly in `http://localhost:4200`.
- **Acceptance Tests (`tests/test_orchestration_and_drift.py`)**: Validate all 7 tasks in `safeguard_training_pipeline` (dry-run & gating logic without retraining `EXP-E`), retry behavior, and deployment metadata registration.

### Phase 5 — Sample Video Source & Real-Time Streaming in Live Monitoring
- **Files to Modify / Create**:
  - Modify: `backend/app/routes/monitoring.py`, `backend/app/schemas.py`, `frontend/nginx.conf`, `frontend/vite.config.ts`, `frontend/src/components/pages/LiveMonitoringPage.tsx`
  - Create: `backend/app/services/video_stream_service.py`, `frontend/src/hooks/useDemoVideoMonitor.ts`, `docs/datasets/demo_video_sources.md`
- **Behavior**:
  - Add `/api/monitoring/video-sources` (upload verified MP4/WEBM/MOV/AVI saved under `SAFEGUARD_VIDEO_DIR`, plus list/preview endpoints) so operators select/upload a sample video cleanly without fabricated assets (and bundle a clip only when source/license is supplied & verified).
  - Add WebSocket stream endpoint `WS /api/monitoring/ws/video/{session_id}` (and frame playback sync) with bounded queue (`max_in_flight = 1`, frame dropping), feeding frames strictly through `ONNXDetector -> ByteTrackTracker -> PPE Association -> Compliance Rules -> DB Persistence -> Disk Evidence Capture`.
  - Support `Start`, `Pause`, `Stop` monitoring controls, annotated overlay, anonymous track IDs, PPE compliance states, violation counters, recent persisted alerts, FPS, and inference latency.

### Phase 6 — Full Frontend Integration (DB-Backed Overview, Sessions & Analytics)
- **Files to Modify**:
  - `frontend/src/components/pages/OverviewPage.tsx`, `frontend/src/components/pages/AnalyticsPage.tsx`, `frontend/src/components/pages/ModelMonitoringPage.tsx`, `frontend/src/hooks/useSessionTelemetry.ts`, `frontend/src/App.tsx`
- **Behavior**:
  - Hydrate Overview KPIs, Alert History, Monitoring Sessions history table (explicitly labeling `Demo Video` vs `Live Camera` badge), and Analytics charts from PostgreSQL APIs (`GET /api/monitoring/dashboard-summary`, `GET /api/monitoring/sessions`, `GET /api/alerts`). Keep live FPS/client-E2E latency in real-time memory combined cleanly with persisted stats.

### Phase 7 — Automated Tests, E2E Verification & Final Report
- **Files to Modify / Create**:
  - Modify: `frontend/tests/safeguard.spec.ts`, `.github/workflows/ci-tests.yml`, `.github/workflows/docker-build.yml`, `README.md`
  - Create: `backend/tests/test_database.py`, `backend/tests/test_persistent_alerts_api.py`, `backend/tests/test_video_streaming.py`
- **Verification Gates**:
  - CPU CI: `black --check .`, `flake8`, `pytest` (existing 45 + all new DB/API/Prefect/video tests), `npm run lint`, `npm run build`
  - Docker Compose: live multi-service run with Postgres migrations, backend, frontend, Prefect server + worker deployments, Prometheus, Grafana, MLflow
  - Playwright E2E: full sample-video / alert / evidence-modal / review / restart-persistence flow + UI screenshots
  - Strict verification that `EXP-E`, `models/production/safeguard_yolo11s.onnx`, `data/processed/*`, and `mlflow.db` hashes remain unchanged.

---

## Review Focus (Edge Cases to Pin in Tests)
1. Backend startup / Alembic migration idempotency when PostgreSQL is already migrated vs fresh empty volume.
2. Evidence file path resolution across container restarts and safe `404` when an image file is missing on disk.
3. Duplicate suppression (`cooldown_seconds`) writing **1** `compliance_events` row while still updating association streak across consecutive frames.
4. WebSocket demo-video disconnect / pause / early stop gracefully stopping server decode loop and closing the `monitoring_sessions` record without orphan threads.
5. Zero leakage of DB passwords in FastAPI `/health`, structured JSON errors, OpenAPI schemas, or frontend state.
