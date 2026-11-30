"""Shared FastAPI dependencies for configuration, request IDs, and services."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

from fastapi import Depends, HTTPException, Request, status

from backend.app.config import Settings, get_settings
from backend.app.services.compliance_service import CompliancePipelineService
from backend.app.services.evidence_storage import EvidenceStorage
from backend.app.services.inference_service import InferenceService
from backend.app.services.monitoring_repository import MonitoringRepository
from src.compliance.rules import ComplianceConfig
from src.tracking.tracker import TrackerConfig


def get_inference_service(request: Request) -> InferenceService:
    """Build or retrieve request-scoped InferenceService wrapping app state."""
    existing = getattr(request.app.state, "inference_service", None)
    if existing is not None:
        return existing
    settings = get_settings()
    return InferenceService(
        detector=getattr(request.app.state, "detector", None),
        model_version=str(
            getattr(request.app.state, "loaded_model_version", settings.model_version)
        ),
        max_upload_bytes=settings.max_upload_bytes,
        max_image_dimension=settings.max_image_dimension,
        monitor=getattr(request.app.state, "monitor", None),
    )


def build_compliance_service(
    settings: Settings,
    inference_service: InferenceService,
    repository: MonitoringRepository | None = None,
    evidence_storage: EvidenceStorage | None = None,
) -> CompliancePipelineService:
    """Construct CompliancePipelineService consistently from runtime settings."""
    return CompliancePipelineService(
        inference_service=inference_service,
        compliance_config=ComplianceConfig(
            confirm_frames=settings.compliance_confirm_frames,
            cooldown_seconds=settings.compliance_cooldown_seconds,
            ambiguous_margin=settings.compliance_ambiguous_margin,
            spatial_ambiguity_margin=settings.compliance_spatial_ambiguity_margin,
            capture_evidence=settings.compliance_capture_evidence,
        ),
        tracker_config=TrackerConfig(
            high_conf_threshold=settings.tracker_high_conf,
            low_conf_threshold=settings.tracker_low_conf,
            match_iou_threshold=settings.tracker_iou_threshold,
            max_age=settings.tracker_max_age,
        ),
        repository=repository,
        evidence_storage=evidence_storage,
    )


def get_monitoring_repository(request: Request) -> MonitoringRepository:
    """Retrieve initialized MonitoringRepository from application state."""
    repo = getattr(request.app.state, "monitoring_repo", None)
    if repo is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Application persistence repository is not initialized.",
        )
    return repo


def get_evidence_storage(request: Request) -> EvidenceStorage:
    """Retrieve initialized EvidenceStorage from application state."""
    storage = getattr(request.app.state, "evidence_storage", None)
    if storage is None:
        settings = get_settings()
        return EvidenceStorage(Path(settings.evidence_dir))
    return storage


def get_compliance_service(request: Request) -> CompliancePipelineService:
    """Retrieve singleton CompliancePipelineService initialized in lifespan."""
    existing = getattr(request.app.state, "compliance_service", None)
    if existing is not None:
        return existing
    settings = get_settings()
    return build_compliance_service(
        settings,
        get_inference_service(request),
        repository=getattr(request.app.state, "monitoring_repo", None),
        evidence_storage=getattr(request.app.state, "evidence_storage", None),
    )


def get_request_id(request: Request) -> str:
    """Return correlation request ID assigned by middleware."""
    return str(getattr(request.state, "request_id", "unknown"))


SettingsDep = Annotated[Settings, Depends(get_settings)]
InferenceServiceDep = Annotated[InferenceService, Depends(get_inference_service)]
ComplianceServiceDep = Annotated[
    CompliancePipelineService, Depends(get_compliance_service)
]
MonitoringRepoDep = Annotated[MonitoringRepository, Depends(get_monitoring_repository)]
EvidenceStorageDep = Annotated[EvidenceStorage, Depends(get_evidence_storage)]
RequestIdDep = Annotated[str, Depends(get_request_id)]
