# SafeGuard Demo Video Source Provenance

- **File**: [`data/samples/construction.mp4`](../../data/samples/construction.mp4)
- **Format / Properties**: `1920 x 1080`, `25.0 FPS`, `252` frames (`~10.08 s`, `7,487,006` bytes)
- **Source & License**: Supplied directly by project maintainer in `data/samples/construction.mp4` for SafeGuard local academic demonstration. Operators adding external sample clips via `POST /api/monitoring/video-sources` must provide verified source/license metadata.
- **Inference Compatibility**: Verified against `models/production/safeguard_yolo11s.onnx` (`person`, `helmet`, `vest`, `gloves`, `no_helmet` detections observed across sampled frames `0`, `80`, `160`, `240`) flowing through the production `ONNXDetector -> ByteTrackTracker -> ComplianceEngine -> PostgreSQL -> EvidenceStorage` pipeline.
