export interface ErrorDetail {
  code: string;
  message: string;
  request_id: string;
  details?: Array<Record<string, string>> | null;
}

export interface ErrorResponse {
  error: ErrorDetail;
}

export interface HealthResponse {
  status: string;
  service: string;
  environment: string;
  model_loaded: boolean;
  model_version: string;
  gpu_available: boolean;
  runtime_provider: string;
}

export interface TensorSpecSchema {
  name: string;
  shape: Array<number | string>;
  type: string;
}

export interface ClassItemSchema {
  id: number;
  name: string;
}

export interface ClassesResponse {
  model_version: string;
  classes: ClassItemSchema[];
}

export interface ModelMetadataResponse {
  model_name: string;
  model_version: string;
  architecture: string;
  opset: number | null;
  imgsz: number;
  default_conf: number;
  default_iou: number;
  onnx_sha256: string | null;
  mlflow_run_id: string | null;
  artifact_size_mb: number | null;
  runtime_provider: string;
  class_names: Record<string, string>;
  inputs: TensorSpecSchema[];
  outputs: TensorSpecSchema[];
}

export interface DetectionSchema {
  class_id: number;
  class_name: string;
  confidence: number;
  bbox_xyxy: [number, number, number, number];
}

export interface TimingBreakdownSchema {
  decode_ms: number;
  preprocess_ms: number;
  inference_ms: number;
  postprocess_ms: number;
  total_ms: number;
}

export interface PredictResponse {
  request_id: string;
  model_version: string;
  image_width: number;
  image_height: number;
  conf_threshold: number;
  iou_threshold: number;
  detection_count: number;
  detections: DetectionSchema[];
  timings_ms: TimingBreakdownSchema;
}

export interface FramePredictResponse extends PredictResponse {
  frame_id: string | null;
}

export interface TrackSchema {
  track_id: number;
  bbox_xyxy: [number, number, number, number];
  confidence: number;
  age: number;
  hits: number;
  time_since_update: number;
  state: string;
}

export interface PersonAssociationSchema {
  track_id: number;
  person_confidence: number;
  bbox_xyxy: [number, number, number, number];
  helmet_boxes: DetectionSchema[];
  no_helmet_boxes: DetectionSchema[];
  vest_boxes: DetectionSchema[];
  gloves_boxes: DetectionSchema[];
  helmet_status: string;
  vest_status: string;
  overall_status: string;
  uncertainty_reasons: string[];
  violation_streak: number;
  visibility_status?: string;
}

export interface ComplianceEventSchema {
  event_id: string;
  event_type: string;
  severity: string;
  track_id: number;
  timestamp: number;
  frame_index: number;
  confirmed_frames: number;
  confidence: number;
  bbox_xyxy: [number, number, number, number];
  requires_human_review: boolean;
  message: string;
  violation_category?: string;
  event_status?: string;
  evidence_bbox_xyxy?: [number, number, number, number] | null;
  evidence_frame_b64?: string | null;
}

export interface ComplianceSummarySchema {
  tracked_persons: number;
  compliant_count: number;
  potential_violation_count: number;
  pending_confirmation_count: number;
  unknown_count: number;
  emitted_event_count: number;
  suppressed_duplicates: number;
  uncertain_count?: number;
  insufficient_visibility_count?: number;
  lost_tracks_count?: number;
}

export interface ComplianceMonitorResponse {
  request_id: string;
  stream_id: string;
  frame_id: string | null;
  model_version: string;
  image_width: number;
  image_height: number;
  frame_index: number;
  timestamp: number;
  detections: DetectionSchema[];
  tracks: TrackSchema[];
  lost_tracks?: TrackSchema[];
  associations: PersonAssociationSchema[];
  unmatched_ppe: DetectionSchema[];
  events: ComplianceEventSchema[];
  summary: ComplianceSummarySchema;
  timings_ms: TimingBreakdownSchema;
  compliance_ms: number;
}

export interface ComplianceResetResponse {
  stream_id: string;
  reset: boolean;
  message: string;
}

export type PersistentReviewStatus = 'pending' | 'confirmed' | 'dismissed';
export type AlertReviewAction = 'confirm_violation' | 'mark_false_alarm';

export interface MonitoringSessionSchema {
  id: number;
  stream_id: string;
  session_type: 'webcam' | 'demo_video' | string;
  video_source_id: number | null;
  model_version: string;
  status: 'active' | 'paused' | 'stopped' | string;
  frames_processed: number;
  workers_observed: number;
  violations_count: number;
  started_at: string;
  ended_at: string | null;
  metadata_json: Record<string, unknown>;
}

export interface MonitoringSessionsListResponse {
  total: number;
  items: MonitoringSessionSchema[];
}

export interface AlertReviewSchema {
  id: number;
  review_action: AlertReviewAction | string;
  reviewer_id: string;
  reviewed_at: string;
  notes: string | null;
  dismissal_reason: string | null;
}

export interface PersistentAlertSchema {
  id: number;
  event_uid: string;
  session_id: number;
  stream_id: string | null;
  session_type: string | null;
  track_id: number;
  violation_type: string;
  confidence: number;
  event_timestamp: number;
  video_timestamp: number | null;
  frame_index: number;
  bbox_xyxy: [number, number, number, number];
  detection_metadata: Record<string, unknown>;
  original_frame_url: string | null;
  evidence_frame_url: string | null;
  video_clip_url: string | null;
  model_version: string;
  review_status: PersistentReviewStatus | string;
  created_at: string;
  reviews: AlertReviewSchema[];
}

export interface MonitoringSessionDetailResponse {
  session: MonitoringSessionSchema;
  events: PersistentAlertSchema[];
}

export interface PersistentAlertsListResponse {
  total: number;
  counts_by_status: Record<string, number>;
  items: PersistentAlertSchema[];
}

export interface AlertReviewCreateRequest {
  review_action: AlertReviewAction;
  reviewer_id: string;
  notes?: string | null;
  dismissal_reason?: string | null;
}

export interface AlertReviewActionResponse {
  event: PersistentAlertSchema;
}

export interface DashboardSummaryResponse {
  total_sessions: number;
  active_sessions: number;
  total_frames_processed: number;
  total_workers_observed: number;
  total_alerts: number;
  pending_alerts: number;
  confirmed_alerts: number;
  dismissed_alerts: number;
  alerts_by_violation_type: Record<string, number>;
  mean_recorded_inference_ms: number | null;
}

export interface VideoSourceSchema {
  id: number;
  name: string;
  source_type: string;
  file_path: string | null;
  source_url: string | null;
  license_info: string | null;
  description: string | null;
  duration_seconds: number | null;
  fps: number | null;
  width: number | null;
  height: number | null;
  stream_url: string | null;
  created_at: string;
}

export interface VideoSourcesListResponse {
  total: number;
  items: VideoSourceSchema[];
}

export interface PersistedEventMini {
  event_uid: string;
  violation_type: string;
  track_id: number;
  confidence: number;
  review_status: string;
  evidence_frame_url: string | null;
  video_clip_url: string | null;
}

export interface DemoVideoWsFrameMessage {
  type: 'frame';
  session_id: number;
  stream_id: string;
  session_type: 'demo_video';
  session_status: 'active' | 'paused' | 'stopped';
  video_source_id: number;
  frame_index: number;
  video_timestamp: number;
  duration_seconds: number | null;
  fps: number;
  image_width: number;
  image_height: number;
  frame_jpeg_b64: string;
  detections: DetectionSchema[];
  tracks: TrackSchema[];
  associations: PersonAssociationSchema[];
  summary: ComplianceSummarySchema;
  timings_ms: TimingBreakdownSchema;
  persisted_events: PersistedEventMini[];
}

export interface DemoVideoWsControlMessage {
  type: 'status' | 'ended' | 'error';
  session_id?: number;
  stream_id?: string;
  session_status?: 'active' | 'paused' | 'stopped';
  message?: string;
}

export type DemoVideoWsMessage = DemoVideoWsFrameMessage | DemoVideoWsControlMessage;
