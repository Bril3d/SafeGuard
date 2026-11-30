import type {
  AlertReviewActionResponse,
  AlertReviewCreateRequest,
  ClassesResponse,
  ComplianceMonitorResponse,
  ComplianceResetResponse,
  DashboardSummaryResponse,
  ErrorResponse,
  FramePredictResponse,
  HealthResponse,
  ModelMetadataResponse,
  MonitoringSessionDetailResponse,
  MonitoringSessionSchema,
  MonitoringSessionsListResponse,
  PersistentAlertSchema,
  PersistentAlertsListResponse,
  PredictResponse,
  VideoSourceSchema,
  VideoSourcesListResponse,
} from '../types/api';

const API_BASE_URL =
  import.meta.env.VITE_API_BASE_URL?.replace(/\/+$/, '') || '/api';

export class ApiClientError extends Error {
  status: number;
  code: string;
  requestId?: string;

  constructor(message: string, status: number, code = 'api_error', requestId?: string) {
    super(message);
    this.name = 'ApiClientError';
    this.status = status;
    this.code = code;
    this.requestId = requestId;
  }
}

export function getApiBaseUrl(): string {
  return API_BASE_URL;
}

async function parseErrorResponse(response: Response): Promise<ApiClientError> {
  try {
    const body = (await response.json()) as Partial<ErrorResponse>;
    if (body?.error?.message) {
      return new ApiClientError(
        body.error.message,
        response.status,
        body.error.code,
        body.error.request_id,
      );
    }
  } catch {
    // Fallback to HTTP status message if error body is non-JSON.
  }
  return new ApiClientError(
    `Request failed with HTTP status ${response.status}`,
    response.status,
  );
}

export async function fetchHealth(signal?: AbortSignal): Promise<HealthResponse> {
  const response = await fetch(`${API_BASE_URL}/health`, {
    method: 'GET',
    headers: { Accept: 'application/json' },
    signal,
  });
  if (!response.ok) {
    throw await parseErrorResponse(response);
  }
  return (await response.json()) as HealthResponse;
}

export async function fetchModelMetadata(
  signal?: AbortSignal,
): Promise<ModelMetadataResponse> {
  const response = await fetch(`${API_BASE_URL}/model/metadata`, {
    method: 'GET',
    headers: { Accept: 'application/json' },
    signal,
  });
  if (!response.ok) {
    throw await parseErrorResponse(response);
  }
  return (await response.json()) as ModelMetadataResponse;
}

export async function fetchClasses(signal?: AbortSignal): Promise<ClassesResponse> {
  const response = await fetch(`${API_BASE_URL}/classes`, {
    method: 'GET',
    headers: { Accept: 'application/json' },
    signal,
  });
  if (!response.ok) {
    throw await parseErrorResponse(response);
  }
  return (await response.json()) as ClassesResponse;
}

export interface PredictOptions {
  conf?: number;
  iou?: number;
  onProgress?: (percent: number) => void;
  signal?: AbortSignal;
}

function buildQuery(params: Record<string, string | number | undefined>): string {
  const sp = new URLSearchParams();
  for (const [k, v] of Object.entries(params)) {
    if (v !== undefined) {
      sp.set(k, String(v));
    }
  }
  const qs = sp.toString();
  return qs ? `?${qs}` : '';
}

export function uploadPredictWithProgress(
  file: Blob,
  fileName: string,
  options: PredictOptions = {},
): Promise<{ data: PredictResponse; clientE2EMs: number }> {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    const qs = buildQuery({ conf: options.conf, iou: options.iou });
    const url = `${API_BASE_URL}/predict${qs}`;
    const t0 = performance.now();

    const onAbort = () => xhr.abort();
    if (options.signal) {
      if (options.signal.aborted) {
        reject(new DOMException('Aborted', 'AbortError'));
        return;
      }
      options.signal.addEventListener('abort', onAbort, { once: true });
    }

    xhr.upload.onprogress = (evt) => {
      if (evt.lengthComputable && options.onProgress) {
        options.onProgress(Math.round((evt.loaded / evt.total) * 100));
      }
    };

    xhr.onload = () => {
      options.signal?.removeEventListener('abort', onAbort);
      const clientE2EMs = Math.round((performance.now() - t0) * 10) / 10;
      if (xhr.status >= 200 && xhr.status < 300) {
        try {
          const data = JSON.parse(xhr.responseText) as PredictResponse;
          resolve({ data, clientE2EMs });
        } catch {
          reject(new ApiClientError('Malformed JSON response from /predict', xhr.status));
        }
        return;
      }
      try {
        const err = JSON.parse(xhr.responseText) as Partial<ErrorResponse>;
        reject(
          new ApiClientError(
            err.error?.message || `HTTP ${xhr.status}`,
            xhr.status,
            err.error?.code || 'api_error',
            err.error?.request_id,
          ),
        );
      } catch {
        reject(new ApiClientError(`HTTP ${xhr.status}`, xhr.status));
      }
    };

    xhr.onerror = () => {
      options.signal?.removeEventListener('abort', onAbort);
      reject(new ApiClientError('Network error while uploading image.', 0, 'network_error'));
    };

    xhr.onabort = () => {
      options.signal?.removeEventListener('abort', onAbort);
      reject(new DOMException('Aborted', 'AbortError'));
    };

    const form = new FormData();
    form.append('file', file, fileName);
    xhr.open('POST', url);
    xhr.send(form);
  });
}

export async function fetchAnnotatedImage(
  file: Blob,
  fileName: string,
  options: { conf?: number; iou?: number; format?: 'jpeg' | 'png'; signal?: AbortSignal } = {},
): Promise<{
  blobUrl: string;
  detectionCount: number;
  inferenceMs: number;
  totalMs: number;
  clientE2EMs: number;
}> {
  const qs = buildQuery({
    conf: options.conf,
    iou: options.iou,
    output_format: options.format ?? 'jpeg',
  });
  const form = new FormData();
  form.append('file', file, fileName);
  const t0 = performance.now();
  const response = await fetch(`${API_BASE_URL}/predict/visualize${qs}`, {
    method: 'POST',
    body: form,
    signal: options.signal,
  });
  const clientE2EMs = Math.round((performance.now() - t0) * 10) / 10;
  if (!response.ok) {
    throw await parseErrorResponse(response);
  }
  const blob = await response.blob();
  const blobUrl = URL.createObjectURL(blob);
  return {
    blobUrl,
    detectionCount: Number(response.headers.get('X-Detection-Count') ?? '0'),
    inferenceMs: Number(response.headers.get('X-Inference-Ms') ?? '0'),
    totalMs: Number(response.headers.get('X-Total-Ms') ?? '0'),
    clientE2EMs,
  };
}

export async function predictFrame(
  frameBlob: Blob,
  options: { frameId?: string; conf?: number; iou?: number; signal?: AbortSignal } = {},
): Promise<{ data: FramePredictResponse; clientE2EMs: number }> {
  const qs = buildQuery({
    frame_id: options.frameId,
    conf: options.conf,
    iou: options.iou,
  });
  const form = new FormData();
  form.append('file', frameBlob, `${options.frameId ?? 'frame'}.jpg`);
  const t0 = performance.now();
  const response = await fetch(`${API_BASE_URL}/predict/frame${qs}`, {
    method: 'POST',
    body: form,
    signal: options.signal,
  });
  const clientE2EMs = Math.round((performance.now() - t0) * 10) / 10;
  if (!response.ok) {
    throw await parseErrorResponse(response);
  }
  return { data: (await response.json()) as FramePredictResponse, clientE2EMs };
}

export async function predictComplianceFrame(
  frameBlob: Blob,
  options: {
    streamId?: string;
    frameId?: string;
    conf?: number;
    iou?: number;
    timestamp?: number;
    signal?: AbortSignal;
  } = {},
): Promise<{ data: ComplianceMonitorResponse; clientE2EMs: number }> {
  const qs = buildQuery({
    stream_id: options.streamId ?? 'default',
    frame_id: options.frameId,
    conf: options.conf,
    iou: options.iou,
    timestamp: options.timestamp,
  });
  const form = new FormData();
  form.append('file', frameBlob, `${options.frameId ?? 'frame'}.jpg`);
  const t0 = performance.now();
  const response = await fetch(`${API_BASE_URL}/predict/compliance${qs}`, {
    method: 'POST',
    body: form,
    signal: options.signal,
  });
  const clientE2EMs = Math.round((performance.now() - t0) * 10) / 10;
  if (!response.ok) {
    throw await parseErrorResponse(response);
  }
  return {
    data: (await response.json()) as ComplianceMonitorResponse,
    clientE2EMs,
  };
}

export async function resetComplianceStream(
  streamId = 'default',
): Promise<ComplianceResetResponse> {
  const qs = buildQuery({ stream_id: streamId });
  const response = await fetch(`${API_BASE_URL}/compliance/reset${qs}`, {
    method: 'POST',
  });
  if (!response.ok) {
    throw await parseErrorResponse(response);
  }
  return (await response.json()) as ComplianceResetResponse;
}

export function resolveBackendAssetUrl(pathOrUrl: string | null): string | null {
  if (!pathOrUrl) return null;
  if (pathOrUrl.startsWith('http://') || pathOrUrl.startsWith('https://')) {
    return pathOrUrl;
  }
  if (API_BASE_URL.startsWith('http://') || API_BASE_URL.startsWith('https://')) {
    return `${API_BASE_URL}${pathOrUrl.startsWith('/') ? '' : '/'}${pathOrUrl}`;
  }
  return pathOrUrl;
}

export async function fetchMonitoringSessions(
  options: { sessionType?: string; status?: string; limit?: number; signal?: AbortSignal } = {},
): Promise<MonitoringSessionsListResponse> {
  const qs = buildQuery({
    session_type: options.sessionType,
    status: options.status,
    limit: options.limit,
  });
  const response = await fetch(`${API_BASE_URL}/monitoring/sessions${qs}`, {
    method: 'GET',
    headers: { Accept: 'application/json' },
    signal: options.signal,
  });
  if (!response.ok) {
    throw await parseErrorResponse(response);
  }
  return (await response.json()) as MonitoringSessionsListResponse;
}

export async function createMonitoringSession(body: {
  stream_id: string;
  session_type: 'webcam' | 'demo_video';
  video_source_id?: number | null;
  metadata?: Record<string, unknown>;
}): Promise<MonitoringSessionSchema> {
  const response = await fetch(`${API_BASE_URL}/monitoring/sessions`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', Accept: 'application/json' },
    body: JSON.stringify(body),
  });
  if (!response.ok) {
    throw await parseErrorResponse(response);
  }
  return (await response.json()) as MonitoringSessionSchema;
}

export async function fetchMonitoringSessionDetail(
  sessionId: number,
  signal?: AbortSignal,
): Promise<MonitoringSessionDetailResponse> {
  const response = await fetch(`${API_BASE_URL}/monitoring/sessions/${sessionId}`, {
    method: 'GET',
    headers: { Accept: 'application/json' },
    signal,
  });
  if (!response.ok) {
    throw await parseErrorResponse(response);
  }
  return (await response.json()) as MonitoringSessionDetailResponse;
}

export async function stopMonitoringSession(
  sessionId: number,
): Promise<MonitoringSessionSchema> {
  const response = await fetch(`${API_BASE_URL}/monitoring/sessions/${sessionId}/stop`, {
    method: 'POST',
    headers: { Accept: 'application/json' },
  });
  if (!response.ok) {
    throw await parseErrorResponse(response);
  }
  return (await response.json()) as MonitoringSessionSchema;
}

export async function fetchPersistentAlerts(
  options: {
    reviewStatus?: string;
    sessionId?: number;
    violationType?: string;
    limit?: number;
    signal?: AbortSignal;
  } = {},
): Promise<PersistentAlertsListResponse> {
  const qs = buildQuery({
    review_status: options.reviewStatus,
    session_id: options.sessionId,
    violation_type: options.violationType,
    limit: options.limit,
  });
  const response = await fetch(`${API_BASE_URL}/alerts${qs}`, {
    method: 'GET',
    headers: { Accept: 'application/json' },
    signal: options.signal,
  });
  if (!response.ok) {
    throw await parseErrorResponse(response);
  }
  return (await response.json()) as PersistentAlertsListResponse;
}

export async function fetchAlertDetail(
  eventId: string,
  signal?: AbortSignal,
): Promise<PersistentAlertSchema> {
  const response = await fetch(`${API_BASE_URL}/alerts/${encodeURIComponent(eventId)}`, {
    method: 'GET',
    headers: { Accept: 'application/json' },
    signal,
  });
  if (!response.ok) {
    throw await parseErrorResponse(response);
  }
  return (await response.json()) as PersistentAlertSchema;
}

export async function submitAlertReview(
  eventId: string,
  payload: AlertReviewCreateRequest,
): Promise<AlertReviewActionResponse> {
  const response = await fetch(
    `${API_BASE_URL}/alerts/${encodeURIComponent(eventId)}/review`,
    {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', Accept: 'application/json' },
      body: JSON.stringify(payload),
    },
  );
  if (!response.ok) {
    throw await parseErrorResponse(response);
  }
  return (await response.json()) as AlertReviewActionResponse;
}

export async function fetchDashboardSummary(
  signal?: AbortSignal,
): Promise<DashboardSummaryResponse> {
  const response = await fetch(`${API_BASE_URL}/monitoring/dashboard-summary`, {
    method: 'GET',
    headers: { Accept: 'application/json' },
    signal,
  });
  if (!response.ok) {
    throw await parseErrorResponse(response);
  }
  return (await response.json()) as DashboardSummaryResponse;
}

export async function fetchVideoSources(
  signal?: AbortSignal,
): Promise<VideoSourcesListResponse> {
  const response = await fetch(`${API_BASE_URL}/monitoring/video-sources`, {
    method: 'GET',
    headers: { Accept: 'application/json' },
    signal,
  });
  if (!response.ok) {
    throw await parseErrorResponse(response);
  }
  return (await response.json()) as VideoSourcesListResponse;
}

export async function uploadVideoSource(
  file: File,
  options: { name?: string; licenseInfo?: string } = {},
): Promise<VideoSourceSchema> {
  const form = new FormData();
  form.append('file', file, file.name);
  if (options.name) form.append('name', options.name);
  if (options.licenseInfo) form.append('license_info', options.licenseInfo);

  const response = await fetch(`${API_BASE_URL}/monitoring/video-sources`, {
    method: 'POST',
    body: form,
  });
  if (!response.ok) {
    throw await parseErrorResponse(response);
  }
  return (await response.json()) as VideoSourceSchema;
}

export function buildDemoVideoWsUrl(
  sourceId: number,
  options: { stride?: number; conf?: number; iou?: number } = {},
): string {
  const qs = buildQuery({
    stride: options.stride ?? 3,
    conf: options.conf,
    iou: options.iou,
  });
  const path = `${API_BASE_URL}/monitoring/ws/video/${sourceId}${qs}`;
  if (path.startsWith('http://')) {
    return path.replace(/^http:\/\//, 'ws://');
  }
  if (path.startsWith('https://')) {
    return path.replace(/^https:\/\//, 'wss://');
  }
  const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
  return `${proto}//${window.location.host}${path}`;
}
