import {
  AlertCircle,
  Camera,
  Film,
  Pause,
  Play,
  RotateCcw,
  ShieldAlert,
  Square,
  Upload,
} from 'lucide-react';
import { useCallback, useEffect, useRef, useState } from 'react';
import { useDemoVideoMonitor } from '../../hooks/useDemoVideoMonitor';
import { useWebcamMonitor } from '../../hooks/useWebcamMonitor';
import { getClassStyle } from '../../lib/ppeColors';
import {
  createMonitoringSession,
  fetchVideoSources,
  resolveBackendAssetUrl,
  stopMonitoringSession,
  uploadVideoSource,
} from '../../services/api';
import type {
  ComplianceEventSchema,
  DetectionSchema,
  PersistedEventMini,
  PersonAssociationSchema,
  TimingBreakdownSchema,
  VideoSourceSchema,
} from '../../types/api';
import type { InferenceConfigState } from '../../types/monitoring';
import { Panel, StatusBadge } from '../ui/Primitives';

interface LiveMonitoringPageProps {
  config: InferenceConfigState;
  onLiveActiveChange: (active: boolean) => void;
  onRecordSuccess: (params: {
    endpoint: string;
    sourcePage: 'live';
    detections: DetectionSchema[];
    timings: TimingBreakdownSchema;
    clientE2EMs: number;
    events?: ComplianceEventSchema[];
    streamId?: string;
  }) => void;
  onRecordError: (params: {
    endpoint: string;
    sourcePage: 'live';
    statusCode: number;
    clientE2EMs: number;
    message: string;
  }) => void;
  onFpsChange: (fps: number | null) => void;
  onEventsPersisted?: () => void;
  onNavigateAlerts?: () => void;
}

type SourceMode = 'demo' | 'camera';

function drawFrameOverlay(
  canvas: HTMLCanvasElement | null,
  imageWidth: number,
  imageHeight: number,
  detections: DetectionSchema[],
  associations: PersonAssociationSchema[],
) {
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  if (!ctx) return;

  if (imageWidth <= 0 || imageHeight <= 0) {
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    return;
  }

  canvas.width = imageWidth;
  canvas.height = imageHeight;
  ctx.clearRect(0, 0, canvas.width, canvas.height);

  const fontSize = imageWidth >= 1280 ? 15 : 13;
  const boxHeight = fontSize + 6;
  ctx.font = `600 ${fontSize}px Inter, system-ui, sans-serif`;

  for (const det of detections) {
    const style = getClassStyle(det.class_name);
    const [x1, y1, x2, y2] = det.bbox_xyxy;
    ctx.fillStyle = style.fill;
    ctx.fillRect(x1, y1, Math.max(1, x2 - x1), Math.max(1, y2 - y1));
    ctx.strokeStyle = style.stroke;
    ctx.lineWidth = imageWidth >= 1280 ? 3 : 2;
    ctx.strokeRect(x1, y1, Math.max(1, x2 - x1), Math.max(1, y2 - y1));

    const label = `${style.label} ${(det.confidence * 100).toFixed(0)}%`;
    const tw = ctx.measureText(label).width;
    const py = y1 - boxHeight >= 0 ? y1 - boxHeight : y1;
    ctx.fillStyle = style.stroke;
    ctx.fillRect(x1, py, tw + 10, boxHeight);
    ctx.fillStyle = '#FFFFFF';
    ctx.fillText(label, x1 + 5, py + fontSize);
  }

  for (const assoc of associations) {
    const [x1, y1] = assoc.bbox_xyxy;
    const tag = `#${assoc.track_id} ${assoc.overall_status.replaceAll('_', ' ')}`;
    const bg =
      assoc.overall_status === 'potential_violation'
        ? '#B91C1C'
        : assoc.overall_status === 'pending_confirmation'
          ? '#B45309'
          : assoc.overall_status === 'compliant'
            ? '#15803D'
            : '#475569';
    const tw = ctx.measureText(tag).width;
    ctx.fillStyle = bg;
    ctx.fillRect(x1, Math.max(0, y1 + 2), tw + 12, boxHeight);
    ctx.fillStyle = '#FFFFFF';
    ctx.fillText(tag, x1 + 6, Math.max(fontSize + 2, y1 + fontSize + 2));
  }
}

export function LiveMonitoringPage({
  config,
  onLiveActiveChange,
  onRecordSuccess,
  onRecordError,
  onFpsChange,
  onEventsPersisted,
  onNavigateAlerts,
}: LiveMonitoringPageProps) {
  const [sourceMode, setSourceMode] = useState<SourceMode>('demo');
  const [videoSources, setVideoSources] = useState<VideoSourceSchema[]>([]);
  const [selectedSourceId, setSelectedSourceId] = useState<number | null>(null);
  const [sourcesLoading, setSourcesLoading] = useState(true);
  const [sourceError, setSourceError] = useState<string | null>(null);
  const [uploadingVideo, setUploadingVideo] = useState(false);
  const [frameStride, setFrameStride] = useState<number>(3);

  const demoOverlayRef = useRef<HTMLCanvasElement | null>(null);
  const webcamOverlayRef = useRef<HTMLCanvasElement | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const webcamDbSessionIdRef = useRef<number | null>(null);

  const handleDemoFrameSuccess = useCallback(
    (params: {
      endpoint: string;
      sourcePage: 'live';
      detections: DetectionSchema[];
      timings: TimingBreakdownSchema;
      clientE2EMs: number;
      persistedEvents: PersistedEventMini[];
    }) => {
      onRecordSuccess({
        endpoint: params.endpoint,
        sourcePage: params.sourcePage,
        detections: params.detections,
        timings: params.timings,
        clientE2EMs: params.clientE2EMs,
      });
      if (params.persistedEvents.length > 0) {
        onEventsPersisted?.();
      }
    },
    [onEventsPersisted, onRecordSuccess],
  );

  const {
    status: demoStatus,
    errorMsg: demoError,
    frameState: demoState,
    recentEvents: demoRecentEvents,
    start: startDemo,
    pause: pauseDemo,
    resume: resumeDemo,
    stop: stopDemo,
  } = useDemoVideoMonitor({
    config,
    onFrameSuccess: handleDemoFrameSuccess,
    onFpsChange,
  });

  const {
    videoRef,
    status: webcamStatus,
    errorMsg: webcamError,
    liveState: webcamState,
    start: startWebcam,
    stop: stopWebcam,
    resetStreamState,
  } = useWebcamMonitor({
    config,
    onSuccess: onRecordSuccess,
    onError: onRecordError,
    onFpsChange,
  });

  const refreshSources = useCallback(async (signal?: AbortSignal) => {
    setSourcesLoading(true);
    setSourceError(null);
    try {
      const res = await fetchVideoSources(signal);
      if (signal?.aborted) return;
      setVideoSources(res.items);
      setSelectedSourceId((prev) => {
        if (prev !== null && res.items.some((s) => s.id === prev)) return prev;
        return res.items[0]?.id ?? null;
      });
    } catch (err) {
      if (signal?.aborted) return;
      setSourceError(err instanceof Error ? err.message : 'Unable to load demo video sources.');
    } finally {
      if (!signal?.aborted) setSourcesLoading(false);
    }
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    void refreshSources(controller.signal);
    return () => controller.abort();
  }, [refreshSources]);

  useEffect(() => {
    onLiveActiveChange(demoStatus === 'active' || webcamStatus === 'running');
  }, [demoStatus, onLiveActiveChange, webcamStatus]);

  useEffect(() => {
    drawFrameOverlay(
      demoOverlayRef.current,
      demoState?.imageWidth ?? 0,
      demoState?.imageHeight ?? 0,
      demoState?.detections ?? [],
      demoState?.associations ?? [],
    );
  }, [demoState]);

  useEffect(() => {
    drawFrameOverlay(
      webcamOverlayRef.current,
      webcamState?.imageWidth ?? 0,
      webcamState?.imageHeight ?? 0,
      webcamState?.detections ?? [],
      webcamState?.associations ?? [],
    );
  }, [webcamState]);

  const handleModeChange = (mode: SourceMode) => {
    if (mode === sourceMode) return;
    if (mode === 'camera' && (demoStatus === 'active' || demoStatus === 'paused')) {
      stopDemo();
    }
    if (mode === 'demo' && webcamStatus === 'running') {
      void handleStopWebcam();
    }
    setSourceMode(mode);
  };

  const handleStartWebcam = async () => {
    try {
      const session = await createMonitoringSession({
        stream_id: 'webcam-live',
        session_type: 'webcam',
        metadata: { source: 'browser_webcam' },
      });
      webcamDbSessionIdRef.current = session.id;
    } catch {
      webcamDbSessionIdRef.current = null;
    }
    await startWebcam();
  };

  const handleStopWebcam = async () => {
    stopWebcam();
    const sessionId = webcamDbSessionIdRef.current;
    webcamDbSessionIdRef.current = null;
    if (sessionId !== null) {
      try {
        await stopMonitoringSession(sessionId);
        onEventsPersisted?.();
      } catch {
        // Non-fatal teardown failure.
      }
    }
  };

  const handleUploadSampleVideo = async (file: File) => {
    setUploadingVideo(true);
    setSourceError(null);
    try {
      const created = await uploadVideoSource(file, {
        name: file.name.replace(/\.[^.]+$/, ''),
        licenseInfo: 'User-uploaded demo clip',
      });
      setVideoSources((prev) => [created, ...prev]);
      setSelectedSourceId(created.id);
    } catch (err) {
      setSourceError(err instanceof Error ? err.message : 'Failed to upload video file.');
    } finally {
      setUploadingVideo(false);
    }
  };

  const selectedSource =
    videoSources.find((s) => s.id === selectedSourceId) ?? videoSources[0] ?? null;
  const activeError = sourceMode === 'demo' ? demoError || sourceError : webcamError;

  const activeAssociations =
    sourceMode === 'demo'
      ? (demoState?.associations ?? [])
      : (webcamState?.associations ?? []);

  const demoSummary = demoState?.summary;
  const webcamCompliant = webcamState
    ? webcamState.associations.filter((a) => a.overall_status === 'compliant').length
    : 0;
  const webcamViolations = webcamState
    ? webcamState.associations.filter((a) => a.overall_status === 'potential_violation').length
    : 0;
  const webcamPending = webcamState
    ? webcamState.associations.filter((a) => a.overall_status === 'pending_confirmation').length
    : 0;

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <h1 className="text-xl font-semibold tracking-tight text-[#0F172A]">
            Live Monitoring
          </h1>
          <p className="mt-0.5 text-sm text-[#475569]">
            Real-time PPE detection, anonymous ByteTrack IDs, compliance alerts, and durable evidence capture for Demo Video or Live Camera feeds.
          </p>
        </div>

        <div className="inline-flex rounded border border-[#D1D5DB] bg-white p-0.5 text-xs">
          <button
            type="button"
            onClick={() => handleModeChange('demo')}
            className={`inline-flex items-center gap-1.5 rounded px-3 py-1.5 font-medium ${
              sourceMode === 'demo'
                ? 'bg-[#0F172A] text-white'
                : 'text-[#475569] hover:text-[#0F172A]'
            }`}
          >
            <Film className="h-3.5 w-3.5" />
            Demo Video Stream
          </button>
          <button
            type="button"
            onClick={() => handleModeChange('camera')}
            className={`inline-flex items-center gap-1.5 rounded px-3 py-1.5 font-medium ${
              sourceMode === 'camera'
                ? 'bg-[#0F172A] text-white'
                : 'text-[#475569] hover:text-[#0F172A]'
            }`}
          >
            <Camera className="h-3.5 w-3.5" />
            Live Camera
          </button>
        </div>
      </div>

      {sourceMode === 'demo' ? (
        <div className="flex flex-wrap items-center justify-between gap-3 rounded-md border border-[#D1D5DB] bg-white px-4 py-3 text-xs">
          <div className="flex flex-wrap items-center gap-2">
            <label htmlFor="demo-video-select" className="font-medium text-[#0F172A]">
              Demo Video:
            </label>
            <select
              id="demo-video-select"
              value={selectedSourceId ?? ''}
              disabled={
                sourcesLoading || demoStatus === 'active' || demoStatus === 'connecting'
              }
              onChange={(e) => setSelectedSourceId(Number(e.target.value))}
              className="rounded border border-[#D1D5DB] bg-[#F8FAFC] px-2.5 py-1.5 text-xs text-[#0F172A]"
            >
              {videoSources.length === 0 ? (
                <option value="">No video sources found</option>
              ) : (
                videoSources.map((src) => (
                  <option key={src.id} value={src.id}>
                    {src.name}
                    {src.width && src.height ? ` (${src.width}x${src.height})` : ''}
                    {src.duration_seconds ? ` · ${src.duration_seconds.toFixed(1)}s` : ''}
                  </option>
                ))
              )}
            </select>

            <label htmlFor="demo-stride-select" className="ml-2 font-medium text-[#475569]">
              Frame Step:
            </label>
            <select
              id="demo-stride-select"
              value={frameStride}
              disabled={demoStatus === 'active' || demoStatus === 'connecting'}
              onChange={(e) => setFrameStride(Number(e.target.value))}
              className="rounded border border-[#D1D5DB] bg-[#F8FAFC] px-2 py-1.5 text-xs text-[#0F172A]"
            >
              <option value={1}>Every frame (1x)</option>
              <option value={2}>Every 2nd frame</option>
              <option value={3}>Every 3rd frame (Recommended)</option>
              <option value={5}>Every 5th frame</option>
            </select>

            <input
              ref={fileInputRef}
              type="file"
              accept="video/mp4,video/webm,.mp4,.webm"
              className="hidden"
              onChange={(e) => {
                const file = e.target.files?.[0];
                e.target.value = '';
                if (file) void handleUploadSampleVideo(file);
              }}
            />
            <button
              type="button"
              onClick={() => fileInputRef.current?.click()}
              disabled={uploadingVideo || demoStatus === 'active'}
              className="inline-flex items-center gap-1.5 rounded border border-[#D1D5DB] bg-white px-2.5 py-1.5 font-medium text-[#0F172A] hover:bg-slate-50 disabled:opacity-50"
            >
              <Upload className="h-3.5 w-3.5" />
              {uploadingVideo ? 'Uploading...' : 'Upload Clip'}
            </button>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            {demoStatus === 'idle' || demoStatus === 'stopped' || demoStatus === 'error' ? (
              <button
                type="button"
                disabled={!selectedSource}
                onClick={() => {
                  if (selectedSource) startDemo(selectedSource.id, frameStride);
                }}
                className="inline-flex items-center gap-1.5 rounded border border-emerald-800 bg-emerald-700 px-3 py-1.5 font-medium text-white hover:bg-emerald-800 disabled:opacity-50"
              >
                <Play className="h-3.5 w-3.5" />
                Start Monitoring
              </button>
            ) : null}

            {demoStatus === 'active' ? (
              <button
                type="button"
                onClick={pauseDemo}
                className="inline-flex items-center gap-1.5 rounded border border-amber-700 bg-amber-600 px-3 py-1.5 font-medium text-white hover:bg-amber-700"
              >
                <Pause className="h-3.5 w-3.5" />
                Pause Monitoring
              </button>
            ) : null}

            {demoStatus === 'paused' ? (
              <button
                type="button"
                onClick={resumeDemo}
                className="inline-flex items-center gap-1.5 rounded border border-emerald-800 bg-emerald-700 px-3 py-1.5 font-medium text-white hover:bg-emerald-800"
              >
                <Play className="h-3.5 w-3.5" />
                Resume Monitoring
              </button>
            ) : null}

            {demoStatus === 'connecting' || demoStatus === 'active' || demoStatus === 'paused' ? (
              <button
                type="button"
                onClick={stopDemo}
                className="inline-flex items-center gap-1.5 rounded border border-red-800 bg-red-700 px-3 py-1.5 font-medium text-white hover:bg-red-800"
              >
                <Square className="h-3.5 w-3.5" />
                Stop Monitoring
              </button>
            ) : null}
          </div>
        </div>
      ) : (
        <div className="flex flex-wrap items-center justify-end gap-2 rounded-md border border-[#D1D5DB] bg-white px-4 py-3 text-xs">
          {webcamStatus !== 'running' ? (
            <button
              type="button"
              onClick={() => void handleStartWebcam()}
              disabled={webcamStatus === 'starting'}
              className="inline-flex items-center gap-1.5 rounded border border-emerald-800 bg-emerald-700 px-3 py-1.5 font-medium text-white hover:bg-emerald-800 disabled:opacity-50"
            >
              <Camera className="h-3.5 w-3.5" />
              {webcamStatus === 'starting' ? 'Requesting Camera...' : 'Start Camera'}
            </button>
          ) : (
            <button
              type="button"
              onClick={() => void handleStopWebcam()}
              className="inline-flex items-center gap-1.5 rounded border border-red-800 bg-red-700 px-3 py-1.5 font-medium text-white hover:bg-red-800"
            >
              <Square className="h-3.5 w-3.5" />
              Stop Camera
            </button>
          )}
          <button
            type="button"
            onClick={() => void resetStreamState()}
            className="inline-flex items-center gap-1.5 rounded border border-[#D1D5DB] bg-white px-3 py-1.5 font-medium text-[#0F172A] hover:bg-slate-50"
          >
            <RotateCcw className="h-3.5 w-3.5" />
            Reset Track State
          </button>
        </div>
      )}

      {activeError ? (
        <div className="flex items-start gap-2 rounded border border-red-300 bg-red-50 p-3 text-xs text-red-900">
          <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-red-700" />
          <span>{activeError}</span>
        </div>
      ) : null}

      <div className="grid grid-cols-1 gap-4 xl:grid-cols-12">
        <Panel
          title={
            sourceMode === 'demo'
              ? 'Demo Video Stream & Real-Time Annotated Detections'
              : 'Webcam Stream & Canvas Detection Overlay'
          }
          subtitle={
            sourceMode === 'demo'
              ? `Pipeline: Frame -> ONNXDetector -> ByteTrack -> PPE Compliance -> PostgreSQL Events${selectedSource?.license_info ? ` · ${selectedSource.license_info}` : ''}`
              : `Mode: ${config.enableComplianceOnLive ? 'Tracking + Compliance Rules (/predict/compliance)' : 'Stateless Frame (/predict/frame)'}`
          }
          className="xl:col-span-8"
          actions={
            sourceMode === 'demo' ? (
              <div className="flex flex-wrap gap-2">
                <StatusBadge tone="info">Demo Video</StatusBadge>
                <StatusBadge
                  tone={
                    demoStatus === 'active'
                      ? 'ok'
                      : demoStatus === 'paused'
                        ? 'warn'
                        : demoStatus === 'error'
                          ? 'alert'
                          : 'neutral'
                  }
                >
                  Session: {demoStatus}
                </StatusBadge>
                <StatusBadge tone="info">
                  FPS: {demoState ? demoState.fps.toFixed(1) : '0.0'}
                </StatusBadge>
              </div>
            ) : (
              <div className="flex flex-wrap gap-2">
                <StatusBadge tone="neutral">Live Camera</StatusBadge>
                <StatusBadge tone={webcamStatus === 'running' ? 'ok' : 'neutral'}>
                  {webcamStatus}
                </StatusBadge>
                <StatusBadge tone="info">
                  FPS: {webcamState ? webcamState.fps.toFixed(1) : '0.0'}
                </StatusBadge>
              </div>
            )
          }
        >
          {sourceMode === 'demo' ? (
            <div className="space-y-2">
              <div className="relative flex min-h-[360px] items-center justify-center overflow-hidden rounded border border-[#D1D5DB] bg-[#0F172A]">
                {demoState ? (
                  <div
                    className="relative max-h-[500px] w-full"
                    style={{
                      aspectRatio: `${demoState.imageWidth} / ${demoState.imageHeight}`,
                    }}
                  >
                    <img
                      src={demoState.frameSrc}
                      alt="Live demo monitoring frame"
                      className="block h-full w-full object-contain"
                    />
                    <canvas
                      ref={demoOverlayRef}
                      className="pointer-events-none absolute inset-0 h-full w-full"
                    />
                  </div>
                ) : (
                  <div className="flex flex-col items-center justify-center px-6 py-16 text-center text-slate-300">
                    <Film className="h-9 w-9 text-slate-400" />
                    <p className="mt-2 text-xs">
                      Select a demo video and click <strong>Start Monitoring</strong> to run the full ONNX + ByteTrack + PPE compliance pipeline over WebSocket.
                    </p>
                    {selectedSource?.description ? (
                      <p className="mt-1 max-w-md text-[11px] text-slate-400">
                        {selectedSource.description}
                      </p>
                    ) : null}
                  </div>
                )}
              </div>

              {demoState ? (
                <div className="flex flex-wrap items-center justify-between gap-2 text-xs tabular-nums text-[#475569]">
                  <span>
                    Session #{demoState.sessionId} ({demoState.streamId}) · Frame #{demoState.frameIndex}
                  </span>
                  <span>
                    Video Time: {demoState.videoTimestamp.toFixed(1)}s
                    {demoState.durationSeconds
                      ? ` / ${demoState.durationSeconds.toFixed(1)}s`
                      : ''}
                  </span>
                </div>
              ) : null}
            </div>
          ) : (
            <div className="relative flex min-h-[360px] items-center justify-center overflow-hidden rounded border border-[#D1D5DB] bg-[#0F172A]">
              <video
                ref={videoRef}
                muted
                playsInline
                className="block max-h-[480px] w-full object-contain"
              />
              <canvas
                ref={webcamOverlayRef}
                className="pointer-events-none absolute inset-0 h-full w-full object-contain"
              />
              {webcamStatus !== 'running' ? (
                <div className="absolute inset-0 flex flex-col items-center justify-center bg-[#0F172A]/85 px-4 text-center text-slate-300">
                  <Camera className="h-8 w-8 text-slate-400" />
                  <p className="mt-2 text-xs">
                    Click <strong>Start Camera</strong> to grant browser camera access. No raw video frames are saved.
                  </p>
                </div>
              ) : null}
            </div>
          )}
        </Panel>

        <Panel
          title="Live Telemetry & Compliance Counters"
          subtitle="Real-time inference latency, PPE states, and persisted events"
          className="xl:col-span-4"
        >
          <div className="space-y-3 text-xs tabular-nums">
            <div className="grid grid-cols-2 gap-2">
              <div className="rounded border border-[#E5E7EB] bg-[#F9FAFB] p-2.5">
                <div className="text-[#475569]">Inference Latency</div>
                <div className="mt-0.5 font-mono text-base font-semibold">
                  {sourceMode === 'demo'
                    ? demoState
                      ? `${demoState.inferenceMs.toFixed(1)} ms`
                      : '-'
                    : webcamState
                      ? `${webcamState.serverInferenceMs.toFixed(1)} ms`
                      : '-'}
                </div>
              </div>
              <div className="rounded border border-[#E5E7EB] bg-[#F9FAFB] p-2.5">
                <div className="text-[#475569]">
                  {sourceMode === 'demo' ? 'Server Total' : 'Client E2E'}
                </div>
                <div className="mt-0.5 font-mono text-base font-semibold">
                  {sourceMode === 'demo'
                    ? demoState
                      ? `${demoState.totalMs.toFixed(1)} ms`
                      : '-'
                    : webcamState
                      ? `${webcamState.clientE2EMs.toFixed(1)} ms`
                      : '-'}
                </div>
              </div>
              <div className="rounded border border-[#E5E7EB] bg-[#F9FAFB] p-2.5">
                <div className="text-[#475569]">Compliant Workers</div>
                <div className="mt-0.5 font-semibold text-emerald-700">
                  {sourceMode === 'demo'
                    ? (demoSummary?.compliant_count ?? 0)
                    : webcamCompliant}
                </div>
              </div>
              <div className="rounded border border-[#E5E7EB] bg-[#F9FAFB] p-2.5">
                <div className="text-[#475569]">Potential Violations</div>
                <div className="mt-0.5 font-semibold text-red-700">
                  {sourceMode === 'demo'
                    ? (demoSummary?.potential_violation_count ?? 0)
                    : webcamViolations}
                </div>
              </div>
              <div className="rounded border border-[#E5E7EB] bg-[#F9FAFB] p-2.5">
                <div className="text-[#475569]">Pending Confirmation</div>
                <div className="mt-0.5 font-semibold text-amber-700">
                  {sourceMode === 'demo'
                    ? (demoSummary?.pending_confirmation_count ?? 0)
                    : webcamPending}
                </div>
              </div>
              <div className="rounded border border-[#E5E7EB] bg-[#F9FAFB] p-2.5">
                <div className="text-[#475569]">
                  {sourceMode === 'demo' ? 'Frame Index' : 'Dropped Stale'}
                </div>
                <div className="mt-0.5 font-semibold">
                  {sourceMode === 'demo'
                    ? (demoState?.frameIndex ?? 0)
                    : (webcamState?.droppedFrames ?? 0)}
                </div>
              </div>
            </div>

            <div>
              <h3 className="font-semibold text-[#0F172A]">Tracked Associations</h3>
              {activeAssociations.length === 0 ? (
                <p className="mt-1 text-[#64748B]">No active tracked persons in current frame.</p>
              ) : (
                <ul className="mt-2 max-h-44 space-y-1.5 overflow-y-auto">
                  {activeAssociations.map((a) => (
                    <li
                      key={a.track_id}
                      className="flex items-center justify-between rounded border border-[#E5E7EB] bg-[#F9FAFB] px-2.5 py-2"
                    >
                      <span>
                        Track #{a.track_id} · Helmet: {a.helmet_status} · Vest: {a.vest_status}
                      </span>
                      <StatusBadge
                        tone={
                          a.overall_status === 'potential_violation'
                            ? 'alert'
                            : a.overall_status === 'pending_confirmation'
                              ? 'warn'
                              : a.overall_status === 'compliant'
                                ? 'ok'
                                : 'neutral'
                        }
                      >
                        {a.overall_status.replaceAll('_', ' ')}
                      </StatusBadge>
                    </li>
                  ))}
                </ul>
              )}
            </div>

            {sourceMode === 'demo' ? (
              <div>
                <div className="flex items-center justify-between">
                  <h3 className="flex items-center gap-1.5 font-semibold text-[#0F172A]">
                    <ShieldAlert className="h-3.5 w-3.5 text-red-700" />
                    Recent Session Alerts
                  </h3>
                  {onNavigateAlerts ? (
                    <button
                      type="button"
                      onClick={onNavigateAlerts}
                      className="text-[11px] font-medium text-[#1D4ED8] hover:underline"
                    >
                      Open Alert History
                    </button>
                  ) : null}
                </div>
                {demoRecentEvents.length === 0 ? (
                  <p className="mt-1 text-[#64748B]">
                    No deduplicated compliance alerts persisted yet in this session.
                  </p>
                ) : (
                  <ul className="mt-2 max-h-52 space-y-1.5 overflow-y-auto">
                    {demoRecentEvents.map((ev) => {
                      const thumbUrl = resolveBackendAssetUrl(ev.evidence_frame_url);
                      return (
                        <li
                          key={ev.event_uid}
                          className="flex items-center gap-2 rounded border border-[#E5E7EB] bg-[#F9FAFB] p-2"
                        >
                          {thumbUrl ? (
                            <img
                              src={thumbUrl}
                              alt={ev.violation_type}
                              className="h-10 w-14 shrink-0 rounded border border-[#D1D5DB] object-cover"
                            />
                          ) : null}
                          <div className="min-w-0 flex-1">
                            <div className="truncate font-semibold text-[#0F172A]">
                              {ev.violation_type} · Track #{ev.track_id}
                            </div>
                            <div className="text-[11px] text-[#475569]">
                              {(ev.confidence * 100).toFixed(1)}% · Status: {ev.review_status}
                            </div>
                          </div>
                        </li>
                      );
                    })}
                  </ul>
                )}
              </div>
            ) : null}
          </div>
        </Panel>
      </div>
    </div>
  );
}
