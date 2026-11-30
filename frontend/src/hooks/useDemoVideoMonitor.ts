import { useCallback, useEffect, useRef, useState } from 'react';
import { buildDemoVideoWsUrl } from '../services/api';
import type {
  ComplianceSummarySchema,
  DemoVideoWsFrameMessage,
  DemoVideoWsMessage,
  DetectionSchema,
  PersistedEventMini,
  PersonAssociationSchema,
  TimingBreakdownSchema,
} from '../types/api';
import type { InferenceConfigState } from '../types/monitoring';

export interface DemoVideoLiveState {
  sessionId: number;
  streamId: string;
  frameSrc: string;
  imageWidth: number;
  imageHeight: number;
  frameIndex: number;
  videoTimestamp: number;
  durationSeconds: number | null;
  fps: number;
  inferenceMs: number;
  totalMs: number;
  detections: DetectionSchema[];
  associations: PersonAssociationSchema[];
  summary: ComplianceSummarySchema;
}

interface UseDemoVideoMonitorOptions {
  config: InferenceConfigState;
  onFrameSuccess: (params: {
    endpoint: string;
    sourcePage: 'live';
    detections: DetectionSchema[];
    timings: TimingBreakdownSchema;
    clientE2EMs: number;
    persistedEvents: PersistedEventMini[];
  }) => void;
  onFpsChange: (fps: number | null) => void;
}

export function useDemoVideoMonitor({
  config,
  onFrameSuccess,
  onFpsChange,
}: UseDemoVideoMonitorOptions) {
  const wsRef = useRef<WebSocket | null>(null);
  const nextTimerRef = useRef<number | null>(null);
  const statusRef = useRef<'idle' | 'connecting' | 'active' | 'paused' | 'stopped' | 'error'>('idle');
  const lastFrameAtRef = useRef<number>(performance.now());

  const [status, setStatus] = useState<
    'idle' | 'connecting' | 'active' | 'paused' | 'stopped' | 'error'
  >('idle');
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [frameState, setFrameState] = useState<DemoVideoLiveState | null>(null);
  const [recentEvents, setRecentEvents] = useState<PersistedEventMini[]>([]);

  const clearTimer = useCallback(() => {
    if (nextTimerRef.current !== null) {
      window.clearTimeout(nextTimerRef.current);
      nextTimerRef.current = null;
    }
  }, []);

  const closeSocket = useCallback(() => {
    clearTimer();
    const ws = wsRef.current;
    wsRef.current = null;
    if (ws) {
      if (ws.readyState === WebSocket.OPEN) {
        try {
          ws.send(JSON.stringify({ action: 'stop' }));
        } catch {
          // Ignore send failure during teardown.
        }
      }
      ws.close();
    }
  }, [clearTimer]);

  const stop = useCallback(() => {
    closeSocket();
    statusRef.current = 'stopped';
    setStatus('stopped');
    onFpsChange(null);
  }, [closeSocket, onFpsChange]);

  const pause = useCallback(() => {
    clearTimer();
    const ws = wsRef.current;
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify({ action: 'pause' }));
    }
  }, [clearTimer]);

  const resume = useCallback(() => {
    const ws = wsRef.current;
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify({ action: 'resume' }));
      nextTimerRef.current = window.setTimeout(() => {
        if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
          lastFrameAtRef.current = performance.now();
          wsRef.current.send(JSON.stringify({ action: 'next' }));
        }
      }, 40);
    }
  }, []);

  const start = useCallback(
    (sourceId: number, stride = 3) => {
      closeSocket();
      setErrorMsg(null);
      setRecentEvents([]);
      statusRef.current = 'connecting';
      setStatus('connecting');

      const wsUrl = buildDemoVideoWsUrl(sourceId, {
        stride,
        conf: config.confThreshold,
        iou: config.iouThreshold,
      });
      const ws = new WebSocket(wsUrl);
      wsRef.current = ws;
      lastFrameAtRef.current = performance.now();

      ws.onmessage = (evt) => {
        try {
          const msg = JSON.parse(evt.data as string) as DemoVideoWsMessage;
          if (msg.type === 'error') {
            setErrorMsg(msg.message ?? 'Demo video stream error.');
            statusRef.current = 'error';
            setStatus('error');
            onFpsChange(null);
            return;
          }
          if (msg.type === 'ended') {
            clearTimer();
            statusRef.current = 'stopped';
            setStatus('stopped');
            onFpsChange(null);
            return;
          }
          if (msg.type === 'status') {
            const st = msg.session_status ?? 'stopped';
            statusRef.current = st;
            setStatus(st);
            if (st !== 'active') {
              onFpsChange(null);
            }
            return;
          }

          const frameMsg = msg as DemoVideoWsFrameMessage;
          const clientE2EMs = Math.round((performance.now() - lastFrameAtRef.current) * 10) / 10;
          statusRef.current = frameMsg.session_status;
          setStatus(frameMsg.session_status);
          onFpsChange(frameMsg.fps);

          setFrameState({
            sessionId: frameMsg.session_id,
            streamId: frameMsg.stream_id,
            frameSrc: `data:image/jpeg;base64,${frameMsg.frame_jpeg_b64}`,
            imageWidth: frameMsg.image_width,
            imageHeight: frameMsg.image_height,
            frameIndex: frameMsg.frame_index,
            videoTimestamp: frameMsg.video_timestamp,
            durationSeconds: frameMsg.duration_seconds,
            fps: frameMsg.fps,
            inferenceMs: frameMsg.timings_ms.inference_ms,
            totalMs: frameMsg.timings_ms.total_ms,
            detections: frameMsg.detections,
            associations: frameMsg.associations,
            summary: frameMsg.summary,
          });

          if (frameMsg.persisted_events.length > 0) {
            setRecentEvents((prev) => [...frameMsg.persisted_events, ...prev].slice(0, 15));
          }

          onFrameSuccess({
            endpoint: '/api/monitoring/ws/video',
            sourcePage: 'live',
            detections: frameMsg.detections,
            timings: frameMsg.timings_ms,
            clientE2EMs,
            persistedEvents: frameMsg.persisted_events,
          });

          // Pull-driven backpressure: request next frame only after current frame lands cleanly.
          if (frameMsg.session_status === 'active') {
            clearTimer();
            nextTimerRef.current = window.setTimeout(() => {
              if (
                wsRef.current === ws &&
                ws.readyState === WebSocket.OPEN &&
                statusRef.current === 'active'
              ) {
                lastFrameAtRef.current = performance.now();
                ws.send(JSON.stringify({ action: 'next' }));
              }
            }, 30);
          }
        } catch {
          setErrorMsg('Malformed WebSocket payload from video stream.');
        }
      };

      ws.onerror = () => {
        setErrorMsg('WebSocket connection error during demo video stream.');
        statusRef.current = 'error';
        setStatus('error');
        onFpsChange(null);
      };

      ws.onclose = () => {
        clearTimer();
        if (statusRef.current === 'active' || statusRef.current === 'connecting') {
          statusRef.current = 'stopped';
          setStatus('stopped');
          onFpsChange(null);
        }
      };
    },
    [
      clearTimer,
      closeSocket,
      config.confThreshold,
      config.iouThreshold,
      onFpsChange,
      onFrameSuccess,
    ],
  );

  useEffect(() => {
    return () => {
      closeSocket();
    };
  }, [closeSocket]);

  return {
    status,
    errorMsg,
    frameState,
    recentEvents,
    start,
    pause,
    resume,
    stop,
  };
}
