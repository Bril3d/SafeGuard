import { Activity, AlertTriangle, Camera, Film, ImageIcon, Images } from 'lucide-react';
import { useEffect, useState } from 'react';
import {
  fetchDashboardSummary,
  fetchMonitoringSessions,
  fetchPersistentAlerts,
  resolveBackendAssetUrl,
} from '../../services/api';
import type {
  DashboardSummaryResponse,
  HealthResponse,
  ModelMetadataResponse,
  MonitoringSessionSchema,
  PersistentAlertSchema,
} from '../../types/api';
import type {
  InferenceConfigState,
  PageId,
  RequestTelemetryRecord,
  SessionStats,
} from '../../types/monitoring';
import { MetricTile, Panel, StatusBadge } from '../ui/Primitives';

interface OverviewPageProps {
  health: HealthResponse | null;
  metadata: ModelMetadataResponse | null;
  stats: SessionStats;
  dbSummary: DashboardSummaryResponse | null;
  recentRecords: RequestTelemetryRecord[];
  config: InferenceConfigState;
  onNavigate: (page: PageId) => void;
}

export function OverviewPage({
  health,
  metadata,
  stats,
  dbSummary,
  recentRecords,
  config,
  onNavigate,
}: OverviewPageProps) {
  const [liveSummary, setLiveSummary] = useState<DashboardSummaryResponse | null>(dbSummary);
  const [persistedAlerts, setPersistedAlerts] = useState<PersistentAlertSchema[]>([]);
  const [sessions, setSessions] = useState<MonitoringSessionSchema[]>([]);
  const [dbError, setDbError] = useState<string | null>(null);

  useEffect(() => {
    setLiveSummary(dbSummary);
  }, [dbSummary]);

  useEffect(() => {
    const controller = new AbortController();
    Promise.all([
      fetchDashboardSummary(controller.signal),
      fetchPersistentAlerts({ limit: 5, signal: controller.signal }),
      fetchMonitoringSessions({ limit: 8, signal: controller.signal }),
    ])
      .then(([summaryRes, alertsRes, sessionsRes]) => {
        if (controller.signal.aborted) return;
        setLiveSummary(summaryRes);
        setPersistedAlerts(alertsRes.items);
        setSessions(sessionsRes.items);
        setDbError(null);
      })
      .catch((err) => {
        if (controller.signal.aborted) return;
        setDbError(err instanceof Error ? err.message : 'Unable to fetch persisted telemetry.');
      });
    return () => controller.abort();
  }, []);

  const totalPositivePpe =
    stats.ppeCounts.helmet + stats.ppeCounts.vest + stats.ppeCounts.gloves;
  const summary = liveSummary ?? dbSummary;

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <h1 className="text-xl font-semibold tracking-tight text-[#0F172A]">
            Operational Overview
          </h1>
          <p className="mt-0.5 text-sm text-[#475569]">
            PostgreSQL-backed monitoring statistics, recent persisted alerts, and live ONNX Runtime telemetry.
          </p>
        </div>
        <div className="flex flex-wrap gap-2">
          <button
            type="button"
            onClick={() => onNavigate('image')}
            className="inline-flex items-center gap-1.5 rounded border border-[#0F172A] bg-[#0F172A] px-3 py-1.5 text-xs font-medium text-white hover:bg-slate-800"
          >
            <ImageIcon className="h-3.5 w-3.5" />
            Analyze Image
          </button>
          <button
            type="button"
            onClick={() => onNavigate('live')}
            className="inline-flex items-center gap-1.5 rounded border border-[#D1D5DB] bg-white px-3 py-1.5 text-xs font-medium text-[#0F172A] hover:bg-slate-50"
          >
            <Camera className="h-3.5 w-3.5" />
            Open Live Monitor
          </button>
          <button
            type="button"
            onClick={() => onNavigate('gallery')}
            className="inline-flex items-center gap-1.5 rounded border border-[#D1D5DB] bg-white px-3 py-1.5 text-xs font-medium text-[#0F172A] hover:bg-slate-50"
          >
            <Images className="h-3.5 w-3.5" />
            Example Gallery
          </button>
        </div>
      </div>

      {dbError ? (
        <div className="rounded border border-amber-300 bg-amber-50 px-3 py-2 text-xs text-amber-900">
          Database summary warning: {dbError}
        </div>
      ) : null}

      <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 xl:grid-cols-4">
        <MetricTile
          label="Monitoring Sessions (DB)"
          value={summary?.total_sessions ?? 0}
          detail={`${summary?.active_sessions ?? 0} active · ${summary?.total_frames_processed ?? 0} frames processed`}
          tone="info"
        />
        <MetricTile
          label="Persisted Alerts (DB)"
          value={summary?.total_alerts ?? 0}
          detail={`Pending ${summary?.pending_alerts ?? 0} · Confirmed ${summary?.confirmed_alerts ?? 0} · Dismissed ${summary?.dismissed_alerts ?? 0}`}
          tone={(summary?.pending_alerts ?? 0) > 0 ? 'alert' : 'neutral'}
        />
        <MetricTile
          label="Observed Workers (DB)"
          value={summary?.total_workers_observed ?? 0}
          detail={
            summary?.mean_recorded_inference_ms != null
              ? `Mean recorded infer ${summary.mean_recorded_inference_ms.toFixed(1)} ms`
              : 'No recorded stream metrics yet'
          }
          tone="ok"
        />
        <MetricTile
          label="Browser Session Detections"
          value={stats.totalPersonsDetected}
          detail={`Positive PPE ${totalPositivePpe} · no_helmet ${stats.missingPpePredictions}`}
          tone={stats.missingPpePredictions > 0 ? 'warn' : 'neutral'}
        />
      </div>

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-3">
        <Panel
          title="Runtime & Threshold Configuration"
          subtitle="Active inference contract reported by FastAPI"
          className="lg:col-span-2"
        >
          <div className="grid grid-cols-2 gap-3 text-xs sm:grid-cols-3">
            <div className="rounded border border-[#E5E7EB] bg-[#F9FAFB] p-3">
              <div className="text-[#475569]">Architecture</div>
              <div className="mt-1 font-semibold text-[#0F172A]">
                {metadata?.architecture ?? 'Unavailable'}
              </div>
            </div>
            <div className="rounded border border-[#E5E7EB] bg-[#F9FAFB] p-3">
              <div className="text-[#475569]">Model Status</div>
              <div className="mt-1 font-semibold text-[#0F172A]">
                {health?.model_loaded ? 'Loaded' : 'Unavailable'}
              </div>
            </div>
            <div className="rounded border border-[#E5E7EB] bg-[#F9FAFB] p-3">
              <div className="text-[#475569]">ONNX Opset / Input</div>
              <div className="mt-1 font-mono font-semibold text-[#0F172A]">
                {metadata ? `opset ${metadata.opset ?? '-'} / ${metadata.imgsz}px` : '-'}
              </div>
            </div>
            <div className="rounded border border-[#E5E7EB] bg-[#F9FAFB] p-3">
              <div className="text-[#475569]">Confidence Cutoff</div>
              <div className="mt-1 font-mono font-semibold text-[#0F172A]">
                {config.confThreshold.toFixed(2)}
              </div>
            </div>
            <div className="rounded border border-[#E5E7EB] bg-[#F9FAFB] p-3">
              <div className="text-[#475569]">NMS IoU Cutoff</div>
              <div className="mt-1 font-mono font-semibold text-[#0F172A]">
                {config.iouThreshold.toFixed(2)}
              </div>
            </div>
            <div className="rounded border border-[#E5E7EB] bg-[#F9FAFB] p-3">
              <div className="text-[#475569]">Browser Mean / P95 E2E</div>
              <div className="mt-1 font-mono font-semibold text-[#0F172A] tabular-nums">
                {stats.meanApiResponseMs !== null
                  ? `${stats.meanApiResponseMs} / ${stats.p95ApiResponseMs} ms`
                  : 'No requests yet'}
              </div>
            </div>
          </div>

          <div className="mt-4 rounded border border-amber-300 bg-amber-50 px-3 py-2 text-xs text-amber-950">
            <strong>Safety Scope:</strong> Missing positive vest or gloves detections resolve as{' '}
            <code>unknown</code> rather than violations. Only confirmed explicit{' '}
            <code>no_helmet</code> detections raise potential review alerts.
          </div>
        </Panel>

        <Panel
          title="Recent Potential Alerts"
          subtitle="Persisted in PostgreSQL across restarts"
          actions={
            <button
              type="button"
              onClick={() => onNavigate('alerts')}
              className="text-xs font-medium text-sky-700 hover:underline"
            >
              Open queue
            </button>
          }
        >
          {persistedAlerts.length === 0 ? (
            <div className="flex flex-col items-start gap-2 py-4 text-xs text-[#475569]">
              <AlertTriangle className="h-4 w-4 text-slate-400" />
              <p>
                No persisted compliance alerts recorded in PostgreSQL yet. Run Live Monitoring or Demo Video to persist evidence-backed events.
              </p>
            </div>
          ) : (
            <ul className="space-y-2">
              {persistedAlerts.map((evt) => {
                const thumbUrl = resolveBackendAssetUrl(evt.evidence_frame_url);
                return (
                  <li
                    key={evt.event_uid}
                    className="flex items-start gap-2.5 rounded border border-[#E5E7EB] bg-[#F9FAFB] p-2.5 text-xs"
                  >
                    {thumbUrl ? (
                      <img
                        src={thumbUrl}
                        alt={evt.violation_type}
                        className="h-10 w-14 shrink-0 rounded border border-[#D1D5DB] object-cover"
                      />
                    ) : null}
                    <div className="min-w-0 flex-1">
                      <div className="flex items-center justify-between gap-2">
                        <span className="font-semibold text-[#0F172A]">
                          {evt.violation_type} · #{evt.track_id}
                        </span>
                        <StatusBadge
                          tone={
                            evt.review_status === 'dismissed'
                              ? 'neutral'
                              : evt.review_status === 'confirmed'
                                ? 'ok'
                                : 'alert'
                          }
                        >
                          {evt.review_status}
                        </StatusBadge>
                      </div>
                      <div className="mt-1 text-[11px] text-[#475569]">
                        Session #{evt.session_id} · {(evt.confidence * 100).toFixed(1)}% ·{' '}
                        {new Date(evt.created_at).toLocaleString()}
                      </div>
                    </div>
                  </li>
                );
              })}
            </ul>
          )}
        </Panel>
      </div>

      <Panel
        title="Monitoring Session History"
        subtitle="Audit log distinguishing Demo Video streams from Live Camera sessions"
        actions={
          <span className="text-xs text-[#475569] tabular-nums">
            Showing {sessions.length} latest sessions
          </span>
        }
      >
        {sessions.length === 0 ? (
          <p className="py-3 text-xs text-[#475569]">
            No persisted monitoring sessions recorded yet. Start a Demo Video stream or Live Camera feed to record session telemetry.
          </p>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs tabular-nums">
              <thead>
                <tr className="border-b border-[#E5E7EB] text-[#475569]">
                  <th className="py-2 pr-3 font-medium">Session</th>
                  <th className="py-2 pr-3 font-medium">Source Type</th>
                  <th className="py-2 pr-3 font-medium">Status</th>
                  <th className="py-2 pr-3 font-medium">Frames</th>
                  <th className="py-2 pr-3 font-medium">Workers</th>
                  <th className="py-2 pr-3 font-medium">Alerts</th>
                  <th className="py-2 pr-3 font-medium">Model</th>
                  <th className="py-2 font-medium">Started</th>
                </tr>
              </thead>
              <tbody>
                {sessions.map((s) => (
                  <tr key={s.id} className="border-b border-[#F3F4F6]">
                    <td className="py-2 pr-3 font-mono text-[#0F172A]">
                      #{s.id} · {s.stream_id}
                    </td>
                    <td className="py-2 pr-3">
                      <StatusBadge tone={s.session_type === 'demo_video' ? 'info' : 'neutral'}>
                        {s.session_type === 'demo_video' ? (
                          <span className="inline-flex items-center gap-1">
                            <Film className="h-3 w-3" /> Demo Video
                          </span>
                        ) : (
                          <span className="inline-flex items-center gap-1">
                            <Camera className="h-3 w-3" /> Live Camera
                          </span>
                        )}
                      </StatusBadge>
                    </td>
                    <td className="py-2 pr-3">
                      <StatusBadge
                        tone={
                          s.status === 'active'
                            ? 'ok'
                            : s.status === 'paused'
                              ? 'warn'
                              : 'neutral'
                        }
                      >
                        {s.status}
                      </StatusBadge>
                    </td>
                    <td className="py-2 pr-3">{s.frames_processed}</td>
                    <td className="py-2 pr-3">{s.workers_observed}</td>
                    <td className="py-2 pr-3 font-semibold">{s.violations_count}</td>
                    <td className="py-2 pr-3 font-mono text-[#475569]">{s.model_version}</td>
                    <td className="py-2 text-[#475569]">
                      {new Date(s.started_at).toLocaleString()}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </Panel>

      <Panel
        title="Session Request Activity"
        subtitle="Latest real FastAPI inference responses in current browser tab"
        actions={
          <span className="inline-flex items-center gap-1 text-xs text-[#475569] tabular-nums">
            <Activity className="h-3.5 w-3.5" />
            {stats.totalRequests} requests ({stats.errorCount} errors)
          </span>
        }
      >
        {recentRecords.length === 0 ? (
          <p className="py-3 text-xs text-[#475569]">
            No inference requests executed in this tab yet. Upload an image in Image Analysis or start Demo Video monitoring to observe live request telemetry.
          </p>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs tabular-nums">
              <thead>
                <tr className="border-b border-[#E5E7EB] text-[#475569]">
                  <th className="py-2 pr-3 font-medium">Time</th>
                  <th className="py-2 pr-3 font-medium">Endpoint</th>
                  <th className="py-2 pr-3 font-medium">Status</th>
                  <th className="py-2 pr-3 font-medium">Detections</th>
                  <th className="py-2 pr-3 font-medium">Server Infer</th>
                  <th className="py-2 font-medium">Client E2E</th>
                </tr>
              </thead>
              <tbody>
                {[...recentRecords]
                  .reverse()
                  .slice(0, 6)
                  .map((r) => (
                    <tr key={r.id} className="border-b border-[#F3F4F6]">
                      <td className="py-2 pr-3 font-mono text-[#475569]">
                        {r.timestampIso.slice(11, 19)}
                      </td>
                      <td className="py-2 pr-3 font-mono text-[#0F172A]">
                        {r.endpoint}
                      </td>
                      <td className="py-2 pr-3">
                        <StatusBadge tone={r.ok ? 'ok' : 'alert'}>
                          {r.statusCode}
                        </StatusBadge>
                      </td>
                      <td className="py-2 pr-3">{r.detectionCount}</td>
                      <td className="py-2 pr-3">{r.serverInferenceMs.toFixed(1)} ms</td>
                      <td className="py-2">{r.clientE2EMs.toFixed(1)} ms</td>
                    </tr>
                  ))}
              </tbody>
            </table>
          </div>
        )}
      </Panel>
    </div>
  );
}
