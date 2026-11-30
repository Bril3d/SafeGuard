import { Camera, Film } from 'lucide-react';
import { useEffect, useState } from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import {
  fetchDashboardSummary,
  fetchMonitoringSessions,
} from '../../services/api';
import type {
  DashboardSummaryResponse,
  MonitoringSessionSchema,
} from '../../types/api';
import type { RequestTelemetryRecord, SessionStats } from '../../types/monitoring';
import { MetricTile, Panel, StatusBadge } from '../ui/Primitives';

interface AnalyticsPageProps {
  records: RequestTelemetryRecord[];
  stats: SessionStats;
}

export function AnalyticsPage({ records, stats }: AnalyticsPageProps) {
  const [dbSummary, setDbSummary] = useState<DashboardSummaryResponse | null>(null);
  const [sessions, setSessions] = useState<MonitoringSessionSchema[]>([]);
  const [dbError, setDbError] = useState<string | null>(null);

  useEffect(() => {
    const controller = new AbortController();
    Promise.all([
      fetchDashboardSummary(controller.signal),
      fetchMonitoringSessions({ limit: 25, signal: controller.signal }),
    ])
      .then(([summaryRes, sessionsRes]) => {
        if (controller.signal.aborted) return;
        setDbSummary(summaryRes);
        setSessions(sessionsRes.items);
        setDbError(null);
      })
      .catch((err) => {
        if (controller.signal.aborted) return;
        setDbError(err instanceof Error ? err.message : 'Unable to load persisted analytics.');
      });
    return () => controller.abort();
  }, []);

  const classChartData = [
    { name: 'Person', count: stats.totalPersonsDetected },
    { name: 'Helmet', count: stats.ppeCounts.helmet },
    { name: 'Safety vest', count: stats.ppeCounts.vest },
    { name: 'Gloves', count: stats.ppeCounts.gloves },
    { name: 'No helmet', count: stats.missingPpePredictions },
  ];

  const dbReviewChartData = dbSummary
    ? [
        { status: 'Pending', count: dbSummary.pending_alerts },
        { status: 'Confirmed', count: dbSummary.confirmed_alerts },
        { status: 'Dismissed', count: dbSummary.dismissed_alerts },
      ]
    : [];

  const latencySeries = records
    .filter((r) => r.ok)
    .slice(-30)
    .map((r, idx) => ({
      req: `#${idx + 1}`,
      serverInferMs: r.serverInferenceMs,
      clientE2EMs: r.clientE2EMs,
    }));

  const demoSessionsCount = sessions.filter((s) => s.session_type === 'demo_video').length;
  const webcamSessionsCount = sessions.filter((s) => s.session_type === 'webcam').length;

  return (
    <div className="space-y-4">
      <div>
        <h1 className="text-xl font-semibold tracking-tight text-[#0F172A]">
          Operational & Session Analytics
        </h1>
        <p className="mt-0.5 text-sm text-[#475569]">
          PostgreSQL-persisted compliance review distributions, session history, and real FastAPI latency telemetry.
        </p>
      </div>

      {dbError ? (
        <div className="rounded border border-amber-300 bg-amber-50 px-3 py-2 text-xs text-amber-900">
          Database analytics warning: {dbError}
        </div>
      ) : null}

      <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 xl:grid-cols-4">
        <MetricTile
          label="Persisted Sessions (DB)"
          value={dbSummary?.total_sessions ?? 0}
          detail={`Demo Video: ${demoSessionsCount} · Live Camera: ${webcamSessionsCount}`}
          tone="info"
        />
        <MetricTile
          label="Persisted Alerts (DB)"
          value={dbSummary?.total_alerts ?? 0}
          detail={`Confirmed ${dbSummary?.confirmed_alerts ?? 0} · Dismissed ${dbSummary?.dismissed_alerts ?? 0}`}
          tone={(dbSummary?.pending_alerts ?? 0) > 0 ? 'alert' : 'ok'}
        />
        <MetricTile
          label="Frames Processed (DB)"
          value={dbSummary?.total_frames_processed ?? 0}
          detail={`Workers observed: ${dbSummary?.total_workers_observed ?? 0}`}
        />
        <MetricTile
          label="Current Tab Requests"
          value={stats.successfulRequests}
          detail={`${stats.errorCount} failed calls`}
        />
      </div>

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        <Panel
          title="Persisted Alerts by Review Status (PostgreSQL)"
          subtitle="Auditable breakdown of operator confirmations and false-alarm dismissals"
        >
          {!dbSummary || dbSummary.total_alerts === 0 ? (
            <p className="py-12 text-center text-xs text-[#64748B]">
              No persisted compliance alerts recorded in PostgreSQL yet.
            </p>
          ) : (
            <div className="h-72 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart
                  data={dbReviewChartData}
                  margin={{ top: 8, right: 16, left: 0, bottom: 4 }}
                >
                  <CartesianGrid strokeDasharray="3 3" stroke="#E5E7EB" />
                  <XAxis dataKey="status" tick={{ fontSize: 12, fill: '#475569' }} />
                  <YAxis allowDecimals={false} tick={{ fontSize: 12, fill: '#475569' }} />
                  <Tooltip />
                  <Bar
                    dataKey="count"
                    name="Events"
                    fill="#B91C1C"
                    radius={[3, 3, 0, 0]}
                    isAnimationActive={false}
                  />
                </BarChart>
              </ResponsiveContainer>
            </div>
          )}
        </Panel>

        <Panel
          title="Observed Detections by Class (Active Session)"
          subtitle="Cumulative counts across uploaded images, examples, and active streams"
        >
          {stats.successfulRequests === 0 ? (
            <p className="py-12 text-center text-xs text-[#64748B]">
              No successful detections recorded in this browser session yet.
            </p>
          ) : (
            <div className="h-72 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={classChartData} margin={{ top: 8, right: 16, left: 0, bottom: 4 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#E5E7EB" />
                  <XAxis dataKey="name" tick={{ fontSize: 12, fill: '#475569' }} />
                  <YAxis allowDecimals={false} tick={{ fontSize: 12, fill: '#475569' }} />
                  <Tooltip />
                  <Bar
                    dataKey="count"
                    name="Detections"
                    fill="#0F172A"
                    radius={[3, 3, 0, 0]}
                    isAnimationActive={false}
                  />
                </BarChart>
              </ResponsiveContainer>
            </div>
          )}
        </Panel>
      </div>

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        <Panel
          title="Server Inference vs. Client E2E Latency"
          subtitle="Last 30 successful inference requests (ms)"
        >
          {latencySeries.length === 0 ? (
            <p className="py-12 text-center text-xs text-[#64748B]">
              Execute one or more inference calls to inspect real response-time telemetry.
            </p>
          ) : (
            <div className="h-72 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={latencySeries} margin={{ top: 8, right: 16, left: 0, bottom: 4 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#E5E7EB" />
                  <XAxis dataKey="req" tick={{ fontSize: 11, fill: '#475569' }} />
                  <YAxis tick={{ fontSize: 12, fill: '#475569' }} />
                  <Tooltip />
                  <Legend wrapperStyle={{ fontSize: 12 }} />
                  <Line
                    type="monotone"
                    dataKey="serverInferMs"
                    name="Server Inference (ms)"
                    stroke="#15803D"
                    strokeWidth={2}
                    dot={false}
                    isAnimationActive={false}
                  />
                  <Line
                    type="monotone"
                    dataKey="clientE2EMs"
                    name="Client E2E (ms)"
                    stroke="#0369A1"
                    strokeWidth={2}
                    dot={false}
                    isAnimationActive={false}
                  />
                </LineChart>
              </ResponsiveContainer>
            </div>
          )}
        </Panel>

        <Panel
          title="Persisted Sessions Breakdown"
          subtitle="Recent monitoring runs separated by Demo Video vs Live Camera"
        >
          {sessions.length === 0 ? (
            <p className="py-12 text-center text-xs text-[#64748B]">
              No monitoring sessions stored in PostgreSQL yet.
            </p>
          ) : (
            <div className="max-h-72 overflow-y-auto">
              <table className="w-full text-left text-xs tabular-nums">
                <thead>
                  <tr className="border-b border-[#E5E7EB] text-[#475569]">
                    <th className="py-2 pr-2 font-medium">ID</th>
                    <th className="py-2 pr-2 font-medium">Type</th>
                    <th className="py-2 pr-2 font-medium">Status</th>
                    <th className="py-2 pr-2 font-medium">Frames</th>
                    <th className="py-2 font-medium">Alerts</th>
                  </tr>
                </thead>
                <tbody>
                  {sessions.map((s) => (
                    <tr key={s.id} className="border-b border-[#F3F4F6]">
                      <td className="py-2 pr-2 font-mono text-[#0F172A]">#{s.id}</td>
                      <td className="py-2 pr-2">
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
                      <td className="py-2 pr-2">
                        <StatusBadge
                          tone={s.status === 'active' ? 'ok' : s.status === 'paused' ? 'warn' : 'neutral'}
                        >
                          {s.status}
                        </StatusBadge>
                      </td>
                      <td className="py-2 pr-2">{s.frames_processed}</td>
                      <td className="py-2 font-semibold">{s.violations_count}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </Panel>
      </div>
    </div>
  );
}
