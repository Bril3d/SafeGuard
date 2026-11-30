import { Eye, RefreshCw } from 'lucide-react';
import { useCallback, useEffect, useState } from 'react';
import {
  fetchAlertDetail,
  fetchPersistentAlerts,
  resolveBackendAssetUrl,
} from '../../services/api';
import type { PersistentAlertSchema, PersistentReviewStatus } from '../../types/api';
import { AlertDetailModal } from '../alerts/AlertDetailModal';
import { Panel, StatusBadge } from '../ui/Primitives';

interface AlertHistoryPageProps {
  onAlertsChanged?: () => void;
}

export function AlertHistoryPage({ onAlertsChanged }: AlertHistoryPageProps) {
  const [filter, setFilter] = useState<'all' | PersistentReviewStatus>('all');
  const [alerts, setAlerts] = useState<PersistentAlertSchema[]>([]);
  const [counts, setCounts] = useState<Record<string, number>>({
    pending: 0,
    confirmed: 0,
    dismissed: 0,
  });
  const [loading, setLoading] = useState(true);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [selectedAlert, setSelectedAlert] = useState<PersistentAlertSchema | null>(null);

  const loadAlerts = useCallback(async () => {
    setLoading(true);
    setErrorMsg(null);
    try {
      const res = await fetchPersistentAlerts({
        reviewStatus: filter === 'all' ? undefined : filter,
        limit: 150,
      });
      setAlerts(res.items);
      setCounts(res.counts_by_status);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Unable to load alert history.');
    } finally {
      setLoading(false);
    }
  }, [filter]);

  useEffect(() => {
    void loadAlerts();
  }, [loadAlerts]);

  const handleOpenAlert = async (alert: PersistentAlertSchema) => {
    setSelectedAlert(alert);
    try {
      const detail = await fetchAlertDetail(alert.event_uid);
      setSelectedAlert(detail);
    } catch {
      // Keep list record visible if detail fetch momentarily fails.
    }
  };

  const handleReviewed = (updated: PersistentAlertSchema) => {
    setSelectedAlert(updated);
    void loadAlerts();
    onAlertsChanged?.();
  };

  const totalAll =
    (counts.pending ?? 0) + (counts.confirmed ?? 0) + (counts.dismissed ?? 0);

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <h1 className="text-xl font-semibold tracking-tight text-[#0F172A]">
            Alert History & Human Review Queue
          </h1>
          <p className="mt-0.5 text-sm text-[#475569]">
            Database-persisted PPE events with evidence snapshots and auditable operator reviews. Dismissed alerts remain retained for auditability.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <div className="inline-flex rounded border border-[#D1D5DB] bg-white p-0.5 text-xs">
            {(
              [
                ['all', `All (${totalAll})`],
                ['pending', `Pending (${counts.pending ?? 0})`],
                ['confirmed', `Confirmed (${counts.confirmed ?? 0})`],
                ['dismissed', `Dismissed (${counts.dismissed ?? 0})`],
              ] as const
            ).map(([id, label]) => (
              <button
                key={id}
                type="button"
                onClick={() => setFilter(id)}
                className={`rounded px-2.5 py-1 font-medium ${
                  filter === id
                    ? 'bg-[#0F172A] text-white'
                    : 'text-[#475569] hover:text-[#0F172A]'
                }`}
              >
                {label}
              </button>
            ))}
          </div>
          <button
            type="button"
            onClick={() => void loadAlerts()}
            className="inline-flex items-center gap-1.5 rounded border border-[#D1D5DB] bg-white px-2.5 py-1.5 text-xs font-medium text-[#0F172A] hover:bg-slate-50"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${loading ? 'animate-spin' : ''}`} />
            Refresh
          </button>
        </div>
      </div>

      {errorMsg ? (
        <div className="rounded border border-red-300 bg-red-50 p-3 text-xs text-red-900">
          {errorMsg}
        </div>
      ) : null}

      <Panel title={`Persisted Compliance Events (${alerts.length})`}>
        {loading && alerts.length === 0 ? (
          <p className="py-6 text-xs text-[#64748B]">Loading persisted alerts...</p>
        ) : alerts.length === 0 ? (
          <p className="py-6 text-xs text-[#64748B]">
            No potential alerts match this filter yet. Events triggered by confirmed <code>no_helmet</code> detections during Live Monitoring or Demo Video playback appear here automatically and persist across restarts.
          </p>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs tabular-nums">
              <thead>
                <tr className="border-b border-[#E5E7EB] text-[#475569]">
                  <th className="py-2 pr-3 font-medium">Evidence</th>
                  <th className="py-2 pr-3 font-medium">Violation / Track</th>
                  <th className="py-2 pr-3 font-medium">Confidence</th>
                  <th className="py-2 pr-3 font-medium">Date & Time</th>
                  <th className="py-2 pr-3 font-medium">Monitoring Session</th>
                  <th className="py-2 pr-3 font-medium">Status</th>
                  <th className="py-2 font-medium">Inspect & Review</th>
                </tr>
              </thead>
              <tbody>
                {alerts.map((evt) => {
                  const thumbUrl = resolveBackendAssetUrl(
                    evt.evidence_frame_url ?? evt.original_frame_url,
                  );
                  return (
                    <tr key={evt.event_uid} className="border-b border-[#F3F4F6]">
                      <td className="py-2 pr-3">
                        {thumbUrl ? (
                          <button
                            type="button"
                            onClick={() => void handleOpenAlert(evt)}
                            className="block h-12 w-20 overflow-hidden rounded border border-[#CBD5E1] bg-slate-900"
                          >
                            <img
                              src={thumbUrl}
                              alt={`Evidence thumbnail ${evt.event_uid}`}
                              className="h-full w-full object-cover"
                            />
                          </button>
                        ) : (
                          <span className="inline-block rounded border border-dashed border-[#CBD5E1] px-2 py-2 text-[11px] text-[#64748B]">
                            No img
                          </span>
                        )}
                      </td>
                      <td className="py-2 pr-3">
                        <div className="font-semibold text-[#0F172A]">
                          {evt.violation_type}
                        </div>
                        <div className="font-mono text-[11px] text-[#475569]">
                          Track #{evt.track_id} · {evt.event_uid}
                        </div>
                      </td>
                      <td className="py-2 pr-3 font-mono font-medium">
                        {(evt.confidence * 100).toFixed(1)}%
                      </td>
                      <td className="py-2 pr-3 text-[#475569]">
                        <div>{new Date(evt.created_at).toLocaleString()}</div>
                        {evt.video_timestamp !== null ? (
                          <div className="font-mono text-[11px]">
                            video {evt.video_timestamp.toFixed(1)}s (f{evt.frame_index})
                          </div>
                        ) : null}
                      </td>
                      <td className="py-2 pr-3">
                        <div className="font-mono text-[11px] text-[#0F172A]">
                          {evt.stream_id ?? `session-${evt.session_id}`}
                        </div>
                        <div className="text-[11px] text-[#475569]">
                          {evt.session_type === 'demo_video' ? 'Demo Video' : 'Live Camera'}
                        </div>
                      </td>
                      <td className="py-2 pr-3">
                        <StatusBadge
                          tone={
                            evt.review_status === 'pending'
                              ? 'alert'
                              : evt.review_status === 'confirmed'
                                ? 'ok'
                                : 'neutral'
                          }
                        >
                          {evt.review_status}
                        </StatusBadge>
                      </td>
                      <td className="py-2">
                        <button
                          type="button"
                          onClick={() => void handleOpenAlert(evt)}
                          className="inline-flex items-center gap-1 rounded border border-[#0F172A] bg-white px-2.5 py-1 font-medium text-[#0F172A] hover:bg-slate-100"
                        >
                          <Eye className="h-3.5 w-3.5" />
                          Inspect & Review
                        </button>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </Panel>

      {selectedAlert ? (
        <AlertDetailModal
          alert={selectedAlert}
          onClose={() => setSelectedAlert(null)}
          onReviewed={handleReviewed}
        />
      ) : null}
    </div>
  );
}
