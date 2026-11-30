import { CheckCircle2, Film, Layers, ShieldAlert, X, XCircle } from 'lucide-react';
import { useState } from 'react';
import { resolveBackendAssetUrl, submitAlertReview } from '../../services/api';
import type { AlertReviewAction, PersistentAlertSchema } from '../../types/api';
import { StatusBadge } from '../ui/Primitives';

interface AlertDetailModalProps {
  alert: PersistentAlertSchema;
  onClose: () => void;
  onReviewed: (updated: PersistentAlertSchema) => void;
}

const DISMISSAL_REASONS = [
  { value: 'occlusion', label: 'Worker head occluded / obstructed' },
  { value: 'hood_or_cap_misclassification', label: 'PPE or cap misclassified' },
  { value: 'low_light_shadow', label: 'Shadow or motion blur artifact' },
  { value: 'distant_person_low_resolution', label: 'Insufficient resolution / scale' },
  { value: 'other', label: 'Other (specify in notes)' },
];

export function AlertDetailModal({
  alert,
  onClose,
  onReviewed,
}: AlertDetailModalProps) {
  const [frameTab, setFrameTab] = useState<'annotated' | 'original' | 'clip'>(
    alert.evidence_frame_url ? 'annotated' : 'original',
  );
  const [reviewerId, setReviewerId] = useState('safety-operator');
  const [notes, setNotes] = useState('');
  const [dismissalReason, setDismissalReason] = useState('occlusion');
  const [submitting, setSubmitting] = useState<AlertReviewAction | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const annotatedSrc = resolveBackendAssetUrl(alert.evidence_frame_url);
  const originalSrc = resolveBackendAssetUrl(alert.original_frame_url);
  const clipSrc = resolveBackendAssetUrl(alert.video_clip_url);

  const handleAction = async (action: AlertReviewAction) => {
    setSubmitting(action);
    setErrorMsg(null);
    try {
      const res = await submitAlertReview(alert.event_uid, {
        review_action: action,
        reviewer_id: reviewerId.trim() || 'safety-operator',
        notes: notes.trim() || null,
        dismissal_reason: action === 'mark_false_alarm' ? dismissalReason : null,
      });
      onReviewed(res.event);
      setNotes('');
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Failed to save review.');
    } finally {
      setSubmitting(null);
    }
  };

  const tone =
    alert.review_status === 'confirmed'
      ? 'ok'
      : alert.review_status === 'dismissed'
        ? 'neutral'
        : 'alert';

  const metaMessage =
    typeof alert.detection_metadata?.message === 'string'
      ? alert.detection_metadata.message
      : null;
  const confirmedFrames =
    typeof alert.detection_metadata?.confirmed_frames === 'number'
      ? alert.detection_metadata.confirmed_frames
      : null;
  const evidenceBbox = Array.isArray(alert.detection_metadata?.evidence_bbox_xyxy)
    ? (alert.detection_metadata.evidence_bbox_xyxy as number[])
    : null;

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/70 p-4"
      role="dialog"
      aria-modal="true"
      aria-label={`Alert detail ${alert.event_uid}`}
    >
      <div className="flex max-h-[92vh] w-full max-w-5xl flex-col overflow-hidden rounded-md border border-[#CBD5E1] bg-white shadow-xl">
        <div className="flex items-center justify-between border-b border-[#E5E7EB] bg-[#F8FAFC] px-5 py-3">
          <div className="flex flex-wrap items-center gap-2">
            <ShieldAlert className="h-4 w-4 text-red-700" />
            <span className="font-mono text-sm font-semibold text-[#0F172A]">
              {alert.event_uid}
            </span>
            <StatusBadge tone={tone}>{alert.review_status}</StatusBadge>
            <StatusBadge tone="neutral">
              {alert.session_type === 'demo_video' ? 'Demo Video' : 'Live Camera'} ·{' '}
              {alert.stream_id ?? `#${alert.session_id}`}
            </StatusBadge>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close alert detail"
            className="rounded border border-[#D1D5DB] bg-white p-1 text-[#475569] hover:bg-slate-100 hover:text-[#0F172A]"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="grid flex-1 grid-cols-1 gap-5 overflow-y-auto p-5 lg:grid-cols-12">
          <div className="space-y-3 lg:col-span-7">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="inline-flex rounded border border-[#D1D5DB] bg-[#F8FAFC] p-0.5 text-xs">
                <button
                  type="button"
                  onClick={() => setFrameTab('annotated')}
                  className={`inline-flex items-center gap-1 rounded px-2.5 py-1 font-medium ${
                    frameTab === 'annotated'
                      ? 'bg-[#0F172A] text-white'
                      : 'text-[#475569] hover:text-[#0F172A]'
                  }`}
                >
                  <Layers className="h-3.5 w-3.5" />
                  Annotated Frame
                </button>
                <button
                  type="button"
                  onClick={() => setFrameTab('original')}
                  className={`inline-flex items-center gap-1 rounded px-2.5 py-1 font-medium ${
                    frameTab === 'original'
                      ? 'bg-[#0F172A] text-white'
                      : 'text-[#475569] hover:text-[#0F172A]'
                  }`}
                >
                  Original Frame
                </button>
                {clipSrc ? (
                  <button
                    type="button"
                    onClick={() => setFrameTab('clip')}
                    className={`inline-flex items-center gap-1 rounded px-2.5 py-1 font-medium ${
                      frameTab === 'clip'
                        ? 'bg-[#0F172A] text-white'
                        : 'text-[#475569] hover:text-[#0F172A]'
                    }`}
                  >
                    <Film className="h-3.5 w-3.5" />
                    Video Clip
                  </button>
                ) : null}
              </div>

              <span className="font-mono text-[11px] text-[#475569]">
                Model: {alert.model_version}
              </span>
            </div>

            <div className="overflow-hidden rounded border border-[#D1D5DB] bg-[#0F172A]">
              {frameTab === 'clip' && clipSrc ? (
                <video
                  src={clipSrc}
                  controls
                  className="block max-h-[430px] w-full object-contain"
                />
              ) : frameTab === 'original' ? (
                originalSrc ? (
                  <img
                    src={originalSrc}
                    alt={`Original frame for ${alert.event_uid}`}
                    className="block max-h-[430px] w-full object-contain"
                  />
                ) : (
                  <p className="py-16 text-center text-xs text-slate-400">
                    Original raw frame was not stored for this event.
                  </p>
                )
              ) : annotatedSrc ? (
                <img
                  src={annotatedSrc}
                  alt={`Annotated evidence frame for ${alert.event_uid}`}
                  className="block max-h-[430px] w-full object-contain"
                />
              ) : (
                <p className="py-16 text-center text-xs text-slate-400">
                  Annotated evidence image unavailable on disk.
                </p>
              )}
            </div>

            {metaMessage ? (
              <div className="rounded border border-amber-300 bg-amber-50 px-3 py-2 text-xs text-amber-950">
                {metaMessage}
              </div>
            ) : null}
          </div>

          <div className="space-y-4 lg:col-span-5">
            <div className="grid grid-cols-2 gap-2 text-xs tabular-nums">
              <div className="rounded border border-[#E5E7EB] bg-[#F9FAFB] p-2.5">
                <div className="text-[#475569]">Violation Type</div>
                <div className="mt-0.5 font-semibold text-[#0F172A]">
                  {alert.violation_type}
                </div>
              </div>
              <div className="rounded border border-[#E5E7EB] bg-[#F9FAFB] p-2.5">
                <div className="text-[#475569]">Anonymous Track</div>
                <div className="mt-0.5 font-mono font-semibold text-[#0F172A]">
                  #{alert.track_id}
                </div>
              </div>
              <div className="rounded border border-[#E5E7EB] bg-[#F9FAFB] p-2.5">
                <div className="text-[#475569]">Confidence</div>
                <div className="mt-0.5 font-mono font-semibold text-[#0F172A]">
                  {(alert.confidence * 100).toFixed(1)}%
                </div>
              </div>
              <div className="rounded border border-[#E5E7EB] bg-[#F9FAFB] p-2.5">
                <div className="text-[#475569]">Video / Frame Time</div>
                <div className="mt-0.5 font-mono font-semibold text-[#0F172A]">
                  {alert.video_timestamp !== null
                    ? `${alert.video_timestamp.toFixed(2)}s`
                    : `${alert.event_timestamp.toFixed(1)}s`}{' '}
                  (f{alert.frame_index})
                </div>
              </div>
              <div className="col-span-2 rounded border border-[#E5E7EB] bg-[#F9FAFB] p-2.5">
                <div className="text-[#475569]">Detection Metadata</div>
                <div className="mt-1 space-y-0.5 font-mono text-[11px] text-[#0F172A]">
                  <div>Person bbox: [{alert.bbox_xyxy.map((v) => Math.round(v)).join(', ')}]</div>
                  {evidenceBbox ? (
                    <div>
                      Evidence bbox: [{evidenceBbox.map((v) => Math.round(v)).join(', ')}]
                    </div>
                  ) : null}
                  {confirmedFrames !== null ? (
                    <div>Confirmed streak: {confirmedFrames} consecutive frames</div>
                  ) : null}
                </div>
              </div>
            </div>

            <div className="space-y-2.5 rounded border border-[#D1D5DB] bg-[#F8FAFC] p-3 text-xs">
              <div className="font-semibold text-[#0F172A]">
                Human Operator Decision
              </div>
              <div>
                <label className="block text-[11px] font-medium text-[#475569]" htmlFor="reviewer-id">
                  Reviewer ID
                </label>
                <input
                  id="reviewer-id"
                  type="text"
                  value={reviewerId}
                  onChange={(e) => setReviewerId(e.target.value)}
                  className="mt-1 w-full rounded border border-[#CBD5E1] bg-white px-2.5 py-1.5 text-xs text-[#0F172A]"
                />
              </div>
              <div>
                <label className="block text-[11px] font-medium text-[#475569]" htmlFor="dismissal-reason">
                  Dismissal Reason (if marking false alarm)
                </label>
                <select
                  id="dismissal-reason"
                  value={dismissalReason}
                  onChange={(e) => setDismissalReason(e.target.value)}
                  className="mt-1 w-full rounded border border-[#CBD5E1] bg-white px-2.5 py-1.5 text-xs text-[#0F172A]"
                >
                  {DISMISSAL_REASONS.map((r) => (
                    <option key={r.value} value={r.value}>
                      {r.label}
                    </option>
                  ))}
                </select>
              </div>
              <div>
                <label className="block text-[11px] font-medium text-[#475569]" htmlFor="review-notes">
                  Reviewer Notes
                </label>
                <textarea
                  id="review-notes"
                  rows={2}
                  value={notes}
                  onChange={(e) => setNotes(e.target.value)}
                  placeholder="Optional observation for audit log..."
                  className="mt-1 w-full rounded border border-[#CBD5E1] bg-white px-2.5 py-1.5 text-xs text-[#0F172A]"
                />
              </div>

              {errorMsg ? (
                <p className="text-xs font-medium text-red-700">{errorMsg}</p>
              ) : null}

              <div className="flex flex-wrap gap-2 pt-1">
                <button
                  type="button"
                  disabled={submitting !== null}
                  onClick={() => void handleAction('confirm_violation')}
                  className="inline-flex flex-1 items-center justify-center gap-1.5 rounded border border-emerald-800 bg-emerald-700 px-3 py-1.5 font-medium text-white hover:bg-emerald-800 disabled:opacity-50"
                >
                  <CheckCircle2 className="h-3.5 w-3.5" />
                  {submitting === 'confirm_violation' ? 'Saving...' : 'Confirm violation'}
                </button>
                <button
                  type="button"
                  disabled={submitting !== null}
                  onClick={() => void handleAction('mark_false_alarm')}
                  className="inline-flex flex-1 items-center justify-center gap-1.5 rounded border border-slate-300 bg-white px-3 py-1.5 font-medium text-[#0F172A] hover:bg-slate-100 disabled:opacity-50"
                >
                  <XCircle className="h-3.5 w-3.5" />
                  {submitting === 'mark_false_alarm' ? 'Saving...' : 'Mark false alarm'}
                </button>
              </div>
            </div>

            <div className="space-y-2 text-xs">
              <div className="font-semibold text-[#0F172A]">
                Review Audit Log ({alert.reviews.length})
              </div>
              {alert.reviews.length === 0 ? (
                <p className="text-[#64748B]">No operator review recorded yet.</p>
              ) : (
                <ul className="max-h-36 space-y-1.5 overflow-y-auto">
                  {alert.reviews.map((rev) => (
                    <li
                      key={rev.id}
                      className="rounded border border-[#E5E7EB] bg-[#F9FAFB] p-2"
                    >
                      <div className="flex items-center justify-between font-medium text-[#0F172A]">
                        <span>
                          {rev.review_action === 'confirm_violation'
                            ? 'Confirmed violation'
                            : 'Marked false alarm'}
                        </span>
                        <span className="font-mono text-[11px] text-[#475569]">
                          {rev.reviewer_id} · {new Date(rev.reviewed_at).toLocaleString()}
                        </span>
                      </div>
                      {rev.dismissal_reason ? (
                        <div className="mt-0.5 text-[11px] text-[#475569]">
                          Reason: <code>{rev.dismissal_reason}</code>
                        </div>
                      ) : null}
                      {rev.notes ? (
                        <div className="mt-0.5 text-[11px] text-[#334155]">{rev.notes}</div>
                      ) : null}
                    </li>
                  ))}
                </ul>
              )}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
