import { useState } from "react";
import { Check, Edit3, Flag } from "lucide-react";
import type { AuditLogEntry } from "../../types/clinical";

interface ClinicianSignOffBarProps {
  auditLogs: AuditLogEntry[];
  onSignOff: (payload: {
    action: "APPROVED" | "EDITED" | "FLAGGED";
    clinician_notes?: string;
    edited_payload?: Record<string, unknown>;
  }) => Promise<void>;
}

export function ClinicianSignOffBar({ auditLogs, onSignOff }: ClinicianSignOffBarProps) {
  const [notes, setNotes] = useState("");
  const [submitting, setSubmitting] = useState(false);

  const handleAction = async (action: "APPROVED" | "EDITED" | "FLAGGED") => {
    setSubmitting(true);
    try {
      await onSignOff({
        action,
        clinician_notes: notes.trim() || undefined,
        edited_payload:
          action === "EDITED" && notes.trim() ? { clinician_override: notes.trim() } : undefined,
      });
      setNotes("");
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-2xs">
      <div className="flex flex-col gap-3 md:flex-row md:items-center md:justify-between">
        <div className="flex-1">
          <label
            htmlFor="signoff-notes"
            className="mb-1 block text-xs font-semibold text-slate-700"
          >
            Clinician Review & Sign-Off Note (Immutable Audit Ledger)
          </label>
          <input
            id="signoff-notes"
            type="text"
            value={notes}
            onChange={(e) => setNotes(e.target.value)}
            placeholder="Optional clinical remarks, override note, or follow-up order..."
            className="w-full rounded-lg border border-slate-300 px-3 py-1.5 text-xs focus:border-sky-600 focus:outline-none"
          />
        </div>

        <div className="flex flex-wrap items-center gap-2 pt-2 md:pt-5">
          <button
            type="button"
            disabled={submitting}
            onClick={() => handleAction("APPROVED")}
            className="inline-flex items-center gap-1.5 rounded-lg bg-emerald-600 px-3.5 py-2 text-xs font-semibold text-white hover:bg-emerald-700 disabled:opacity-50"
          >
            <Check className="h-3.5 w-3.5" />
            Approve
          </button>
          <button
            type="button"
            disabled={submitting}
            onClick={() => handleAction("EDITED")}
            className="inline-flex items-center gap-1.5 rounded-lg bg-sky-700 px-3.5 py-2 text-xs font-semibold text-white hover:bg-sky-800 disabled:opacity-50"
          >
            <Edit3 className="h-3.5 w-3.5" />
            Edit & Log
          </button>
          <button
            type="button"
            disabled={submitting}
            onClick={() => handleAction("FLAGGED")}
            className="inline-flex items-center gap-1.5 rounded-lg bg-rose-600 px-3.5 py-2 text-xs font-semibold text-white hover:bg-rose-700 disabled:opacity-50"
          >
            <Flag className="h-3.5 w-3.5" />
            Flag Discrepancy
          </button>
        </div>
      </div>

      {auditLogs.length > 0 && (
        <div className="mt-3 border-t border-slate-100 pt-2.5">
          <div className="mb-1 text-[11px] font-semibold text-slate-500">Audit Trail</div>
          <div className="flex flex-wrap gap-2">
            {auditLogs.map((log) => (
              <div
                key={log.id}
                className="rounded-md border border-slate-200 bg-slate-50 px-2.5 py-1 text-[11px] text-slate-700"
              >
                <span className="font-semibold">{log.action}</span> ·{" "}
                {new Date(log.created_at).toLocaleString()}
                {log.clinician_notes ? ` — "${log.clinician_notes}"` : ""}
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
