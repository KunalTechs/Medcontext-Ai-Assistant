import React, { useEffect, useState } from "react";
import { Upload, X } from "lucide-react";
import { pollCaseUntilReady, uploadCase } from "../../api/cases";
import type { BodyPart, Patient } from "../../types/clinical";

const DEFAULT_BODY_PART: BodyPart = "chest";

interface CaseUploadModalProps {
  open: boolean;
  patients: Patient[];
  defaultPatientId?: string;
  onClose: () => void;
  onCompleted: (caseId: string) => void;
}

export function CaseUploadModal({
  open,
  patients,
  defaultPatientId,
  onClose,
  onCompleted,
}: CaseUploadModalProps) {
  const [patientId, setPatientId] = useState(defaultPatientId || patients[0]?.id || "");
  const [notes, setNotes] = useState("");
  const bodyPart: BodyPart = DEFAULT_BODY_PART;
  const [xrayFile, setXrayFile] = useState<File | null>(null);
  const [labPdf, setLabPdf] = useState<File | null>(null);
  const [statusMsg, setStatusMsg] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    if (open) {
      setPatientId(defaultPatientId || patients[0]?.id || "");
    }
  }, [open, defaultPatientId, patients]);

  if (!open) return null;

  const selectedPatientId = patientId || patients[0]?.id || "";

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!selectedPatientId) {
      setError("Please select or create a patient first.");
      return;
    }
    setError(null);
    setBusy(true);
    setStatusMsg("Uploading visit artifacts...");

    try {
      const queued = await uploadCase({
        patientId: selectedPatientId,
        clinicalNotes: notes,
        bodyPart,
        xrayFile,
        labPdf,
        sync: false,
      });
      setStatusMsg("Running Lab OCR, X-Ray Grad-CAM & Longitudinal Diff...");
      const finished = await pollCaseUntilReady(queued.id);
      if (finished.status === "FAILED") {
        setError(finished.error_message || "Case processing failed.");
        setBusy(false);
        return;
      }
      onCompleted(finished.id);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Upload failed.");
    } finally {
      setBusy(false);
      setStatusMsg(null);
    }
  };

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/50 p-4">
      <div className="w-full max-w-lg rounded-2xl bg-white p-6 shadow-xl">
        <div className="mb-4 flex items-center justify-between">
          <h2 className="text-base font-semibold text-slate-900">
            New Multimodal Case Analysis
          </h2>
          <button
            type="button"
            onClick={onClose}
            className="rounded p-1 text-slate-500 hover:bg-slate-100"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <form onSubmit={handleSubmit} className="space-y-4 text-xs">
          <div>
            <label className="mb-1 block font-medium text-slate-700">Patient</label>
            <select
              value={selectedPatientId}
              onChange={(e) => setPatientId(e.target.value)}
              className="w-full rounded-lg border border-slate-300 px-3 py-2 focus:border-sky-600 focus:outline-none"
              required
            >
              {patients.map((p) => (
                <option key={p.id} value={p.id}>
                  {p.full_name} {p.mrn ? `(${p.mrn})` : ""}
                </option>
              ))}
            </select>
          </div>

          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
            <div>
              <label className="mb-1 block font-medium text-slate-700">
                Lab Report PDF / Scan
              </label>
              <input
                type="file"
                accept=".pdf,.png,.jpg,.jpeg"
                onChange={(e) => setLabPdf(e.target.files?.[0] || null)}
                className="w-full rounded-lg border border-slate-300 p-1.5 text-xs"
              />
            </div>

            <div>
              <label className="mb-1 block font-medium text-slate-700">
                Chest X-Ray (PNG/JPG/DICOM)
              </label>
              <input
                type="file"
                accept=".png,.jpg,.jpeg,.dcm,.dicom"
                onChange={(e) => setXrayFile(e.target.files?.[0] || null)}
                className="w-full rounded-lg border border-slate-300 p-1.5 text-xs"
              />
              <p className="mt-1 text-[10px] text-slate-500">
                Routed through DenseNet121 (320px, 14 NIH labels) + Gated Fusion.
              </p>
            </div>
          </div>

          <div>
            <label className="mb-1 block font-medium text-slate-700">
              OPD Clinical Notes & Symptoms
            </label>
            <textarea
              rows={3}
              value={notes}
              onChange={(e) => setNotes(e.target.value)}
              placeholder="e.g., Cough and exertional dyspnea x 4 days; denies fever or chest pain."
              className="w-full rounded-lg border border-slate-300 px-3 py-2 focus:border-sky-600 focus:outline-none"
            />
          </div>

          <p className="text-[11px] text-slate-500">
            Missing modalities are handled gracefully via Gated Fusion masks ([m_v, m_l, m_t]).
          </p>

          {error && (
            <div className="rounded-lg bg-rose-50 px-3 py-2 text-rose-700">{error}</div>
          )}
          {statusMsg && (
            <div className="rounded-lg bg-sky-50 px-3 py-2 text-sky-800">{statusMsg}</div>
          )}

          <div className="flex justify-end gap-2 pt-2">
            <button
              type="button"
              onClick={onClose}
              className="rounded-lg border border-slate-300 px-4 py-2 font-medium text-slate-700 hover:bg-slate-50"
            >
              Cancel
            </button>
            <button
              type="submit"
              disabled={busy}
              className="inline-flex items-center gap-1.5 rounded-lg bg-sky-700 px-4 py-2 font-semibold text-white hover:bg-sky-800 disabled:opacity-50"
            >
              <Upload className="h-3.5 w-3.5" />
              {busy ? "Analyzing..." : "Run Analysis"}
            </button>
          </div>
        </form>
      </div>
    </div>
  );
}
