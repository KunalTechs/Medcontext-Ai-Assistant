import { apiRequest } from "./client";
import type {
  AuditLogEntry,
  BodyPart,
  CaseDetailResponse,
  CaseStatusResponse,
  LabTrendSeriesResponse,
  SimulatorIngestRequest,
  SimulatorIngestResponse,
  SimulatorPreset,
} from "../types/clinical";

export async function listCases(patientId?: string): Promise<CaseStatusResponse[]> {
  const q = patientId ? `?patient_id=${encodeURIComponent(patientId)}` : "";
  return apiRequest<CaseStatusResponse[]>(`/api/v1/cases${q}`);
}

export async function uploadCase(payload: {
  patientId: string;
  clinicalNotes?: string;
  bodyPart?: BodyPart;
  xrayFile?: File | null;
  labPdf?: File | null;
  sync?: boolean;
}): Promise<CaseStatusResponse> {
  const form = new FormData();
  form.append("patient_id", payload.patientId);
  form.append("body_part", payload.bodyPart || "chest");
  form.append("sync", String(payload.sync ?? false));
  if (payload.clinicalNotes?.trim()) {
    form.append("clinical_notes", payload.clinicalNotes.trim());
  }
  if (payload.xrayFile) {
    form.append("xray_file", payload.xrayFile);
  }
  if (payload.labPdf) {
    form.append("lab_pdf", payload.labPdf);
  }
  return apiRequest<CaseStatusResponse>("/api/v1/cases", {
    method: "POST",
    body: form,
  });
}

export async function getCaseStatus(caseId: string): Promise<CaseStatusResponse> {
  return apiRequest<CaseStatusResponse>(`/api/v1/cases/${caseId}/status`);
}

export async function pollCaseUntilReady(
  caseId: string,
  intervalMs = 1500,
  maxAttempts = 40
): Promise<CaseStatusResponse> {
  for (let i = 0; i < maxAttempts; i++) {
    const status = await getCaseStatus(caseId);
    if (status.status !== "PROCESSING") {
      return status;
    }
    await new Promise((resolve) => setTimeout(resolve, intervalMs));
  }
  throw new Error("Case analysis timed out while polling.");
}

export async function getCaseDetail(caseId: string): Promise<CaseDetailResponse> {
  return apiRequest<CaseDetailResponse>(`/api/v1/cases/${caseId}`);
}

export async function getPatientLabTrends(patientId: string): Promise<LabTrendSeriesResponse> {
  return apiRequest<LabTrendSeriesResponse>(`/api/v1/cases/patients/${patientId}/trends`);
}

export async function submitCaseSignOff(
  caseId: string,
  payload: {
    action: "APPROVED" | "EDITED" | "FLAGGED";
    clinician_notes?: string;
    edited_payload?: Record<string, unknown>;
  }
): Promise<AuditLogEntry> {
  return apiRequest<AuditLogEntry>(`/api/v1/cases/${caseId}/signoff`, {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export async function listSimulatorPresets(): Promise<SimulatorPreset[]> {
  return apiRequest<SimulatorPreset[]>("/api/v1/simulator/presets");
}

export async function triggerSimulatorIngest(
  payload: SimulatorIngestRequest
): Promise<SimulatorIngestResponse> {
  return apiRequest<SimulatorIngestResponse>("/api/v1/simulator/ingest", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}
