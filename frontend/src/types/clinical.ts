/** TypeScript interfaces matching FastAPI Pydantic schemas 1-to-1. */

export type Sex = "male" | "female" | "unknown";
export type LabFlag = "NORMAL" | "LOW" | "HIGH" | "CRITICAL_LOW" | "CRITICAL_HIGH" | "UNKNOWN";
export type DiffColor = "red" | "amber" | "green" | "neutral";
export type DiffStatus =
  | "WORSENED"
  | "NEW_ABNORMAL"
  | "PERSISTENT_ABNORMAL"
  | "IMPROVED"
  | "RESOLVED"
  | "STABLE_NORMAL";

export interface DoctorProfile {
  id: string;
  email: string;
  full_name: string;
  specialty: string | null;
  hospital_name: string | null;
  role: string;
  account_tier: string;
  is_active: boolean;
  created_at: string;
}

export interface TokenResponse {
  access_token: string;
  token_type: string;
  doctor: DoctorProfile;
}

export interface Patient {
  id: string;
  doctor_id: string;
  mrn: string | null;
  full_name: string;
  age: number | null;
  sex: Sex;
  phone: string | null;
  clinical_summary_notes: string | null;
  created_at: string;
  updated_at: string;
}

export interface PatientCreate {
  full_name: string;
  mrn?: string;
  age?: number;
  sex: Sex;
  phone?: string;
  clinical_summary_notes?: string;
}

export interface CaseRunSummary {
  id: string;
  status: string;
  visit_date: string;
  has_vision: boolean;
  has_labs: boolean;
  has_notes: boolean;
  risk_score: number | null;
  diff_counts: Record<string, number> | null;
}

export interface PatientHistoryResponse {
  patient: Patient;
  visits: CaseRunSummary[];
}

export interface DiffItem {
  modality: "lab" | "imaging";
  key: string;
  display_name: string;
  color: DiffColor;
  status: DiffStatus;
  unit: string;
  prior_value: number | null;
  current_value: number;
  abs_delta: number | null;
  pct_delta: number | null;
  prior_flag: string | null;
  current_flag: string;
  summary: string;
  citation: string;
}

export interface LongitudinalDiffSummary {
  patient_id: string;
  prior_case_id: string | null;
  prior_visit_date: string | null;
  current_visit_date: string | null;
  has_prior_visit: boolean;
  red_items: DiffItem[];
  amber_items: DiffItem[];
  green_items: DiffItem[];
  stable_normal_items: DiffItem[];
  counts: {
    red: number;
    amber: number;
    green: number;
    stable_normal: number;
    total_evaluated: number;
  };
}

export interface LabObservationSnapshot {
  test_name: string;
  display_name: string;
  value: number;
  unit: string;
  ref_low: number | null;
  ref_high: number | null;
  flag: LabFlag | string;
  observed_date: string | null;
  source_page: number | null;
}

export interface RAGChunk {
  chunk_id: string;
  text: string;
  score: number;
  source_label: string;
  visit_date?: string | null;
  chunk_type?: string;
}

export type BodyPart = "chest";

export interface EvidenceBrief {
  body_part?: BodyPart | string;
  clinical_summary: string;
  key_changes: string[];
  recommended_followups: string[];
  citations: string[];
  synthesis_mode: "gemini" | "groq" | "jinja2_fallback";
  disclaimer: string;
  risk_tier?: "LOW" | "MODERATE" | "HIGH" | "CRITICAL";
  vision_gate?: number;
  text_gate?: number;
  modality_mask?: number[];
  fusion_model_mode?: string;
  fused_findings?: Record<string, number>;
  present_entities?: string[];
  negated_entities?: string[];
  patient_history_chunks?: RAGChunk[];
  guideline_chunks?: RAGChunk[];
  differential_hypotheses?: Array<{
    condition: string;
    confidence_band: string;
    supporting: string[];
    contradicting: string[];
  }>;
  branch_errors?: Record<string, string>;
}

export interface AuditLogEntry {
  id: string;
  case_run_id: string;
  doctor_id: string;
  action: "APPROVED" | "EDITED" | "FLAGGED";
  clinician_notes: string | null;
  edited_payload: Record<string, unknown> | null;
  created_at: string;
}

export interface CaseStatusResponse {
  id: string;
  patient_id: string;
  doctor_id: string;
  status: "PROCESSING" | "COMPLETED" | "PARTIAL_SUCCESS" | "FAILED" | string;
  visit_date: string;
  has_vision: boolean;
  has_labs: boolean;
  has_notes: boolean;
  risk_score: number | null;
  error_message: string | null;
  updated_at: string;
}

export interface CaseDetailResponse {
  id: string;
  patient_id: string;
  doctor_id: string;
  status: string;
  visit_date: string;
  has_vision: boolean;
  has_labs: boolean;
  has_notes: boolean;
  xray_url: string | null;
  prior_xray_url: string | null;
  gradcam_url: string | null;
  lab_pdf_url: string | null;
  clinical_notes: string | null;
  labs: LabObservationSnapshot[];
  vision_findings: {
    body_part?: BodyPart | string;
    findings?: Record<string, number>;
    thresholds?: Record<string, number>;
    flagged_findings?: string[];
    top_finding?: string;
    top_probability?: number;
    quality_warnings?: string[];
    is_dicom?: boolean;
    model_mode?: string;
  } | null;
  diff_summary: LongitudinalDiffSummary | null;
  evidence_brief: EvidenceBrief | null;
  risk_score: number | null;
  error_message: string | null;
  audit_logs: AuditLogEntry[];
  created_at: string;
  updated_at: string;
}

export interface LabTrendPoint {
  case_id: string;
  visit_date: string;
  observed_date: string | null;
  test_name: string;
  display_name: string;
  value: number;
  unit: string;
  ref_low: number | null;
  ref_high: number | null;
  flag: string;
}

export interface LabTrendSeriesResponse {
  patient_id: string;
  series: Record<string, LabTrendPoint[]>;
}

export interface SimulatorPreset {
  preset_id: string;
  title: string;
  description: string;
}

export interface SimulatorIngestRequest {
  mrn: string;
  patient_name: string;
  age?: number;
  sex: Sex;
  preset_id: string;
  clinical_notes?: string;
  sync?: boolean;
}

export interface SimulatorIngestResponse {
  patient_id: string;
  case_run: CaseStatusResponse;
  routed_sources: string[];
}
