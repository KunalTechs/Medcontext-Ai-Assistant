import { useEffect, useState } from "react";
import { Link, useParams } from "react-router-dom";
import { ArrowLeft } from "lucide-react";
import { getCaseDetail, getPatientLabTrends, submitCaseSignOff } from "../api/cases";
import { ClinicalDisclaimerBanner } from "../components/common/ClinicalDisclaimerBanner";
import { AbnormalLabTable } from "../components/dashboard/AbnormalLabTable";
import { ClinicianSignOffBar } from "../components/dashboard/ClinicianSignOffBar";
import { EvidenceSummaryCard } from "../components/dashboard/EvidenceSummaryCard";
import { HighlightedDiffBanner } from "../components/dashboard/HighlightedDiffBanner";
import { LabTrendChart } from "../components/dashboard/LabTrendChart";
import { XRayComparisonViewer } from "../components/dashboard/XRayComparisonViewer";
import type { CaseDetailResponse, LabTrendPoint } from "../types/clinical";

export function CaseWorkspace() {
  const { caseId } = useParams<{ caseId: string }>();
  const [detail, setDetail] = useState<CaseDetailResponse | null>(null);
  const [trends, setTrends] = useState<Record<string, LabTrendPoint[]>>({});
  const [selectedLabTest, setSelectedLabTest] = useState<string>("");
  const [pdfDrawerOpen, setPdfDrawerOpen] = useState(false);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!caseId) return;
    let cancelled = false;

    const load = async () => {
      setLoading(true);
      setError(null);
      try {
        const caseData = await getCaseDetail(caseId);
        if (cancelled) return;
        setDetail(caseData);
        const trendData = await getPatientLabTrends(caseData.patient_id);
        if (cancelled) return;
        setTrends(trendData.series);
        const trendKeys = Object.keys(trendData.series);
        setSelectedLabTest((prev) =>
          prev && trendKeys.includes(prev) ? prev : trendKeys[0] || ""
        );
      } catch (err) {
        if (!cancelled) {
          setError(err instanceof Error ? err.message : "Failed to load case workspace.");
        }
      } finally {
        if (!cancelled) {
          setLoading(false);
        }
      }
    };

    load();
    return () => {
      cancelled = true;
    };
  }, [caseId]);

  const handleCitationClick = (citation: string) => {
    if (citation.toLowerCase().includes("lab") && detail?.lab_pdf_url) {
      setPdfDrawerOpen(true);
    }
  };

  const handleSignOff = async (payload: {
    action: "APPROVED" | "EDITED" | "FLAGGED";
    clinician_notes?: string;
    edited_payload?: Record<string, unknown>;
  }) => {
    if (!caseId) return;
    const saved = await submitCaseSignOff(caseId, payload);
    setDetail((prev) =>
      prev ? { ...prev, audit_logs: [saved, ...prev.audit_logs] } : prev
    );
  };

  if (loading) {
    return (
      <div className="flex min-h-screen items-center justify-center bg-slate-50 text-sm text-slate-600">
        Loading 4-panel clinical workspace...
      </div>
    );
  }

  if (error || !detail) {
    return (
      <div className="mx-auto max-w-2xl p-8 text-sm">
        <p className="rounded-lg bg-rose-50 p-4 text-rose-700">{error || "Case not found."}</p>
        <Link to="/dashboard" className="mt-4 inline-block text-sky-700 hover:underline">
          ← Back to Doctor Dashboard
        </Link>
      </div>
    );
  }

  return (
    <div className="min-h-screen bg-slate-50 pb-10">
      <header className="border-b border-slate-200 bg-white">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-3 px-6 py-3.5">
          <div className="flex items-center gap-3">
            <Link
              to="/dashboard"
              className="inline-flex items-center gap-1 rounded-lg border border-slate-200 px-2.5 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50"
            >
              <ArrowLeft className="h-3.5 w-3.5" />
              Queue
            </Link>
            <div>
              <h1 className="text-sm font-bold text-slate-900">
                Clinical Review Workspace · Case {detail.id.slice(0, 8)}
              </h1>
              <p className="text-[11px] text-slate-500">
                Visit: {new Date(detail.visit_date).toLocaleString()} · Status: {detail.status}
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-1.5 text-[11px] font-semibold">
            {detail.has_vision && (
              <span className="rounded-full bg-sky-100 px-2.5 py-0.5 uppercase text-sky-800">
                {(detail.vision_findings?.body_part || "chest").replace("_", " / ")} X-Ray
              </span>
            )}
            {detail.has_labs && (
              <span className="rounded-full bg-violet-100 px-2.5 py-0.5 text-violet-800">
                Labs ({detail.labs.length})
              </span>
            )}
            {detail.has_notes && (
              <span className="rounded-full bg-teal-100 px-2.5 py-0.5 text-teal-800">
                Clinical Notes
              </span>
            )}
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-7xl space-y-5 px-6 pt-5">
        <ClinicalDisclaimerBanner />

        <HighlightedDiffBanner
          diff={detail.diff_summary}
          onCitationClick={handleCitationClick}
        />

        {/* Main 4-Panel Multimodal Workspace */}
        <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
          <EvidenceSummaryCard
            brief={detail.evidence_brief}
            riskScore={detail.risk_score}
            labPdfUrl={detail.lab_pdf_url}
            drawerOpen={pdfDrawerOpen}
            onToggleDrawer={setPdfDrawerOpen}
          />

          <XRayComparisonViewer
            xrayUrl={detail.xray_url}
            priorXrayUrl={detail.prior_xray_url}
            gradcamUrl={detail.gradcam_url}
            visionFindings={detail.vision_findings}
          />

          <AbnormalLabTable
            labs={detail.labs}
            selectedTest={selectedLabTest}
            onSelectTest={setSelectedLabTest}
            onCitationClick={handleCitationClick}
          />

          <LabTrendChart
            series={trends}
            selectedTest={selectedLabTest}
            onSelectTest={setSelectedLabTest}
          />
        </div>

        <ClinicianSignOffBar auditLogs={detail.audit_logs} onSignOff={handleSignOff} />
      </main>
    </div>
  );
}
