import { useEffect, useState } from "react";
import { FileText, Sparkles, X } from "lucide-react";
import { fetchProtectedBlobUrl } from "../../api/client";
import type { EvidenceBrief } from "../../types/clinical";
import { CitationBadge } from "../common/CitationBadge";

interface EvidenceSummaryCardProps {
  brief: EvidenceBrief | null;
  riskScore: number | null;
  labPdfUrl: string | null;
  drawerOpen: boolean;
  onToggleDrawer: (open: boolean) => void;
}

function riskBadgeStyle(tier?: string): string {
  switch ((tier || "").toUpperCase()) {
    case "CRITICAL":
      return "bg-rose-600 text-white";
    case "HIGH":
      return "bg-amber-600 text-white";
    case "MODERATE":
      return "bg-sky-700 text-white";
    case "LOW":
      return "bg-emerald-600 text-white";
    default:
      return "bg-slate-900 text-white";
  }
}

export function EvidenceSummaryCard({
  brief,
  riskScore,
  labPdfUrl,
  drawerOpen,
  onToggleDrawer,
}: EvidenceSummaryCardProps) {
  const [pdfBlobUrl, setPdfBlobUrl] = useState<string | null>(null);

  useEffect(() => {
    let created: string | null = null;
    let cancelled = false;
    if (drawerOpen && labPdfUrl) {
      fetchProtectedBlobUrl(labPdfUrl)
        .then((u) => {
          if (!cancelled) {
            created = u;
            setPdfBlobUrl(u);
          }
        })
        .catch(() => setPdfBlobUrl(null));
    }
    return () => {
      cancelled = true;
      if (created) URL.revokeObjectURL(created);
    };
  }, [drawerOpen, labPdfUrl]);

  return (
    <>
      <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-2xs">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <Sparkles className="h-4 w-4 text-sky-700" />
            <h3 className="text-sm font-semibold text-slate-900">
              Source-Grounded Clinical Brief
            </h3>
          </div>

          <div className="flex items-center gap-2">
            {riskScore != null && (
              <span className={`rounded-full px-2.5 py-0.5 text-xs font-semibold ${riskBadgeStyle(brief?.risk_tier)}`}>
                Risk Score: {(riskScore * 100).toFixed(0)}% ({brief?.risk_tier || "EVALUATED"})
              </span>
            )}
            {labPdfUrl && (
              <button
                type="button"
                onClick={() => onToggleDrawer(true)}
                className="inline-flex items-center gap-1 rounded-md border border-slate-300 px-2.5 py-1 text-xs font-medium text-slate-700 hover:bg-slate-50"
              >
                <FileText className="h-3.5 w-3.5" />
                View Lab PDF
              </button>
            )}
          </div>
        </div>

        {!brief ? (
          <p className="text-xs text-slate-500">Clinical brief is not available yet.</p>
        ) : (
          <div className="space-y-3 text-xs">
            <p className="leading-relaxed text-slate-800">{brief.clinical_summary}</p>

            {brief.key_changes.length > 0 && (
              <div>
                <div className="mb-1 font-semibold text-slate-700">Key Findings & Changes</div>
                <ul className="list-disc space-y-1 pl-4 text-slate-700">
                  {brief.key_changes.map((item, idx) => (
                    <li key={idx}>{item}</li>
                  ))}
                </ul>
              </div>
            )}

            {((brief.present_entities && brief.present_entities.length > 0) ||
              (brief.negated_entities && brief.negated_entities.length > 0)) && (
              <div className="flex flex-wrap gap-1.5">
                {brief.present_entities?.map((e) => (
                  <span
                    key={`pos-${e}`}
                    className="rounded-full border border-rose-200 bg-rose-50 px-2 py-0.5 text-[11px] font-medium text-rose-800"
                  >
                    + {e}
                  </span>
                ))}
                {brief.negated_entities?.map((e) => (
                  <span
                    key={`neg-${e}`}
                    className="rounded-full border border-slate-200 bg-slate-100 px-2 py-0.5 text-[11px] text-slate-500 line-through"
                  >
                    − {e}
                  </span>
                ))}
              </div>
            )}

            {brief.vision_gate != null && brief.text_gate != null && (
              <div className="rounded-lg border border-slate-100 bg-slate-50 p-2.5">
                <div className="mb-1 flex items-center justify-between text-[11px] font-medium text-slate-600">
                  <span>Gated Fusion Modality Weights</span>
                  <span>
                    Vision {Math.round(brief.vision_gate * 100)}% · Text {Math.round(brief.text_gate * 100)}%
                  </span>
                </div>
                <div className="flex h-1.5 w-full overflow-hidden rounded-full bg-slate-200">
                  {(() => {
                    const total = brief.vision_gate + brief.text_gate;
                    const vPct = total > 1e-4 ? (brief.vision_gate / total) * 100 : 50;
                    const tPct = total > 1e-4 ? (brief.text_gate / total) * 100 : 50;
                    return (
                      <>
                        <div className="bg-sky-600" style={{ width: `${vPct}%` }} />
                        <div className="bg-violet-500" style={{ width: `${tPct}%` }} />
                      </>
                    );
                  })()}
                </div>
              </div>
            )}

            {brief.recommended_followups.length > 0 && (
              <div className="rounded-lg bg-sky-50/70 p-2.5">
                <div className="mb-1 font-semibold text-sky-900">Suggested Clinician Actions</div>
                <ul className="list-disc space-y-1 pl-4 text-sky-950">
                  {brief.recommended_followups.map((item, idx) => (
                    <li key={idx}>{item}</li>
                  ))}
                </ul>
              </div>
            )}

            {brief.citations.length > 0 && (
              <div className="flex flex-wrap items-center gap-1.5 pt-1">
                <span className="font-medium text-slate-500">Citations:</span>
                {brief.citations.map((c) => (
                  <CitationBadge
                    key={c}
                    label={c}
                    onClick={() => {
                      if (c.toLowerCase().includes("lab") && labPdfUrl) {
                        onToggleDrawer(true);
                      }
                    }}
                  />
                ))}
              </div>
            )}

            <div className="flex flex-wrap items-center justify-between gap-2 border-t border-slate-100 pt-2 text-[11px] text-slate-500">
              <span>Synthesis: {brief.synthesis_mode}</span>
              <span>
                Modality mask: [{brief.modality_mask?.join(", ") || "—"}]
              </span>
            </div>
          </div>
        )}
      </div>

      {/* PDF Evidence Viewer Drawer */}
      {drawerOpen && (
        <div className="fixed inset-0 z-50 flex justify-end bg-slate-900/40">
          <div className="flex h-full w-full max-w-2xl flex-col bg-white shadow-2xl">
            <div className="flex items-center justify-between border-b border-slate-200 px-4 py-3">
              <span className="text-sm font-semibold text-slate-900">Source Lab Report PDF</span>
              <button
                type="button"
                onClick={() => onToggleDrawer(false)}
                className="rounded p-1 text-slate-500 hover:bg-slate-100"
              >
                <X className="h-4 w-4" />
              </button>
            </div>
            <div className="flex-1 bg-slate-100 p-2">
              {pdfBlobUrl ? (
                <iframe
                  title="Lab Report PDF"
                  src={pdfBlobUrl}
                  className="h-full w-full rounded border border-slate-200 bg-white"
                />
              ) : (
                <div className="flex h-full items-center justify-center text-xs text-slate-500">
                  Loading source PDF...
                </div>
              )}
            </div>
          </div>
        </div>
      )}
    </>
  );
}
