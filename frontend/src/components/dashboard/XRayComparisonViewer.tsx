import { useEffect, useState } from "react";
import { Eye, Layers } from "lucide-react";
import { fetchProtectedBlobUrl } from "../../api/client";

const ANATOMY_LABELS: Record<string, string> = {
  chest: "Chest X-Ray",
};

interface XRayComparisonViewerProps {
  xrayUrl: string | null;
  priorXrayUrl: string | null;
  gradcamUrl: string | null;
  visionFindings: {
    body_part?: string;
    findings?: Record<string, number>;
    thresholds?: Record<string, number>;
    flagged_findings?: string[];
    top_finding?: string;
    top_probability?: number;
    quality_warnings?: string[];
    model_mode?: string;
  } | null;
}

export function XRayComparisonViewer({
  xrayUrl,
  priorXrayUrl,
  gradcamUrl,
  visionFindings,
}: XRayComparisonViewerProps) {
  const [overlayOpacity, setOverlayOpacity] = useState(0.55);
  const [scoreFilter, setScoreFilter] = useState<"all" | "alerts" | "low">("all");
  const [currentSrc, setCurrentSrc] = useState<string | null>(null);
  const [priorSrc, setPriorSrc] = useState<string | null>(null);
  const [gradcamSrc, setGradcamSrc] = useState<string | null>(null);

  useEffect(() => {
    const urls: string[] = [];
    let cancelled = false;

    async function loadImages() {
      setCurrentSrc(null);
      setPriorSrc(null);
      setGradcamSrc(null);

      if (xrayUrl) {
        try {
          const u = await fetchProtectedBlobUrl(xrayUrl);
          if (!cancelled) {
            urls.push(u);
            setCurrentSrc(u);
          }
        } catch {
          // Handled via empty state
        }
      }
      if (priorXrayUrl) {
        try {
          const u = await fetchProtectedBlobUrl(priorXrayUrl);
          if (!cancelled) {
            urls.push(u);
            setPriorSrc(u);
          }
        } catch {
          // Optional prior
        }
      }
      if (gradcamUrl) {
        try {
          const u = await fetchProtectedBlobUrl(gradcamUrl);
          if (!cancelled) {
            urls.push(u);
            setGradcamSrc(u);
          }
        } catch {
          // Optional overlay
        }
      }
    }

    loadImages();
    return () => {
      cancelled = true;
      urls.forEach((u) => URL.revokeObjectURL(u));
    };
  }, [xrayUrl, priorXrayUrl, gradcamUrl]);

  const sortedFindings = Object.entries(visionFindings?.findings || {}).sort(
    (a, b) => b[1] - a[1]
  );
  const bodyPart = (visionFindings?.body_part || "chest").toLowerCase();
  const anatomyTitle = ANATOMY_LABELS[bodyPart] || "Chest X-Ray";
  const flaggedSet = new Set(visionFindings?.flagged_findings || []);

  const isLegacyRawChest =
    bodyPart === "chest" && (visionFindings?.thresholds?.hernia ?? 0.03) < 0.02;

  const getCueDisplay = (label: string, prob: number) => {
    const rawThr = visionFindings?.thresholds?.[label] ?? 0.5;
    const thr = isLegacyRawChest
      ? Math.min(0.4, Math.max(rawThr, rawThr * 2.5, 0.03))
      : rawThr;

    const highCut = 0.5;
    if (prob >= highCut) {
      return { badge: "High", badgeCls: "bg-rose-100 text-rose-700", barCls: "bg-rose-500", thr, isAlert: true };
    }
    if (prob >= thr || (!isLegacyRawChest && flaggedSet.has(label))) {
      return { badge: "Borderline", badgeCls: "bg-amber-100 text-amber-800", barCls: "bg-amber-500", thr, isAlert: true };
    }
    return { badge: null, badgeCls: "", barCls: "bg-sky-500", thr, isAlert: false };
  };

  const classifiedFindings = sortedFindings.map(([label, prob]) => ({
    label,
    prob,
    cue: getCueDisplay(label, prob),
  }));
  const alertFindingsCount = classifiedFindings.filter((f) => f.cue.isAlert).length;
  const lowFindingsCount = classifiedFindings.length - alertFindingsCount;
  const displayedFindings = classifiedFindings.filter((f) => {
    if (scoreFilter === "alerts") return f.cue.isAlert;
    if (scoreFilter === "low") return !f.cue.isAlert;
    return true;
  });
  const heroEntry = classifiedFindings[0];

  return (
    <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-2xs">
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <Eye className="h-4 w-4 text-sky-700" />
          <h3 className="text-sm font-semibold text-slate-900">
            {anatomyTitle} & Grad-CAM ROI Viewer
          </h3>
        </div>
        {visionFindings?.model_mode && (
          <span className="rounded bg-slate-100 px-2 py-0.5 text-[11px] font-medium text-slate-600">
            Vision mode: {visionFindings.model_mode}
          </span>
        )}
      </div>

      {!xrayUrl ? (
        <div className="flex h-48 items-center justify-center rounded-lg border border-dashed border-slate-300 bg-slate-50 text-xs text-slate-500">
          No X-Ray uploaded for this visit (gracefully skipped by Gated Fusion).
        </div>
      ) : (
        <div className="space-y-4">
          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
            {/* Prior X-Ray */}
            <div className="rounded-lg border border-slate-200 bg-slate-950 p-2">
              <div className="mb-1 text-[11px] font-medium text-slate-300">Prior Visit X-Ray</div>
              <div className="flex h-52 items-center justify-center overflow-hidden rounded">
                {priorSrc ? (
                  <img
                    src={priorSrc}
                    alt="Prior chest radiograph"
                    className="h-full w-full object-contain"
                  />
                ) : (
                  <span className="text-xs text-slate-500">No prior radiograph on record</span>
                )}
              </div>
            </div>

            {/* Current X-Ray + Grad-CAM Slider Overlay */}
            <div className="rounded-lg border border-slate-200 bg-slate-950 p-2">
              <div className="mb-1 flex items-center justify-between text-[11px] font-medium text-slate-300">
                <span>Current X-Ray + Grad-CAM</span>
                <span>{Math.round(overlayOpacity * 100)}% heatmap</span>
              </div>
              <div className="relative flex h-52 items-center justify-center overflow-hidden rounded">
                {currentSrc ? (
                  <>
                    <img
                      src={currentSrc}
                      alt="Current chest radiograph"
                      className="h-full w-full object-contain"
                    />
                    {gradcamSrc && (
                      <img
                        src={gradcamSrc}
                        alt="Grad-CAM ROI overlay"
                        style={{ opacity: overlayOpacity }}
                        className="pointer-events-none absolute inset-0 h-full w-full object-contain transition-opacity"
                      />
                    )}
                  </>
                ) : (
                  <span className="text-xs text-slate-400">Loading radiograph...</span>
                )}
              </div>
            </div>
          </div>

          {gradcamSrc && (
            <div className="flex flex-wrap items-center gap-3 rounded-lg bg-slate-50 px-3 py-2">
              <Layers className="h-4 w-4 text-slate-600" />
              <label className="text-xs font-medium text-slate-700" htmlFor="gradcam-slider">
                Grad-CAM Overlay
              </label>
              <input
                id="gradcam-slider"
                type="range"
                min={0}
                max={1}
                step={0.05}
                value={overlayOpacity}
                onChange={(e) => setOverlayOpacity(parseFloat(e.target.value))}
                className="min-w-28 flex-1 accent-sky-600"
              />
              <div className="flex items-center gap-1">
                {[0, 0.55, 0.85].map((preset) => (
                  <button
                    key={preset}
                    type="button"
                    onClick={() => setOverlayOpacity(preset)}
                    className={`rounded px-2 py-0.5 text-[10px] font-semibold transition ${
                      Math.abs(overlayOpacity - preset) < 0.03
                        ? "bg-sky-700 text-white"
                        : "bg-white text-slate-600 ring-1 ring-slate-200 hover:bg-slate-100"
                    }`}
                  >
                    {preset === 0 ? "Off" : `${Math.round(preset * 100)}%`}
                  </button>
                ))}
              </div>
            </div>
          )}

          {classifiedFindings.length > 0 && (
            <div className="space-y-2.5">
              {heroEntry && (
                <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-slate-200 bg-slate-50 px-3 py-2 text-xs">
                  <div className="flex items-center gap-2">
                    <span className="text-[11px] font-medium text-slate-500">Top ROI Cue:</span>
                    <span className="font-bold capitalize text-slate-900">
                      {heroEntry.label.replace(/_/g, " ")}
                    </span>
                    {heroEntry.cue.badge && (
                      <span className={`rounded px-1.5 py-0.5 text-[10px] font-semibold ${heroEntry.cue.badgeCls}`}>
                        {heroEntry.cue.badge}
                      </span>
                    )}
                  </div>
                  <span className="font-bold text-slate-900">
                    {(heroEntry.prob * 100).toFixed(1)}%
                  </span>
                </div>
              )}

              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="text-xs font-semibold text-slate-700">
                  Pathology ROI Cue Scores (Non-Diagnostic)
                </div>
                <div className="flex items-center gap-1">
                  {(
                    [
                      { id: "all", label: `All (${classifiedFindings.length})` },
                      { id: "alerts", label: `High/Borderline (${alertFindingsCount})` },
                      { id: "low", label: `Normal (${lowFindingsCount})` },
                    ] as const
                  ).map((tab) => (
                    <button
                      key={tab.id}
                      type="button"
                      onClick={() => setScoreFilter(tab.id)}
                      className={`rounded-full px-2 py-0.5 text-[10px] font-semibold transition ${
                        scoreFilter === tab.id
                          ? "bg-slate-900 text-white"
                          : "bg-slate-100 text-slate-600 hover:bg-slate-200"
                      }`}
                    >
                      {tab.label}
                    </button>
                  ))}
                </div>
              </div>

              <div className="grid grid-cols-1 gap-1.5 sm:grid-cols-2">
                {displayedFindings.map(({ label, prob, cue }) => (
                  <div
                    key={label}
                    className={`rounded border px-2.5 py-1.5 text-xs ${
                      cue.isAlert ? "border-slate-200 bg-white" : "border-transparent bg-slate-50"
                    }`}
                  >
                    <div className="flex items-center justify-between gap-2 font-medium text-slate-800">
                      <span className="capitalize">{label.replace(/_/g, " ")}</span>
                      <span className="flex items-center gap-1.5">
                        {cue.badge && (
                          <span className={`rounded px-1.5 py-0.5 text-[10px] font-semibold ${cue.badgeCls}`}>
                            {cue.badge}
                          </span>
                        )}
                        <span className="font-semibold">{(prob * 100).toFixed(1)}%</span>
                      </span>
                    </div>
                    <div className="relative mt-1 h-1.5 w-full overflow-hidden rounded-full bg-slate-200">
                      <div
                        className={`h-full rounded-full ${cue.barCls}`}
                        style={{ width: `${Math.min(100, prob * 100)}%` }}
                      />
                      <div
                        title={`Cutoff ${(cue.thr * 100).toFixed(1)}%`}
                        className="absolute top-0 bottom-0 w-0.5 bg-slate-900/50"
                        style={{ left: `${Math.min(99, cue.thr * 100)}%` }}
                      />
                    </div>
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
