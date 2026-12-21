import { useMemo, useState } from "react";
import { FlaskConical, Search } from "lucide-react";
import type { LabObservationSnapshot } from "../../types/clinical";
import { CitationBadge } from "../common/CitationBadge";

interface AbnormalLabTableProps {
  labs: LabObservationSnapshot[];
  selectedTest?: string;
  onSelectTest?: (testName: string) => void;
  onCitationClick?: (citation: string) => void;
}

type LabFilter = "all" | "abnormal" | "normal";

function flagBadgeStyle(flag: string): string {
  switch (flag.toUpperCase()) {
    case "CRITICAL_HIGH":
    case "CRITICAL_LOW":
      return "bg-rose-600 text-white font-bold";
    case "HIGH":
    case "LOW":
      return "bg-amber-100 text-amber-900 font-semibold border border-amber-300";
    case "NORMAL":
      return "bg-emerald-50 text-emerald-800 border border-emerald-200";
    default:
      return "bg-slate-100 text-slate-700";
  }
}

function isAbnormalFlag(flag: string): boolean {
  return ["LOW", "HIGH", "CRITICAL_LOW", "CRITICAL_HIGH"].includes(flag.toUpperCase());
}

function RangeGauge({
  value,
  low,
  high,
  flag,
}: {
  value: number;
  low: number | null;
  high: number | null;
  flag: string;
}) {
  if (low == null || high == null || high <= low) {
    return null;
  }
  const span = high - low;
  const viewMin = low - span * 0.5;
  const viewMax = high + span * 0.5;
  const totalSpan = viewMax - viewMin;

  const normalStartPct = ((low - viewMin) / totalSpan) * 100;
  const normalWidthPct = ((high - low) / totalSpan) * 100;
  const dotPct = Math.min(97, Math.max(3, ((value - viewMin) / totalSpan) * 100));

  const upper = flag.toUpperCase();
  const dotColor = upper.startsWith("CRITICAL")
    ? "bg-rose-600 ring-rose-200"
    : upper === "HIGH" || upper === "LOW"
    ? "bg-amber-500 ring-amber-200"
    : "bg-emerald-600 ring-emerald-200";

  return (
    <div className="mt-1 relative h-2 w-24 rounded-full bg-slate-200/80" title={`Ref: ${low} – ${high}`}>
      <div
        className="absolute top-0 bottom-0 rounded-full bg-emerald-200/90"
        style={{ left: `${normalStartPct}%`, width: `${normalWidthPct}%` }}
      />
      <div
        className={`absolute top-1/2 h-2.5 w-2.5 -translate-x-1/2 -translate-y-1/2 rounded-full ring-2 ${dotColor}`}
        style={{ left: `${dotPct}%` }}
      />
    </div>
  );
}

export function AbnormalLabTable({
  labs,
  selectedTest,
  onSelectTest,
  onCitationClick,
}: AbnormalLabTableProps) {
  const [filter, setFilter] = useState<LabFilter>("all");
  const [query, setQuery] = useState("");

  const sorted = useMemo(() => {
    const score = (f: string) =>
      f.startsWith("CRITICAL") ? 0 : f === "HIGH" || f === "LOW" ? 1 : 2;
    return [...labs].sort(
      (a, b) => score(a.flag.toUpperCase()) - score(b.flag.toUpperCase())
    );
  }, [labs]);

  const abnormalCount = useMemo(
    () => sorted.filter((l) => isAbnormalFlag(l.flag)).length,
    [sorted]
  );
  const normalCount = sorted.length - abnormalCount;

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    return sorted.filter((obs) => {
      if (filter === "abnormal" && !isAbnormalFlag(obs.flag)) return false;
      if (filter === "normal" && isAbnormalFlag(obs.flag)) return false;
      if (q && !obs.display_name.toLowerCase().includes(q) && !obs.test_name.toLowerCase().includes(q)) {
        return false;
      }
      return true;
    });
  }, [sorted, filter, query]);

  return (
    <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-2xs">
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <FlaskConical className="h-4 w-4 text-sky-700" />
          <h3 className="text-sm font-semibold text-slate-900">
            Normalized Lab Observations ({labs.length})
          </h3>
        </div>

        {labs.length > 0 && (
          <div className="flex flex-wrap items-center gap-1">
            {(
              [
                { id: "all", label: `All (${labs.length})` },
                { id: "abnormal", label: `Abnormal (${abnormalCount})` },
                { id: "normal", label: `Normal (${normalCount})` },
              ] as const
            ).map((tab) => (
              <button
                key={tab.id}
                type="button"
                onClick={() => setFilter(tab.id)}
                className={`rounded-full px-2 py-0.5 text-[10px] font-semibold transition ${
                  filter === tab.id
                    ? "bg-slate-900 text-white"
                    : "bg-slate-100 text-slate-600 hover:bg-slate-200"
                }`}
              >
                {tab.label}
              </button>
            ))}
          </div>
        )}
      </div>

      {labs.length > 4 && (
        <div className="relative mb-2.5">
          <Search className="pointer-events-none absolute top-1/2 left-2.5 h-3.5 w-3.5 -translate-y-1/2 text-slate-400" />
          <input
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Filter biomarkers (e.g. Creatinine, Hemoglobin)..."
            className="w-full rounded-lg border border-slate-200 bg-slate-50 py-1.5 pr-3 pl-8 text-xs text-slate-800 placeholder:text-slate-400 focus:border-sky-600 focus:bg-white focus:outline-none"
          />
        </div>
      )}

      {labs.length === 0 ? (
        <p className="py-6 text-center text-xs text-slate-500">
          No lab report extracted for this visit.
        </p>
      ) : filtered.length === 0 ? (
        <p className="py-6 text-center text-xs text-slate-500">
          No lab observations match the current filter.
        </p>
      ) : (
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-slate-200 text-[11px] text-slate-500">
                <th className="py-2 pr-3 font-medium">Biomarker</th>
                <th className="py-2 pr-3 font-medium">Value</th>
                <th className="py-2 pr-3 font-medium">Reference & Position</th>
                <th className="py-2 pr-3 font-medium">Flag</th>
                <th className="py-2 font-medium">Source</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {filtered.map((obs) => {
                const cite = `[Lab PDF p.${obs.source_page || 1}]`;
                const refText =
                  obs.ref_low != null && obs.ref_high != null
                    ? `${obs.ref_low} – ${obs.ref_high}`
                    : obs.ref_high != null
                    ? `< ${obs.ref_high}`
                    : "—";
                const flagUpper = obs.flag.toUpperCase();
                const isSelected = selectedTest === obs.test_name;
                const rowHighlight = isSelected
                  ? "bg-sky-50/80"
                  : flagUpper.startsWith("CRITICAL")
                  ? "bg-rose-50/40 hover:bg-rose-50/70"
                  : flagUpper === "HIGH" || flagUpper === "LOW"
                  ? "bg-amber-50/25 hover:bg-amber-50/60"
                  : "hover:bg-slate-50";

                return (
                  <tr
                    key={`${obs.test_name}-${obs.source_page}`}
                    onClick={() => onSelectTest?.(obs.test_name)}
                    className={`transition ${onSelectTest ? "cursor-pointer" : ""} ${rowHighlight}`}
                  >
                    <td className="py-2 pr-3 font-semibold text-slate-900">
                      <div className="flex items-center gap-1.5">
                        {isSelected && <span className="h-2 w-2 rounded-full bg-sky-600" />}
                        <span>{obs.display_name}</span>
                      </div>
                    </td>
                    <td className="py-2 pr-3 font-bold text-slate-800 whitespace-nowrap">
                      {obs.value}{" "}
                      <span className="font-normal text-slate-500">{obs.unit}</span>
                    </td>
                    <td className="py-2 pr-3 text-slate-600">
                      <div className="text-[11px]">{refText}</div>
                      <RangeGauge
                        value={obs.value}
                        low={obs.ref_low}
                        high={obs.ref_high}
                        flag={obs.flag}
                      />
                    </td>
                    <td className="py-2 pr-3">
                      <span
                        className={`inline-block rounded px-2 py-0.5 text-[10px] ${flagBadgeStyle(
                          obs.flag
                        )}`}
                      >
                        {obs.flag}
                      </span>
                    </td>
                    <td
                      className="py-2"
                      onClick={(e) => e.stopPropagation()}
                    >
                      <CitationBadge label={cite} onClick={() => onCitationClick?.(cite)} />
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
          {onSelectTest && (
            <p className="mt-2 text-[10px] text-slate-400">
              Tip: Click any biomarker row to inspect its trend graph on the right.
            </p>
          )}
        </div>
      )}
    </div>
  );
}
