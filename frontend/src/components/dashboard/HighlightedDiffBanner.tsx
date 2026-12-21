import { useMemo, useState } from "react";
import {
  AlertTriangle,
  ArrowDownRight,
  ArrowUpRight,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Clock,
  Eye,
  FlaskConical,
  Minus,
} from "lucide-react";
import type { DiffItem, LongitudinalDiffSummary } from "../../types/clinical";
import { CitationBadge } from "../common/CitationBadge";

interface HighlightedDiffBannerProps {
  diff: LongitudinalDiffSummary | null;
  onCitationClick?: (citation: string) => void;
}

type BucketFilter = "all" | "red" | "amber" | "green";
type ModalityFilter = "all" | "lab" | "imaging";

interface DecoratedItem {
  item: DiffItem;
  bucket: "red" | "amber" | "green";
}

function priorityRank(entry: DecoratedItem): number {
  const { item, bucket } = entry;
  const bucketWeight = bucket === "red" ? 0 : bucket === "amber" ? 10 : 20;
  const flag = (item.current_flag || "").toUpperCase();
  if (flag.startsWith("CRITICAL")) return bucketWeight;
  if (item.status === "WORSENED") return bucketWeight + 1;
  if (item.modality === "imaging" && item.current_value >= 0.5) return bucketWeight + 2;
  if (item.modality === "lab") return bucketWeight + 3;
  if (item.modality === "imaging" && item.current_value >= 0.25) return bucketWeight + 4;
  return bucketWeight + 5;
}

function statusMeta(status: string, bucket: "red" | "amber" | "green") {
  switch (status) {
    case "WORSENED":
      return { label: "Worsened", Icon: ArrowUpRight, cls: "bg-rose-100 text-rose-800 border-rose-200" };
    case "NEW_ABNORMAL":
      return { label: "New Abnormal", Icon: AlertTriangle, cls: "bg-rose-50 text-rose-700 border-rose-200" };
    case "PERSISTENT_ABNORMAL":
      return { label: "Persistent", Icon: Minus, cls: "bg-amber-100 text-amber-800 border-amber-200" };
    case "IMPROVED":
      return { label: "Improved", Icon: ArrowDownRight, cls: "bg-emerald-100 text-emerald-800 border-emerald-200" };
    case "RESOLVED":
      return { label: "Resolved", Icon: CheckCircle2, cls: "bg-emerald-100 text-emerald-800 border-emerald-200" };
    default:
      return {
        label: status.replace(/_/g, " "),
        Icon: bucket === "green" ? CheckCircle2 : Clock,
        cls: "bg-slate-100 text-slate-700 border-slate-200",
      };
  }
}

export function HighlightedDiffBanner({ diff, onCitationClick }: HighlightedDiffBannerProps) {
  const [bucketFilter, setBucketFilter] = useState<BucketFilter>("all");
  const [modalityFilter, setModalityFilter] = useState<ModalityFilter>("all");
  const [expanded, setExpanded] = useState(false);

  const combined = useMemo<DecoratedItem[]>(() => {
    if (!diff) return [];
    const list: DecoratedItem[] = [
      ...diff.red_items.map((item) => ({ item, bucket: "red" as const })),
      ...diff.amber_items.map((item) => ({ item, bucket: "amber" as const })),
      ...diff.green_items.map((item) => ({ item, bucket: "green" as const })),
    ];
    return list.sort((a, b) => {
      const rankDiff = priorityRank(a) - priorityRank(b);
      if (rankDiff !== 0) return rankDiff;
      return b.item.current_value - a.item.current_value;
    });
  }, [diff]);

  const filtered = useMemo(() => {
    return combined.filter((entry) => {
      if (bucketFilter !== "all" && entry.bucket !== bucketFilter) return false;
      if (modalityFilter !== "all" && entry.item.modality !== modalityFilter) return false;
      return true;
    });
  }, [combined, bucketFilter, modalityFilter]);

  if (!diff) {
    return null;
  }

  const visible = expanded ? filtered : filtered.slice(0, 6);
  const labCount = combined.filter((e) => e.item.modality === "lab").length;
  const imgCount = combined.filter((e) => e.item.modality === "imaging").length;

  const borderAccent = {
    red: "border-l-rose-500 bg-rose-50/35",
    amber: "border-l-amber-500 bg-amber-50/35",
    green: "border-l-emerald-500 bg-emerald-50/35",
  };

  return (
    <section className="rounded-xl border border-slate-200 bg-white p-4 shadow-2xs space-y-3">
      {/* Top Bar: Title + Modality & Bucket Filters */}
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h2 className="text-sm font-bold tracking-tight text-slate-900">
            Longitudinal Visit Delta{" "}
            <span className="font-medium text-slate-500">
              {diff.has_prior_visit && diff.prior_visit_date
                ? `(vs. ${new Date(diff.prior_visit_date).toLocaleDateString()})`
                : "(Baseline Visit)"}
            </span>
          </h2>
          <p className="text-[11px] text-slate-500">
            {diff.counts.total_evaluated} biomarkers & imaging cues evaluated ·{" "}
            {diff.counts.stable_normal ?? 0} within normal baseline
          </p>
        </div>

        {/* Modality Filter Pills */}
        <div className="flex flex-wrap items-center gap-1.5">
          {(
            [
              { id: "all", label: `All (${combined.length})` },
              { id: "lab", label: `Labs (${labCount})` },
              { id: "imaging", label: `X-Ray (${imgCount})` },
            ] as const
          ).map((m) => (
            <button
              key={m.id}
              type="button"
              onClick={() => {
                setModalityFilter(m.id);
                setExpanded(false);
              }}
              className={`rounded-full px-2.5 py-1 text-[11px] font-semibold transition ${
                modalityFilter === m.id
                  ? "bg-slate-900 text-white"
                  : "bg-slate-100 text-slate-700 hover:bg-slate-200"
              }`}
            >
              {m.label}
            </button>
          ))}
        </div>
      </div>

      {/* Interactive Bucket Strip (replaces tall empty columns) */}
      <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
        <button
          type="button"
          onClick={() => setBucketFilter("all")}
          className={`flex items-center justify-between rounded-lg border px-3 py-2 text-left text-xs transition ${
            bucketFilter === "all"
              ? "border-slate-800 bg-slate-900 text-white shadow-xs"
              : "border-slate-200 bg-slate-50 text-slate-700 hover:bg-slate-100"
          }`}
        >
          <span className="font-semibold">All Alerts</span>
          <span className="rounded-full bg-white/20 px-2 py-0.5 text-[11px] font-bold">
            {combined.length}
          </span>
        </button>

        <button
          type="button"
          onClick={() => setBucketFilter(bucketFilter === "red" ? "all" : "red")}
          className={`flex items-center justify-between rounded-lg border px-3 py-2 text-left text-xs transition ${
            bucketFilter === "red"
              ? "border-rose-500 bg-rose-600 text-white shadow-xs"
              : "border-rose-200 bg-rose-50/70 text-rose-900 hover:bg-rose-100/70"
          }`}
        >
          <span className="flex items-center gap-1.5 font-semibold">
            <AlertTriangle className="h-3.5 w-3.5" />
            Worsened / New
          </span>
          <span
            className={`rounded-full px-2 py-0.5 text-[11px] font-bold ${
              bucketFilter === "red" ? "bg-white/20 text-white" : "bg-rose-600 text-white"
            }`}
          >
            {diff.red_items.length}
          </span>
        </button>

        <button
          type="button"
          onClick={() => setBucketFilter(bucketFilter === "amber" ? "all" : "amber")}
          className={`flex items-center justify-between rounded-lg border px-3 py-2 text-left text-xs transition ${
            bucketFilter === "amber"
              ? "border-amber-500 bg-amber-600 text-white shadow-xs"
              : "border-amber-200 bg-amber-50/70 text-amber-900 hover:bg-amber-100/70"
          }`}
        >
          <span className="flex items-center gap-1.5 font-semibold">
            <Clock className="h-3.5 w-3.5" />
            Persistent
          </span>
          <span
            className={`rounded-full px-2 py-0.5 text-[11px] font-bold ${
              bucketFilter === "amber" ? "bg-white/20 text-white" : "bg-amber-600 text-white"
            }`}
          >
            {diff.amber_items.length}
          </span>
        </button>

        <button
          type="button"
          onClick={() => setBucketFilter(bucketFilter === "green" ? "all" : "green")}
          className={`flex items-center justify-between rounded-lg border px-3 py-2 text-left text-xs transition ${
            bucketFilter === "green"
              ? "border-emerald-600 bg-emerald-600 text-white shadow-xs"
              : "border-emerald-200 bg-emerald-50/70 text-emerald-900 hover:bg-emerald-100/70"
          }`}
        >
          <span className="flex items-center gap-1.5 font-semibold">
            <CheckCircle2 className="h-3.5 w-3.5" />
            Improved / Resolved
          </span>
          <span
            className={`rounded-full px-2 py-0.5 text-[11px] font-bold ${
              bucketFilter === "green" ? "bg-white/20 text-white" : "bg-emerald-600 text-white"
            }`}
          >
            {diff.green_items.length}
          </span>
        </button>
      </div>

      {/* Responsive Compact Cards Grid */}
      {visible.length === 0 ? (
        <div className="rounded-lg border border-dashed border-slate-200 bg-slate-50 py-5 text-center text-xs text-slate-500">
          No alerts match the current filter.
        </div>
      ) : (
        <div className="grid grid-cols-1 gap-2.5 md:grid-cols-2 xl:grid-cols-3">
          {visible.map(({ item, bucket }) => {
            const meta = statusMeta(item.status, bucket);
            const StatusIcon = meta.Icon;
            const isCritical =
              item.current_flag.toUpperCase().startsWith("CRITICAL") ||
              (item.modality === "imaging" && item.current_value >= 0.5 && bucket === "red");

            return (
              <div
                key={`${bucket}-${item.modality}-${item.key}`}
                className={`flex flex-col justify-between rounded-lg border border-slate-200 border-l-4 p-3 text-xs transition hover:shadow-xs ${borderAccent[bucket]}`}
              >
                <div>
                  <div className="flex flex-wrap items-center justify-between gap-1.5">
                    <div className="flex items-center gap-1.5">
                      {item.modality === "lab" ? (
                        <span className="inline-flex items-center gap-1 rounded bg-violet-100 px-1.5 py-0.5 text-[10px] font-bold text-violet-800">
                          <FlaskConical className="h-3 w-3" />
                          LAB
                        </span>
                      ) : (
                        <span className="inline-flex items-center gap-1 rounded bg-sky-100 px-1.5 py-0.5 text-[10px] font-bold text-sky-800">
                          <Eye className="h-3 w-3" />
                          X-RAY
                        </span>
                      )}
                      <span className="font-bold text-slate-900">{item.display_name}</span>
                    </div>

                    <div className="flex items-center gap-1">
                      {isCritical && (
                        <span className="rounded bg-rose-600 px-1.5 py-0.5 text-[10px] font-bold text-white">
                          {item.modality === "lab" ? "CRITICAL" : "HIGH >=50%"}
                        </span>
                      )}
                      <span
                        className={`inline-flex items-center gap-0.5 rounded border px-1.5 py-0.5 text-[10px] font-semibold ${meta.cls}`}
                      >
                        <StatusIcon className="h-3 w-3" />
                        {meta.label}
                      </span>
                    </div>
                  </div>

                  <p className="mt-1.5 text-[11px] leading-relaxed text-slate-700">{item.summary}</p>
                </div>

                <div className="mt-2 flex items-center justify-between gap-2 pt-1">
                  <CitationBadge
                    label={item.citation}
                    onClick={() => onCitationClick?.(item.citation)}
                  />
                  {item.abs_delta != null && (
                    <span
                      className={`rounded px-1.5 py-0.5 text-[10px] font-semibold ${
                        bucket === "green"
                          ? "bg-emerald-100 text-emerald-800"
                          : bucket === "red"
                          ? "bg-rose-100 text-rose-800"
                          : "bg-amber-100 text-amber-800"
                      }`}
                    >
                      Δ {item.abs_delta > 0 ? `+${item.abs_delta}` : item.abs_delta}
                      {item.pct_delta != null ? ` (${item.pct_delta > 0 ? "+" : ""}${item.pct_delta}%)` : ""}
                    </span>
                  )}
                </div>
              </div>
            );
          })}
        </div>
      )}

      {filtered.length > 6 && (
        <div className="flex justify-center pt-1">
          <button
            type="button"
            onClick={() => setExpanded((v) => !v)}
            className="inline-flex items-center gap-1 rounded-full border border-slate-300 bg-slate-50 px-3.5 py-1 text-[11px] font-semibold text-slate-700 hover:bg-slate-100"
          >
            {expanded ? (
              <>
                <ChevronUp className="h-3.5 w-3.5" /> Show top 6 priority items
              </>
            ) : (
              <>
                <ChevronDown className="h-3.5 w-3.5" /> Show all {filtered.length} items
              </>
            )}
          </button>
        </div>
      )}
    </section>
  );
}
