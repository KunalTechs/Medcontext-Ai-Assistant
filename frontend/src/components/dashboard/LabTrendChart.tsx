import { useEffect, useState } from "react";
import { Activity, TrendingDown, TrendingUp } from "lucide-react";
import {
  CartesianGrid,
  Line,
  LineChart,
  ReferenceArea,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { LabTrendPoint } from "../../types/clinical";

interface LabTrendChartProps {
  series: Record<string, LabTrendPoint[]>;
  selectedTest?: string;
  onSelectTest?: (testName: string) => void;
}

function flagDotColor(flag: string): string {
  const f = flag.toUpperCase();
  if (f.startsWith("CRITICAL")) return "#e11d48";
  if (f === "HIGH" || f === "LOW") return "#d97706";
  if (f === "NORMAL") return "#059669";
  return "#0369a1";
}

function flagBadgeStyle(flag: string): string {
  const f = flag.toUpperCase();
  if (f.startsWith("CRITICAL")) return "bg-rose-600 text-white";
  if (f === "HIGH" || f === "LOW") return "bg-amber-100 text-amber-900 border border-amber-300";
  if (f === "NORMAL") return "bg-emerald-50 text-emerald-800 border border-emerald-200";
  return "bg-slate-100 text-slate-700";
}

export function LabTrendChart({
  series,
  selectedTest: controlledTest,
  onSelectTest,
}: LabTrendChartProps) {
  const keys = Object.keys(series);
  const [internalTest, setInternalTest] = useState<string>(keys[0] || "");
  const selectedTest = controlledTest && keys.includes(controlledTest) ? controlledTest : internalTest;

  const chooseTest = (key: string) => {
    setInternalTest(key);
    onSelectTest?.(key);
  };

  useEffect(() => {
    if (keys.length > 0 && !keys.includes(internalTest)) {
      setInternalTest(keys[0]);
    }
  }, [keys, internalTest]);

  if (keys.length === 0) {
    return (
      <div className="rounded-xl border border-slate-200 bg-white p-4 text-xs text-slate-500 shadow-2xs">
        No longitudinal biomarker trend points recorded yet.
      </div>
    );
  }

  const rawPoints = series[selectedTest] || [];
  const points = rawPoints.map((pt) => ({
    ...pt,
    label: new Date(pt.visit_date).toLocaleDateString(),
  }));
  const latest = points[points.length - 1];
  const prev = points.length >= 2 ? points[points.length - 2] : null;
  const delta = prev && latest ? Number((latest.value - prev.value).toFixed(2)) : null;

  const refLow = latest?.ref_low ?? points[0]?.ref_low ?? null;
  const refHigh = latest?.ref_high ?? points[0]?.ref_high ?? null;

  // Keep both reference bounds and observed values cleanly visible inside the Y-axis
  const numericCandidates = [
    ...points.map((p) => p.value),
    ...(refLow != null ? [refLow] : []),
    ...(refHigh != null ? [refHigh] : []),
  ];
  const minVal = Math.min(...numericCandidates);
  const maxVal = Math.max(...numericCandidates);
  const pad = Math.max((maxVal - minVal) * 0.18, maxVal * 0.08, 0.5);
  const yMin = Number((minVal - pad).toFixed(2));
  const yMax = Number((maxVal + pad).toFixed(2));

  return (
    <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-2xs space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <Activity className="h-4 w-4 text-sky-700" />
          <h3 className="text-sm font-semibold text-slate-900">
            Multi-Visit Biomarker Progression
          </h3>
        </div>
        {latest && (
          <span className="rounded bg-slate-100 px-2 py-0.5 text-[11px] font-medium text-slate-600">
            Unit: {latest.unit || "—"} · {points.length} visit{points.length > 1 ? "s" : ""}
          </span>
        )}
      </div>

      {/* Biomarker Tabs with Colored Status Dots */}
      <div className="flex flex-wrap gap-1.5">
        {keys.map((key) => {
          const active = key === selectedTest;
          const pts = series[key] || [];
          const lastFlag = pts[pts.length - 1]?.flag || "UNKNOWN";
          return (
            <button
              key={key}
              type="button"
              onClick={() => chooseTest(key)}
              className={`inline-flex items-center gap-1.5 rounded-full px-2.5 py-1 text-xs font-medium transition ${
                active
                  ? "bg-sky-700 text-white shadow-xs"
                  : "bg-slate-100 text-slate-700 hover:bg-slate-200"
              }`}
            >
              <span
                className="h-2 w-2 rounded-full"
                style={{ backgroundColor: active ? "#ffffff" : flagDotColor(lastFlag) }}
              />
              <span>{pts[0]?.display_name || key}</span>
            </button>
          );
        })}
      </div>

      {/* KPI Context Strip for Selected Biomarker */}
      {latest && (
        <div className="grid grid-cols-3 gap-2 rounded-lg border border-slate-100 bg-slate-50 px-3 py-2 text-xs">
          <div>
            <div className="text-[10px] font-medium text-slate-500">Latest Result</div>
            <div className="mt-0.5 flex items-center gap-1.5 font-bold text-slate-900">
              <span>
                {latest.value} {latest.unit}
              </span>
              <span className={`rounded px-1.5 py-0.5 text-[9px] font-bold ${flagBadgeStyle(latest.flag)}`}>
                {latest.flag}
              </span>
            </div>
          </div>

          <div>
            <div className="text-[10px] font-medium text-slate-500">Normal Reference</div>
            <div className="mt-0.5 font-semibold text-slate-800">
              {refLow != null && refHigh != null
                ? `${refLow} – ${refHigh} ${latest.unit}`
                : refHigh != null
                ? `< ${refHigh} ${latest.unit}`
                : "Not specified"}
            </div>
          </div>

          <div>
            <div className="text-[10px] font-medium text-slate-500">Visit Change</div>
            <div className="mt-0.5 flex items-center gap-1 font-semibold text-slate-800">
              {delta != null ? (
                <>
                  {delta > 0 ? (
                    <TrendingUp className="h-3.5 w-3.5 text-slate-600" />
                  ) : delta < 0 ? (
                    <TrendingDown className="h-3.5 w-3.5 text-slate-600" />
                  ) : null}
                  <span>{delta > 0 ? `+${delta}` : delta} vs prior</span>
                </>
              ) : (
                <span className="text-slate-500">Baseline visit</span>
              )}
            </div>
          </div>
        </div>
      )}

      {/* Recharts Trend Canvas with Green Normal Band */}
      <div className="h-60 w-full">
        <ResponsiveContainer width="100%" height="100%">
          <LineChart data={points} margin={{ top: 14, right: 20, left: 4, bottom: 8 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
            <XAxis dataKey="label" tick={{ fontSize: 11 }} />
            <YAxis tick={{ fontSize: 11 }} domain={[yMin, yMax]} width={42} />
            <Tooltip
              content={({ active, payload }) => {
                if (!active || !payload || payload.length === 0) return null;
                const pt = payload[0].payload as LabTrendPoint & { label: string };
                return (
                  <div className="rounded-lg border border-slate-200 bg-white px-3 py-2 text-xs shadow-md">
                    <div className="font-semibold text-slate-900">{pt.display_name}</div>
                    <div className="text-[11px] text-slate-500">{pt.label}</div>
                    <div className="mt-1 flex items-center gap-1.5 font-bold text-slate-900">
                      <span>
                        {pt.value} {pt.unit}
                      </span>
                      <span className={`rounded px-1.5 py-0.5 text-[9px] ${flagBadgeStyle(pt.flag)}`}>
                        {pt.flag}
                      </span>
                    </div>
                  </div>
                );
              }}
            />

            {refLow != null && refHigh != null && (
              <ReferenceArea
                y1={refLow}
                y2={refHigh}
                fill="#10b981"
                fillOpacity={0.1}
                ifOverflow="extendDomain"
              />
            )}

            {refHigh != null && (
              <ReferenceLine
                y={refHigh}
                stroke="#ef4444"
                strokeDasharray="4 4"
                label={{
                  value: `Upper ${refHigh}`,
                  position: "insideTopRight",
                  fontSize: 10,
                  fill: "#b91c1c",
                }}
              />
            )}

            {refLow != null && (
              <ReferenceLine
                y={refLow}
                stroke="#0284c7"
                strokeDasharray="4 4"
                label={{
                  value: `Lower ${refLow}`,
                  position: "insideBottomRight",
                  fontSize: 10,
                  fill: "#0369a1",
                }}
              />
            )}

            <Line
              type="monotone"
              dataKey="value"
              stroke="#0369a1"
              strokeWidth={2.5}
              dot={(props: { cx?: number; cy?: number; payload?: LabTrendPoint; index?: number }) => {
                if (props.cx == null || props.cy == null || !props.payload) return <g key={props.index} />;
                return (
                  <circle
                    key={props.index}
                    cx={props.cx}
                    cy={props.cy}
                    r={5}
                    fill={flagDotColor(props.payload.flag)}
                    stroke="#ffffff"
                    strokeWidth={2}
                  />
                );
              }}
              activeDot={{ r: 7 }}
            />
          </LineChart>
        </ResponsiveContainer>
      </div>

      {refLow != null && refHigh != null && (
        <div className="flex flex-wrap items-center gap-4 text-[10px] text-slate-500">
          <span className="inline-flex items-center gap-1">
            <span className="h-2.5 w-3 rounded-xs bg-emerald-500/20 border border-emerald-400/50" />
            Shaded green band = Normal range ({refLow} – {refHigh})
          </span>
          <span className="inline-flex items-center gap-1">
            <span className="h-2 w-2 rounded-full bg-amber-500" /> High / Low
          </span>
          <span className="inline-flex items-center gap-1">
            <span className="h-2 w-2 rounded-full bg-emerald-600" /> Normal
          </span>
        </div>
      )}
    </div>
  );
}
