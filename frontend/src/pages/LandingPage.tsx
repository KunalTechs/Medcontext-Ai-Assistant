import { useState } from "react";
import { Link } from "react-router-dom";
import {
  Activity,
  ArrowRight,
  BarChart3,
  Brain,
  Cpu,
  Database,
  Eye,
  FileSearch,
  FlaskConical,
  GitMerge,
  ShieldCheck,
  Sparkles,
} from "lucide-react";
import { ClinicalDisclaimerBanner } from "../components/common/ClinicalDisclaimerBanner";

type PreviewModel = "chest" | "biobert" | "fusion";

const MODEL_PREVIEWS: Record<
  PreviewModel,
  {
    tab: string;
    modelFile: string;
    dataset: string;
    metricLabel: string;
    metricValue: string;
    inputSpec: string;
    fusionNote: string;
    sampleLabels: string[];
    badgeCls: string;
  }
> = {
  chest: {
    tab: "Chest X-Ray (14)",
    modelFile: "cxr_densenet121.onnx",
    dataset: "NIH ChestX-ray14 (25,596 test) · IU X-Ray",
    metricLabel: "NIH Macro-AUROC (3-view TTA)",
    metricValue: "0.8232",
    inputSpec: "320×320 · Aspect-pad · No CLAHE · 3-view TTA",
    fusionNote: "Extracts 256-d z_v + 1024×10×10 Grad-CAM ROI feature map",
    sampleLabels: ["Cardiomegaly", "Effusion", "Infiltration", "Pneumonia", "+10 more"],
    badgeCls: "bg-sky-100 text-sky-900",
  },
  biobert: {
    tab: "BioBERT INT8",
    modelFile: "biobert_int8.onnx",
    dataset: "PubMed/PMC + MIMIC Discharge Summaries",
    metricLabel: "Clinical Text Embedding",
    metricValue: "768-d",
    inputSpec: "WordPiece (<=256 tokens) · INT8 CPU · Regex Negation",
    fusionNote: "Powers Qdrant patient-isolated RAG & text vector z_t",
    sampleLabels: ["+dyspnea", "+edema", "−fever", "−chest pain", "Qdrant RAG"],
    badgeCls: "bg-violet-100 text-violet-900",
  },
  fusion: {
    tab: "Gated Fusion MLP",
    modelFile: "gated_fusion.onnx",
    dataset: "IU X-Ray Paired Studies (3,689 studies)",
    metricLabel: "IU Test Macro-AUROC",
    metricValue: "0.8477",
    inputSpec: "z_v (256) + z_t (768) + mask [m_v, m_t] · T=0.6189",
    fusionNote: "+0.0229 paired bootstrap gain (95% CI [+0.0063, +0.0412])",
    sampleLabels: ["Mask [1,1] Both", "Mask [1,0] Image-Only", "Mask [0,1] Text-Only"],
    badgeCls: "bg-rose-100 text-rose-900",
  },
};

interface PipelineStage {
  id: string;
  step: string;
  title: string;
  subtitle: string;
  input: string;
  engine: string;
  output: string;
  details: string[];
}

const PIPELINE_STAGES: PipelineStage[] = [
  {
    id: "ingest",
    step: "01",
    title: "Ingestion & Tenant Isolation",
    subtitle: "FastAPI Gateway · JWT doctor_id Scope",
    input: "Chest X-Ray (PNG/JPG/DICOM), Lab PDF/Scan, and/or OPD Clinical Notes",
    engine: "FastAPI + SQLAlchemy Async + Local/S3 Vault",
    output: "Queued CaseRun with modality mask [m_v, m_l, m_t]",
    details: [
      "Supports partial modalities gracefully — upload any 1, 2, or all 3 artifacts.",
      "Every patient, case run, stored file, and Qdrant vector is strictly scoped by doctor_id.",
    ],
  },
  {
    id: "branches",
    step: "02",
    title: "Parallel Multimodal Branches",
    subtitle: "Phase A · Concurrent AI Engine Execution",
    input: "Raw X-ray bytes, Lab PDF bytes, OPD note text",
    engine: "DenseNet121 ONNX + RapidOCR Rules + Frozen BioBERT INT8",
    output: "256-d z_v + Grad-CAM PNG, normalized labs, 768-d z_t + Qdrant RAG",
    details: [
      "Vision: 320px aspect-pad (no CLAHE), 3-view TTA, 14 NIH labels, and 1024×10×10 Grad-CAM overlay.",
      "Labs: PyMuPDF coordinate parser + RapidOCR ONNX fallback with Indian unit conversion & deterministic age/sex rules.",
      "NLP/RAG: Frozen INT8 BioBERT (768-d), regex negation (+present / −negated), and patient-isolated Qdrant retrieval.",
    ],
  },
  {
    id: "diff",
    step: "03",
    title: "Longitudinal Diff Engine",
    subtitle: "Phase B · Visit-to-Visit Comparison",
    input: "Current visit labs + CXR findings vs most recent prior completed visit",
    engine: "Deterministic LongitudinalDiffEngine (zero LLM math)",
    output: "Red (Worsened / New), Amber (Persistent), Green (Improved / Resolved)",
    details: [
      "Computes exact absolute and percentage biomarker deltas and critical flag transitions.",
      "Attaches clickable source citations such as [Lab PDF p.1] and [Chest X-Ray].",
    ],
  },
  {
    id: "fusion",
    step: "04",
    title: "Gated Fusion & Grounded Brief",
    subtitle: "Phase C · Missingness-Safe Synthesis",
    input: "z_v (256-d), z_t (768-d), mask [m_v, m_t], labs, diffs, RAG chunks",
    engine: "gated_fusion.onnx (T=0.6189) + Gemini / Groq / Jinja2 fallback",
    output: "Calibrated risk score + structured JSON clinical brief",
    details: [
      "Learned sigmoid gates dynamically weight vision vs text and stay invariant when either modality is missing.",
      "LLM synthesis receives only pre-verified numbers and allowed citation tags—no hallucinated lab math.",
    ],
  },
  {
    id: "signoff",
    step: "05",
    title: "4-Panel Review & Audit Sign-Off",
    subtitle: "Clinician-in-the-Loop Verification",
    input: "Evidence Brief, X-Ray/Grad-CAM Comparator, Lab Table, Multi-Visit Trends",
    engine: "React CaseWorkspace + Immutable PostgreSQL audit_logs",
    output: "Verified APPROVED / EDITED / FLAGGED clinician ledger entry",
    details: [
      "Doctors inspect side-by-side prior vs current X-rays with adjustable Grad-CAM opacity.",
      "Every clinician decision is permanently logged for medico-legal traceability.",
    ],
  },
];

export function LandingPage() {
  const [selectedModel, setSelectedModel] = useState<PreviewModel>("chest");
  const [activeStageId, setActiveStageId] = useState<string>(PIPELINE_STAGES[0].id);
  const active = MODEL_PREVIEWS[selectedModel];
  const activeStage =
    PIPELINE_STAGES.find((s) => s.id === activeStageId) ?? PIPELINE_STAGES[0];

  return (
    <div className="min-h-screen bg-gradient-to-b from-slate-50 via-white to-sky-50/50">
      <header className="sticky top-0 z-30 border-b border-slate-200/80 bg-white/90 backdrop-blur-md">
        <div className="mx-auto flex max-w-6xl items-center justify-between px-6 py-3.5">
          <div className="flex items-center gap-2 text-lg font-bold text-slate-900">
            <Activity className="h-6 w-6 text-sky-700" />
            <span>MedContext AI</span>
            <span className="hidden rounded-full bg-sky-50 px-2.5 py-0.5 text-[11px] font-semibold text-sky-800 sm:inline-block">
              Chest CXR + BioBERT + Fusion
            </span>
          </div>
          <div className="flex items-center gap-3 text-xs sm:text-sm">
            <Link to="/metrics" className="font-semibold text-slate-700 hover:text-sky-700">
              Model Metrics & Ablations
            </Link>
            <Link
              to="/auth"
              className="inline-flex items-center gap-1.5 rounded-lg bg-sky-700 px-4 py-2 font-semibold text-white shadow-xs hover:bg-sky-800"
            >
              <span>Clinician Sign In</span>
              <ArrowRight className="h-3.5 w-3.5" />
            </Link>
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-6xl space-y-12 px-6 py-8">
        <ClinicalDisclaimerBanner />

        {/* 2-Column Hero */}
        <section className="grid grid-cols-1 items-center gap-8 lg:grid-cols-12">
          <div className="space-y-5 lg:col-span-7">
            <div className="inline-flex flex-wrap items-center gap-2 rounded-full border border-sky-200 bg-sky-50 px-3 py-1 text-xs font-semibold text-sky-800">
              <Cpu className="h-3.5 w-3.5" />
              <span>Multimodal OPD Decision Support · Zero-Cost CPU ONNX Stack</span>
            </div>

            <h1 className="text-4xl font-extrabold tracking-tight text-slate-900 sm:text-5xl">
              Longitudinal Labs, Chest X-Ray Cues & Grounded Clinical Briefs
            </h1>

            <p className="text-base leading-relaxed text-slate-600">
              MedContext AI parses digital and scanned lab PDFs deterministically, analyzes Chest
              X-rays through DenseNet121 ONNX with Grad-CAM heatmaps, encodes OPD notes via frozen
              INT8 BioBERT + Qdrant RAG, fuses modalities safely via Gated Fusion, and surfaces Red /
              Amber / Green visit deltas.
            </p>

            <div className="flex flex-wrap gap-3 pt-1">
              <Link
                to="/auth"
                className="inline-flex items-center gap-2 rounded-xl bg-sky-700 px-6 py-3 text-sm font-semibold text-white shadow-sm transition hover:bg-sky-800"
              >
                <span>Launch Doctor Workspace</span>
                <ArrowRight className="h-4 w-4" />
              </Link>
              <Link
                to="/metrics"
                className="inline-flex items-center gap-2 rounded-xl border border-slate-300 bg-white px-6 py-3 text-sm font-semibold text-slate-800 transition hover:bg-slate-50"
              >
                <BarChart3 className="h-4 w-4 text-sky-700" />
                <span>View Models & Ablations</span>
              </Link>
            </div>

            <div className="grid grid-cols-3 gap-3 pt-2 text-xs">
              <div className="rounded-xl border border-slate-200 bg-white px-3 py-2.5 shadow-2xs">
                <div className="text-lg font-extrabold text-slate-900">3 ONNX</div>
                <div className="text-[11px] text-slate-500">CXR + BioBERT + Fusion</div>
              </div>
              <div className="rounded-xl border border-slate-200 bg-white px-3 py-2.5 shadow-2xs">
                <div className="text-lg font-extrabold text-sky-700">14 Labels</div>
                <div className="text-[11px] text-slate-500">NIH ChestX-ray14 Cues</div>
              </div>
              <div className="rounded-xl border border-slate-200 bg-white px-3 py-2.5 shadow-2xs">
                <div className="text-lg font-extrabold text-emerald-700">0.8477</div>
                <div className="text-[11px] text-slate-500">IU Gated Fusion AUROC</div>
              </div>
            </div>
          </div>

          {/* Interactive Model Explorer Card */}
          <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-md lg:col-span-5">
            <div className="mb-3 flex items-center justify-between">
              <div className="flex items-center gap-2 text-xs font-bold uppercase tracking-wide text-slate-700">
                <Brain className="h-4 w-4 text-sky-700" />
                <span>Deployed Multimodal Stack</span>
              </div>
              <span className="rounded-full bg-emerald-50 px-2 py-0.5 text-[10px] font-bold text-emerald-800 border border-emerald-200">
                ONNX Runtime Ready
              </span>
            </div>

            <div className="grid grid-cols-3 gap-1.5">
              {(Object.keys(MODEL_PREVIEWS) as PreviewModel[]).map((key) => {
                const isSelected = key === selectedModel;
                return (
                  <button
                    key={key}
                    type="button"
                    onClick={() => setSelectedModel(key)}
                    className={`rounded-lg px-2.5 py-2 text-left text-xs font-semibold transition ${
                      isSelected
                        ? "bg-slate-900 text-white shadow-xs"
                        : "bg-slate-100 text-slate-700 hover:bg-slate-200"
                    }`}
                  >
                    {MODEL_PREVIEWS[key].tab}
                  </button>
                );
              })}
            </div>

            <div className="mt-4 space-y-3 rounded-xl border border-slate-200 bg-slate-50/70 p-4 text-xs">
              <div className="flex items-start justify-between gap-2">
                <div>
                  <span className={`inline-block rounded-full px-2 py-0.5 text-[10px] font-bold ${active.badgeCls}`}>
                    {active.tab}
                  </span>
                  <div className="mt-1 font-mono text-[11px] font-semibold text-slate-800">
                    {active.modelFile}
                  </div>
                </div>
                <div className="text-right">
                  <div className="text-xl font-extrabold text-sky-800">{active.metricValue}</div>
                  <div className="text-[10px] text-slate-500">{active.metricLabel}</div>
                </div>
              </div>

              <div className="space-y-1 text-[11px] text-slate-700">
                <div>
                  <span className="font-semibold text-slate-900">Dataset:</span> {active.dataset}
                </div>
                <div>
                  <span className="font-semibold text-slate-900">Pipeline:</span> {active.inputSpec}
                </div>
                <div>
                  <span className="font-semibold text-slate-900">Fusion / Rules:</span>{" "}
                  {active.fusionNote}
                </div>
              </div>

              <div className="flex flex-wrap gap-1 pt-1">
                {active.sampleLabels.map((lbl) => (
                  <span
                    key={lbl}
                    className="rounded-md border border-slate-200 bg-white px-2 py-0.5 text-[10px] font-medium text-slate-700"
                  >
                    {lbl}
                  </span>
                ))}
              </div>
            </div>

            <div className="mt-3 flex items-center justify-between text-[11px] text-slate-500">
              <span className="inline-flex items-center gap-1">
                <Database className="h-3.5 w-3.5 text-violet-600" />
                BioBERT INT8 + Qdrant active on all scans
              </span>
              <Link to="/metrics" className="font-semibold text-sky-700 hover:underline">
                Full Specs →
              </Link>
            </div>
          </div>
        </section>

        {/* Core Capabilities */}
        <section className="grid grid-cols-1 gap-4 md:grid-cols-2 lg:grid-cols-4">
          {[
            {
              icon: FileSearch,
              title: "Deterministic Lab Flagging",
              desc: "PyMuPDF + RapidOCR table parsing with Indian unit conversion and zero LLM math.",
            },
            {
              icon: Eye,
              title: "Grad-CAM Visual Explainability",
              desc: "Interactive ROI heatmap overlays highlight exact abnormal thoracic regions on Chest X-rays.",
            },
            {
              icon: Sparkles,
              title: "Red / Amber / Green Diffs",
              desc: "Visit-to-visit biomarker & Chest X-ray delta classification for rapid OPD review.",
            },
            {
              icon: ShieldCheck,
              title: "Multi-Doctor Isolation",
              desc: "Strict doctor_id isolation in PostgreSQL & Qdrant plus immutable clinician sign-off logs.",
            },
          ].map((f) => {
            const Icon = f.icon;
            return (
              <div
                key={f.title}
                className="rounded-2xl border border-slate-200 bg-white p-5 shadow-2xs transition hover:border-sky-200 hover:shadow-sm"
              >
                <Icon className="h-5 w-5 text-sky-700" />
                <h3 className="mt-3 text-sm font-semibold text-slate-900">{f.title}</h3>
                <p className="mt-1 text-xs leading-relaxed text-slate-600">{f.desc}</p>
              </div>
            );
          })}
        </section>

        {/* Interactive End-to-End Pipeline Walkthrough */}
        <section className="rounded-2xl border border-slate-200 bg-white p-6 shadow-2xs">
          <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
            <div>
              <div className="flex items-center gap-2 text-xs font-bold uppercase tracking-wide text-slate-700">
                <GitMerge className="h-4 w-4 text-sky-700" />
                <span>How Our Pipeline Works</span>
              </div>
              <p className="mt-0.5 text-xs text-slate-500">
                Select any stage below to inspect inputs, models, and outputs across a patient visit.
              </p>
            </div>
            <div className="flex items-center gap-3 text-xs">
              <Link to="/metrics" className="font-semibold text-slate-700 hover:text-sky-700">
                Architecture & Benchmarks →
              </Link>
              <Link to="/auth" className="font-semibold text-sky-700 hover:underline">
                Try a Live Case →
              </Link>
            </div>
          </div>

          <div className="grid grid-cols-1 gap-2 sm:grid-cols-2 lg:grid-cols-5">
            {PIPELINE_STAGES.map((stage) => {
              const isSelected = stage.id === activeStage.id;
              return (
                <button
                  key={stage.id}
                  type="button"
                  onClick={() => setActiveStageId(stage.id)}
                  className={`rounded-xl border p-3.5 text-left transition ${
                    isSelected
                      ? "border-sky-700 bg-sky-50/70 shadow-2xs"
                      : "border-slate-200 bg-slate-50/70 hover:border-slate-300 hover:bg-slate-100/70"
                  }`}
                >
                  <span
                    className={`inline-flex h-5 w-6 items-center justify-center rounded-full text-[10px] font-bold ${
                      isSelected ? "bg-sky-700 text-white" : "bg-slate-200 text-slate-700"
                    }`}
                  >
                    {stage.step}
                  </span>
                  <div className="mt-2 text-xs font-semibold text-slate-900">{stage.title}</div>
                  <p className="mt-0.5 text-[11px] text-slate-500">{stage.subtitle}</p>
                </button>
              );
            })}
          </div>

          <div className="mt-4 rounded-xl border border-slate-200 bg-slate-50/80 p-4 text-xs">
            <div className="grid grid-cols-1 gap-3 md:grid-cols-3">
              <div className="rounded-lg bg-white p-3 border border-slate-200/80">
                <div className="text-[10px] font-bold uppercase tracking-wide text-slate-500">
                  Input
                </div>
                <p className="mt-1 text-slate-800">{activeStage.input}</p>
              </div>
              <div className="rounded-lg bg-white p-3 border border-slate-200/80">
                <div className="flex items-center gap-1 text-[10px] font-bold uppercase tracking-wide text-sky-700">
                  <FlaskConical className="h-3 w-3" />
                  <span>Processing Engine</span>
                </div>
                <p className="mt-1 font-medium text-slate-900">{activeStage.engine}</p>
              </div>
              <div className="rounded-lg bg-white p-3 border border-slate-200/80">
                <div className="text-[10px] font-bold uppercase tracking-wide text-emerald-700">
                  Output
                </div>
                <p className="mt-1 text-slate-800">{activeStage.output}</p>
              </div>
            </div>
            <ul className="mt-3 list-disc space-y-1 pl-5 text-[11px] text-slate-700">
              {activeStage.details.map((d) => (
                <li key={d}>{d}</li>
              ))}
            </ul>
          </div>
        </section>
      </main>
    </div>
  );
}
