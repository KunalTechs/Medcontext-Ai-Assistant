import { useState } from "react";
import { Link } from "react-router-dom";
import {
  Activity,
  ArrowLeft,
  BarChart2,
  Brain,
  CheckCircle2,
  Cpu,
  Database,
  Eye,
  FileText,
  FlaskConical,
  GitMerge,
  Layers,
  ShieldCheck,
} from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

type MetricsTab = "models" | "ablation" | "architecture";

interface DeployedModelSpec {
  id: string;
  name: string;
  file: string;
  sizeMb: string;
  backbone: string;
  anatomyOrRole: string;
  dataset: string;
  inputSpec: string;
  headlineMetric: string;
  secondaryMetric: string;
  labelsCount: string;
  highlights: string[];
  badgeCls: string;
}

const DEPLOYED_MODELS: DeployedModelSpec[] = [
  {
    id: "chest",
    name: "Chest Pathology Vision Encoder",
    file: "cxr_densenet121.onnx",
    sizeMb: "28.7 MB",
    backbone: "DenseNet121 + 256-d Projection",
    anatomyOrRole: "Chest X-Ray (14 NIH Labels)",
    dataset: "NIH ChestX-ray14 (25,596 test) · Zero-shot IU X-ray",
    inputSpec: "320×320 · Aspect-pad · No CLAHE · norm (0.449, 0.226) · 3-view TTA",
    headlineMetric: "0.8232 Macro-AUROC",
    secondaryMetric: "0.8198 single-view · 0.8670 embedding val",
    labelsCount: "14 pathologies",
    highlights: [
      "Outputs 14 sigmoid logits, L2-normalized 256-d embedding z_v, and 1024×10×10 Grad-CAM feature map.",
      "Pre-trained NIH weights reproduced to 0.0000 diff; new 256-d embedding head trained on frozen features.",
      "Runtime thresholds use capped scaling min(0.40, max(thr, 2.5×thr, 0.03)) to prevent rare-class false alarms.",
    ],
    badgeCls: "bg-sky-100 text-sky-900 border-sky-200",
  },
  {
    id: "biobert",
    name: "Clinical Text Encoder (Frozen BioBERT)",
    file: "biobert_int8.onnx",
    sizeMb: "104.3 MB",
    backbone: "INT8 Quantized BioBERT",
    anatomyOrRole: "Clinical NLP & Qdrant RAG",
    dataset: "Biomedical PubMed/PMC + Patient OPD Notes",
    inputSpec: "WordPiece tokenizer (<=256 tokens) · Batch=1 unpadded · 768-d L2 vector",
    headlineMetric: "768-d Embeddings",
    secondaryMetric: "INT8 CPU inference + Regex Negation",
    labelsCount: "Clinical Note Encoder",
    highlights: [
      "Generates 768-d normalized semantic vectors for Qdrant patient-history & WHO/ICMR guideline RAG.",
      "Pairs with deterministic negation detection (+ present vs − explicitly negated symptoms).",
      "Feeds text vector z_t directly into Chest Gated Fusion.",
    ],
    badgeCls: "bg-violet-100 text-violet-900 border-violet-200",
  },
  {
    id: "fusion",
    name: "Multimodal Gated Fusion MLP",
    file: "gated_fusion.onnx",
    sizeMb: "1.08 MB",
    backbone: "GatedFusionMLP + Temp Scaling",
    anatomyOrRole: "Chest Vision + Text Fusion",
    dataset: "IU X-Ray Paired Studies (3,689 studies, patient split)",
    inputSpec: "Inputs: z_v (256-d), z_t (768-d), mask [m_v, m_t] · Calibrated T=0.6189",
    headlineMetric: "0.8477 ± 0.0025 AUROC",
    secondaryMetric: "+0.0229 over vision baseline (95% CI [+0.0063, +0.0412])",
    labelsCount: "14 chest logits + (gate_v, gate_t)",
    highlights: [
      "Learned sigmoid gates dynamically balance vision vs clinical text and remain strictly invariant when either modality is masked [1,0] or [0,1].",
      "Temperature scaling (T=0.6189) improved validation NLL from 0.1862 down to 0.1574 without hurting AUROC.",
      "Integrates with calibrated lab severity cues for unified risk tiering.",
    ],
    badgeCls: "bg-rose-100 text-rose-900 border-rose-200",
  },
];

const SPECIALIST_OVERVIEW_CHART = [
  { name: "Chest Fusion (5-Seed)", auroc: 0.851 },
  { name: "Chest Gated Fusion (IU)", auroc: 0.8477 },
  { name: "Chest Vision (NIH-14)", auroc: 0.8232 },
  { name: "Vision Baseline (IU)", auroc: 0.821 },
];

const IU_ABLATION_SUMMARY = [
  { config: "Text Only (BioBERT z_t)", auroc: 0.5401, delta: "Baseline text", maskSafe: "N/A" },
  { config: "Vision Baseline (CXR logits)", auroc: 0.821, delta: "Reference", maskSafe: "No" },
  { config: "Fusion (Image Only, text off)", auroc: 0.847, delta: "+0.0260", maskSafe: "Yes [1, 0]" },
  { config: "Fusion (Image + Text, exported)", auroc: 0.8477, delta: "+0.0267", maskSafe: "Yes [1, 1]" },
  { config: "5-Seed Fusion Ensemble", auroc: 0.851, delta: "+0.0300", maskSafe: "Yes" },
];

const IU_PER_LABEL_TEST = [
  { label: "Cardiomegaly (37)", pos: 37, baseline: 0.9288, imageOnly: 0.9312, both: 0.9317 },
  { label: "Effusion (28)", pos: 28, baseline: 0.9179, imageOnly: 0.9383, both: 0.9237 },
  { label: "Emphysema (45)", pos: 45, baseline: 0.7897, imageOnly: 0.8783, both: 0.8984 },
  { label: "Atelectasis (46)", pos: 46, baseline: 0.8415, imageOnly: 0.8645, both: 0.8676 },
  { label: "Consolidation (21)", pos: 21, baseline: 0.8003, imageOnly: 0.7792, both: 0.8053 },
  { label: "Fibrosis (39)", pos: 39, baseline: 0.7409, imageOnly: 0.7781, both: 0.7668 },
  { label: "Nodule (80)", pos: 80, baseline: 0.7279, imageOnly: 0.732, both: 0.7221 },
];

export function EvaluationMetricsPage() {
  const [activeTab, setActiveTab] = useState<MetricsTab>("models");

  return (
    <div className="min-h-screen bg-slate-50 px-6 py-8">
      <div className="mx-auto max-w-6xl space-y-6">
        {/* Header */}
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <div className="flex items-center gap-2">
              <BarChart2 className="h-5 w-5 text-sky-700" />
              <h1 className="text-xl font-bold text-slate-900">
                Model Architecture, Benchmarks & Ablation Report
              </h1>
            </div>
            <p className="mt-1 text-xs text-slate-600">
              Complete technical summary of the 3 deployed ONNX models (Chest CXR, BioBERT INT8,
              Gated Fusion), deterministic clinical engines, and measured benchmarks.
            </p>
          </div>

          <div className="flex items-center gap-2 text-xs">
            <Link
              to="/dashboard"
              className="rounded-lg bg-sky-700 px-3.5 py-2 font-semibold text-white hover:bg-sky-800"
            >
              Doctor Workspace
            </Link>
            <Link
              to="/"
              className="inline-flex items-center gap-1 rounded-lg border border-slate-300 bg-white px-3 py-2 font-medium text-slate-700 hover:bg-slate-50"
            >
              <ArrowLeft className="h-3.5 w-3.5" />
              Home
            </Link>
          </div>
        </div>

        {/* Summary KPI Strip */}
        <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
          <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-2xs">
            <div className="flex items-center justify-between text-[11px] font-medium text-slate-500">
              <span>Deployed ONNX Models</span>
              <Cpu className="h-4 w-4 text-sky-700" />
            </div>
            <div className="mt-1 text-2xl font-bold text-slate-900">3 Active</div>
            <p className="mt-0.5 text-[11px] text-slate-500">Zero PyTorch runtime dependencies</p>
          </div>

          <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-2xs">
            <div className="flex items-center justify-between text-[11px] font-medium text-slate-500">
              <span>Deployed Pipeline</span>
              <Eye className="h-4 w-4 text-emerald-600" />
            </div>
            <div className="mt-1 text-2xl font-bold text-slate-900">CXR + BioBERT</div>
            <p className="mt-0.5 text-[11px] text-slate-500">14 NIH Labels + Gated Fusion</p>
          </div>

          <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-2xs">
            <div className="flex items-center justify-between text-[11px] font-medium text-slate-500">
              <span>Chest Gated Fusion Gain</span>
              <GitMerge className="h-4 w-4 text-rose-600" />
            </div>
            <div className="mt-1 text-2xl font-bold text-rose-600">+0.0229 AUROC</div>
            <p className="mt-0.5 text-[11px] text-slate-500">0.8477 vs 0.8210 baseline (IU Test)</p>
          </div>

          <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-2xs">
            <div className="flex items-center justify-between text-[11px] font-medium text-slate-500">
              <span>Inference Footprint</span>
              <Layers className="h-4 w-4 text-violet-600" />
            </div>
            <div className="mt-1 text-2xl font-bold text-slate-900">~134 MB</div>
            <p className="mt-0.5 text-[11px] text-slate-500">CPU ONNX Runtime ($0 free-tier ready)</p>
          </div>
        </div>

        {/* Navigation Tabs */}
        <div className="flex flex-wrap gap-2 border-b border-slate-200 pb-3">
          {(
            [
              { id: "models", label: "Deployed 3 ONNX Models", Icon: Brain },
              { id: "ablation", label: "IU Gated Fusion Ablations", Icon: BarChart2 },
              { id: "architecture", label: "System Architecture & Deterministic Stack", Icon: Activity },
            ] as const
          ).map(({ id, label, Icon }) => (
            <button
              key={id}
              type="button"
              onClick={() => setActiveTab(id)}
              className={`inline-flex items-center gap-1.5 rounded-lg px-3.5 py-2 text-xs font-semibold transition ${
                activeTab === id
                  ? "bg-slate-900 text-white shadow-xs"
                  : "bg-white text-slate-700 border border-slate-200 hover:bg-slate-100"
              }`}
            >
              <Icon className="h-3.5 w-3.5" />
              <span>{label}</span>
            </button>
          ))}
        </div>

        {/* TAB 1: Deployed 3 ONNX Models */}
        {activeTab === "models" && (
          <div className="space-y-6">
            <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-2xs">
              <h2 className="mb-1 text-sm font-semibold text-slate-900">
                Chest Vision vs Gated Fusion AUROC Overview
              </h2>
              <p className="mb-4 text-[11px] text-slate-500">
                Comparison of Chest DenseNet121 (NIH ChestX-ray14 14-label macro-AUROC and IU
                X-ray baseline) against missingness-invariant Gated Fusion on IU X-ray paired
                studies.
              </p>
              <div className="h-64 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={SPECIALIST_OVERVIEW_CHART}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                    <XAxis dataKey="name" tick={{ fontSize: 11 }} />
                    <YAxis domain={[0.5, 1.0]} tick={{ fontSize: 11 }} />
                    <Tooltip />
                    <Legend />
                    <Bar dataKey="auroc" name="Held-Out Test AUROC" fill="#0369a1" radius={[4, 4, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
              {DEPLOYED_MODELS.map((m) => (
                <article
                  key={m.id}
                  className="flex flex-col justify-between rounded-xl border border-slate-200 bg-white p-5 shadow-2xs"
                >
                  <div className="space-y-3">
                    <div className="flex flex-wrap items-start justify-between gap-2">
                      <div>
                        <span className={`inline-block rounded-full border px-2.5 py-0.5 text-[10px] font-bold ${m.badgeCls}`}>
                          {m.anatomyOrRole}
                        </span>
                        <h3 className="mt-1.5 text-sm font-bold text-slate-900">{m.name}</h3>
                        <p className="text-[11px] text-slate-500">
                          <code className="rounded bg-slate-100 px-1 py-0.5 text-slate-800">
                            {m.file}
                          </code>{" "}
                          · {m.sizeMb} · {m.backbone}
                        </p>
                      </div>
                      <div className="text-right">
                        <div className="rounded-lg bg-slate-900 px-2.5 py-1 text-xs font-bold text-white">
                          {m.headlineMetric}
                        </div>
                        <div className="mt-1 text-[10px] font-medium text-slate-500">
                          {m.labelsCount}
                        </div>
                      </div>
                    </div>

                    <div className="grid grid-cols-1 gap-1.5 rounded-lg bg-slate-50 p-3 text-[11px] text-slate-700">
                      <div>
                        <span className="font-semibold text-slate-900">Dataset:</span> {m.dataset}
                      </div>
                      <div>
                        <span className="font-semibold text-slate-900">Preprocessing:</span> {m.inputSpec}
                      </div>
                      <div>
                        <span className="font-semibold text-slate-900">Extra Metrics:</span> {m.secondaryMetric}
                      </div>
                    </div>

                    <ul className="list-disc space-y-1 pl-4 text-xs text-slate-700">
                      {m.highlights.map((h) => (
                        <li key={h}>{h}</li>
                      ))}
                    </ul>
                  </div>
                </article>
              ))}
            </div>
          </div>
        )}

        {/* TAB 2: IU Gated Fusion Ablations */}
        {activeTab === "ablation" && (
          <div className="space-y-6">
            <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-2xs">
              <h2 className="mb-1 text-sm font-semibold text-slate-900">
                IU X-Ray Test Ablation (&ge; 20 Positives, 7 Pathologies)
              </h2>
              <p className="mb-4 text-xs text-slate-600">
                Real external evaluation comparing Vision-Only logits against missingness-invariant
                Gated Fusion (<code className="rounded bg-slate-100 px-1">04_train_gated_fusion.ipynb</code>).
                Fusion improves macro-AUROC from <strong>0.8210</strong> to <strong>0.8477</strong>{" "}
                (paired bootstrap gain +0.0229, 95% CI [+0.0063, +0.0412]).
              </p>

              <div className="h-72 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={IU_PER_LABEL_TEST}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                    <XAxis dataKey="label" tick={{ fontSize: 11 }} />
                    <YAxis domain={[0.6, 1.0]} tick={{ fontSize: 11 }} />
                    <Tooltip />
                    <Legend />
                    <Bar dataKey="baseline" name="Vision Baseline" fill="#64748b" radius={[4, 4, 0, 0]} />
                    <Bar dataKey="imageOnly" name="Fusion (Image Only)" fill="#0284c7" radius={[4, 4, 0, 0]} />
                    <Bar dataKey="both" name="Fusion (Image + Text)" fill="#059669" radius={[4, 4, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
              <div className="overflow-x-auto rounded-xl border border-slate-200 bg-white p-5 shadow-2xs">
                <h3 className="mb-3 text-sm font-semibold text-slate-900">
                  Modality Ablation Summary (IU Test)
                </h3>
                <table className="w-full text-left text-xs">
                  <thead>
                    <tr className="border-b border-slate-200 text-slate-500">
                      <th className="py-2 pr-3 font-medium">Configuration</th>
                      <th className="py-2 pr-3 font-medium">Macro AUROC</th>
                      <th className="py-2 pr-3 font-medium">vs Baseline</th>
                      <th className="py-2 font-medium">Mask Safe</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {IU_ABLATION_SUMMARY.map((row) => (
                      <tr key={row.config}>
                        <td className="py-2.5 pr-3 font-semibold text-slate-900">{row.config}</td>
                        <td className="py-2.5 pr-3 font-bold text-sky-800">{row.auroc.toFixed(4)}</td>
                        <td className="py-2.5 pr-3 text-emerald-700 font-medium">{row.delta}</td>
                        <td className="py-2.5 text-slate-600">{row.maskSafe}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>

              <div className="overflow-x-auto rounded-xl border border-slate-200 bg-white p-5 shadow-2xs">
                <h3 className="mb-3 text-sm font-semibold text-slate-900">
                  Per-Label IU Test AUROC Breakdown
                </h3>
                <table className="w-full text-left text-xs">
                  <thead>
                    <tr className="border-b border-slate-200 text-slate-500">
                      <th className="py-2 pr-3 font-medium">Label (Positives)</th>
                      <th className="py-2 pr-3 font-medium">Baseline</th>
                      <th className="py-2 pr-3 font-medium">Image Only</th>
                      <th className="py-2 font-medium">Image + Text</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {IU_PER_LABEL_TEST.map((row) => (
                      <tr key={row.label}>
                        <td className="py-2 pr-3 font-semibold text-slate-900">{row.label}</td>
                        <td className="py-2 pr-3 text-slate-600">{row.baseline.toFixed(4)}</td>
                        <td className="py-2 pr-3 text-sky-700 font-medium">{row.imageOnly.toFixed(4)}</td>
                        <td className="py-2 font-bold text-emerald-700">{row.both.toFixed(4)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </div>
        )}

        {/* TAB 3: End-to-End Architecture & Deterministic Stack */}
        {activeTab === "architecture" && (
          <div className="space-y-6">
            <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
              {[
                {
                  step: "Stage 1 · Ingestion & Isolation",
                  Icon: ShieldCheck,
                  desc: "FastAPI Gateway authenticates doctors via JWT, scopes every Patient/CaseRun/Lab record by doctor_id in PostgreSQL/SQLite, and routes uploads concurrently to AI Engine.",
                },
                {
                  step: "Stage 2 · Deterministic Lab Engine",
                  Icon: FlaskConical,
                  desc: "PyMuPDF coordinate extraction + RapidOCR ONNX fallback repairs OCR digits, converts Indian units (lakhs/cumm, cells/cumm), and flags age/sex thresholds with zero LLM math.",
                },
                {
                  step: "Stage 3 · Chest X-Ray Vision",
                  Icon: Eye,
                  desc: "Preprocesses Chest X-rays (320px aspect-pad, no CLAHE, 3-view TTA) through DenseNet121 ONNX, returning 14 pathology scores, capped thresholds, 256-d embeddings, and Grad-CAM PNGs.",
                },
                {
                  step: "Stage 4 · BioBERT + Qdrant RAG",
                  Icon: Database,
                  desc: "Frozen INT8 BioBERT encodes OPD notes into 768-d vectors, detects present vs negated symptoms, and retrieves prior visit notes & WHO/ICMR guidelines strictly filtered by doctor_id + patient_id.",
                },
                {
                  step: "Stage 5 · Longitudinal Diff + Fusion",
                  Icon: GitMerge,
                  desc: "Same-anatomy prior X-rays & lab visits are classified into Red (Worsened/New), Amber (Persistent), or Green (Improved/Resolved). Chest cases fuse z_v + z_t via gated_fusion.onnx (T=0.6189).",
                },
                {
                  step: "Stage 6 · Grounded Brief & Audit",
                  Icon: FileText,
                  desc: "Gemini 2.5 Flash (with Groq & offline Jinja2 fallback) formats strict JSON clinical summaries citing [Lab PDF p.N], X-Ray, and Note sources. Doctor Approve/Edit/Flag saves immutable audit_logs.",
                },
              ].map((card) => {
                const CardIcon = card.Icon;
                return (
                  <div
                    key={card.step}
                    className="rounded-xl border border-slate-200 bg-white p-4 shadow-2xs"
                  >
                    <div className="flex items-center gap-2 text-xs font-bold text-sky-800">
                      <CardIcon className="h-4 w-4" />
                      <span>{card.step}</span>
                    </div>
                    <p className="mt-2 text-xs leading-relaxed text-slate-600">{card.desc}</p>
                  </div>
                );
              })}
            </div>

            <div className="rounded-xl border border-emerald-200 bg-emerald-50/50 p-5 text-xs text-slate-700">
              <div className="mb-2 flex items-center gap-2 font-bold text-emerald-900">
                <CheckCircle2 className="h-4 w-4" />
                <span>Key Safety & Academic Attribution Notes</span>
              </div>
              <ul className="list-disc space-y-1 pl-5">
                <li>
                  <strong>Attribution:</strong> Base NIH ChestX-ray14 DenseNet121 weights were
                  trained on public NIH data by a collaborator and reproduced locally to 0.8232
                  AUROC; the 256-d chest embedding head, IU zero-shot/gated fusion pipeline,
                  deterministic lab/diff engines, and full-stack application were built and
                  integrated in this project.
                </li>
                <li>
                  <strong>Zero LLM Hallucination Guardrail:</strong> Numerical lab values, reference
                  flags, risk calibration, and Red/Amber/Green comparisons never touch an LLM—only
                  pre-verified facts and allowed citation tags are passed to Gemini/Groq/Jinja2.
                </li>
              </ul>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
