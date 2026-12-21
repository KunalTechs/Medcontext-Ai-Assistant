import React, { useEffect, useMemo, useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import {
  Activity,
  AlertTriangle,
  ChevronDown,
  ChevronUp,
  Cpu,
  FileCheck2,
  FlaskConical,
  LogOut,
  Plus,
  Search,
  Sparkles,
  Trash2,
  UserPlus,
  Users,
  X,
} from "lucide-react";
import { listCases } from "../api/cases";
import { createPatient, deletePatient, listPatients } from "../api/patients";
import { ClinicalDisclaimerBanner } from "../components/common/ClinicalDisclaimerBanner";
import { CaseUploadModal } from "../components/upload/CaseUploadModal";
import { DeptSimulatorTab } from "../components/upload/DeptSimulatorTab";
import { useAuth } from "../context/AuthContext";
import type { CaseStatusResponse, Patient, Sex } from "../types/clinical";

type QueueRiskFilter = "all" | "high" | "low";

function riskPillMeta(score: number | null) {
  if (score == null) {
    return { label: "—", cls: "bg-slate-100 text-slate-600" };
  }
  const pct = (score * 100).toFixed(0);
  if (score >= 0.85) {
    return { label: `${pct}% CRITICAL`, cls: "bg-rose-600 text-white" };
  }
  if (score >= 0.6) {
    return { label: `${pct}% HIGH`, cls: "bg-amber-100 text-amber-900 border border-amber-300" };
  }
  if (score >= 0.3) {
    return { label: `${pct}% MODERATE`, cls: "bg-sky-100 text-sky-900 border border-sky-200" };
  }
  return { label: `${pct}% LOW`, cls: "bg-emerald-50 text-emerald-800 border border-emerald-200" };
}

function statusPillStyle(status: string): string {
  switch (status.toUpperCase()) {
    case "COMPLETED":
      return "bg-emerald-50 text-emerald-800 border border-emerald-200";
    case "PARTIAL_SUCCESS":
      return "bg-amber-50 text-amber-800 border border-amber-200";
    case "FAILED":
      return "bg-rose-50 text-rose-800 border border-rose-200";
    default:
      return "bg-sky-50 text-sky-800 border border-sky-200";
  }
}

export function DoctorDashboard() {
  const { doctor, logout } = useAuth();
  const navigate = useNavigate();

  const [patients, setPatients] = useState<Patient[]>([]);
  const [cases, setCases] = useState<CaseStatusResponse[]>([]);
  const [search, setSearch] = useState("");
  const [selectedPatientId, setSelectedPatientId] = useState<string>("");
  const [riskFilter, setRiskFilter] = useState<QueueRiskFilter>("all");
  const [simulatorOpen, setSimulatorOpen] = useState(false);
  const [uploadOpen, setUploadOpen] = useState(false);

  // Quick patient creation state
  const [newName, setNewName] = useState("");
  const [newMrn, setNewMrn] = useState("");
  const [newAge, setNewAge] = useState("");
  const [newSex, setNewSex] = useState<Sex>("unknown");
  const [creatingPatient, setCreatingPatient] = useState(false);
  const [patientToDelete, setPatientToDelete] = useState<Patient | null>(null);
  const [deletingPatient, setDeletingPatient] = useState(false);
  const [deleteError, setDeleteError] = useState<string | null>(null);

  const loadData = async (q?: string) => {
    const [patList, caseList] = await Promise.all([listPatients(q), listCases()]);
    setPatients(patList);
    setCases(caseList);
    if (patList.length === 0) {
      setSimulatorOpen(true);
    }
  };

  useEffect(() => {
    loadData().catch(() => undefined);
  }, []);

  const handleSearch = (e: React.FormEvent) => {
    e.preventDefault();
    loadData(search).catch(() => undefined);
  };

  const handleCreatePatient = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!newName.trim()) return;
    setCreatingPatient(true);
    try {
      const created = await createPatient({
        full_name: newName.trim(),
        mrn: newMrn.trim() || undefined,
        age: newAge ? parseInt(newAge, 10) : undefined,
        sex: newSex,
      });
      setNewName("");
      setNewMrn("");
      setNewAge("");
      setSelectedPatientId(created.id);
      await loadData(search);
    } finally {
      setCreatingPatient(false);
    }
  };

  const handleConfirmDeletePatient = async () => {
    if (!patientToDelete) return;
    setDeletingPatient(true);
    setDeleteError(null);
    try {
      await deletePatient(patientToDelete.id);
      if (selectedPatientId === patientToDelete.id) {
        setSelectedPatientId("");
      }
      setPatientToDelete(null);
      await loadData(search);
    } catch (err) {
      setDeleteError(err instanceof Error ? err.message : "Failed to delete patient.");
    } finally {
      setDeletingPatient(false);
    }
  };

  const patientNameMap = useMemo(
    () => Object.fromEntries(patients.map((p) => [p.id, p.full_name])),
    [patients]
  );

  const visitCountByPatient = useMemo(() => {
    const counts: Record<string, number> = {};
    for (const c of cases) {
      counts[c.patient_id] = (counts[c.patient_id] || 0) + 1;
    }
    return counts;
  }, [cases]);

  const highRiskCount = useMemo(
    () => cases.filter((c) => c.risk_score != null && c.risk_score >= 0.6).length,
    [cases]
  );

  const filteredCases = useMemo(() => {
    return cases.filter((c) => {
      if (selectedPatientId && c.patient_id !== selectedPatientId) return false;
      if (riskFilter === "high" && (c.risk_score == null || c.risk_score < 0.6)) return false;
      if (riskFilter === "low" && c.risk_score != null && c.risk_score >= 0.6) return false;
      return true;
    });
  }, [cases, selectedPatientId, riskFilter]);

  const activePatientName = selectedPatientId ? patientNameMap[selectedPatientId] : null;

  return (
    <div className="min-h-screen bg-slate-50">
      <header className="border-b border-slate-200 bg-white">
        <div className="mx-auto flex max-w-6xl flex-wrap items-center justify-between gap-3 px-6 py-4">
          <div className="flex items-center gap-2 font-bold text-slate-900">
            <Activity className="h-5 w-5 text-sky-700" />
            <span>MedContext AI</span>
            <span className="rounded bg-sky-50 px-2 py-0.5 text-xs font-medium text-sky-800">
              {doctor?.full_name} ({doctor?.account_tier})
            </span>
          </div>

          <div className="flex flex-wrap items-center gap-2.5 text-xs">
            <Link to="/metrics" className="font-medium text-slate-600 hover:text-sky-700">
              Ablation Metrics
            </Link>
            <button
              type="button"
              onClick={() => setSimulatorOpen((v) => !v)}
              className="inline-flex items-center gap-1 rounded-lg border border-slate-300 bg-white px-3 py-2 font-medium text-slate-700 hover:bg-slate-50"
            >
              <Sparkles className="h-3.5 w-3.5 text-sky-700" />
              <span>Demo Simulator</span>
              {simulatorOpen ? <ChevronUp className="h-3.5 w-3.5" /> : <ChevronDown className="h-3.5 w-3.5" />}
            </button>
            <button
              type="button"
              onClick={() => setUploadOpen(true)}
              disabled={patients.length === 0}
              className="inline-flex items-center gap-1.5 rounded-lg bg-sky-700 px-3.5 py-2 font-semibold text-white hover:bg-sky-800 disabled:opacity-50"
            >
              <Plus className="h-3.5 w-3.5" />
              {activePatientName ? `Upload for ${activePatientName.split(" ")[0]}` : "New Case Upload"}
            </button>
            <button
              type="button"
              onClick={logout}
              className="inline-flex items-center gap-1 rounded-lg border border-slate-300 px-3 py-2 font-medium text-slate-700 hover:bg-slate-50"
            >
              <LogOut className="h-3.5 w-3.5" />
              Sign Out
            </button>
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-6xl space-y-5 px-6 py-5">
        <ClinicalDisclaimerBanner />

        {/* Clinical Command Center KPI Strip */}
        <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
          <div className="rounded-xl border border-slate-200 bg-white p-3.5 shadow-2xs">
            <div className="flex items-center justify-between text-[11px] font-medium text-slate-500">
              <span>Registered Patients</span>
              <Users className="h-4 w-4 text-sky-700" />
            </div>
            <div className="mt-1 text-2xl font-bold text-slate-900">{patients.length}</div>
          </div>

          <div className="rounded-xl border border-slate-200 bg-white p-3.5 shadow-2xs">
            <div className="flex items-center justify-between text-[11px] font-medium text-slate-500">
              <span>Multimodal Case Runs</span>
              <FileCheck2 className="h-4 w-4 text-violet-600" />
            </div>
            <div className="mt-1 text-2xl font-bold text-slate-900">{cases.length}</div>
          </div>

          <div className="rounded-xl border border-slate-200 bg-white p-3.5 shadow-2xs">
            <div className="flex items-center justify-between text-[11px] font-medium text-slate-500">
              <span>High / Critical Risk (&ge;60%)</span>
              <AlertTriangle className={`h-4 w-4 ${highRiskCount > 0 ? "text-rose-600" : "text-slate-400"}`} />
            </div>
            <div className={`mt-1 text-2xl font-bold ${highRiskCount > 0 ? "text-rose-600" : "text-slate-900"}`}>
              {highRiskCount}
            </div>
          </div>

          <div className="rounded-xl border border-slate-200 bg-white p-3.5 shadow-2xs">
            <div className="flex items-center justify-between text-[11px] font-medium text-slate-500">
              <span>Active ONNX Stack</span>
              <Cpu className="h-4 w-4 text-emerald-600" />
            </div>
            <div className="mt-1.5 flex flex-wrap gap-1 text-[10px] font-semibold">
              {["Chest CXR (14)", "BioBERT INT8", "Gated Fusion"].map((m) => (
                <span key={m} className="rounded bg-emerald-50 px-1.5 py-0.5 text-emerald-800 border border-emerald-200">
                  {m}
                </span>
              ))}
            </div>
          </div>
        </div>

        {simulatorOpen && (
          <DeptSimulatorTab onCaseCreated={(caseId) => navigate(`/cases/${caseId}`)} />
        )}

        <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
          {/* Patient Queue */}
          <section className="rounded-xl border border-slate-200 bg-white p-4 shadow-2xs lg:col-span-1">
            <div className="mb-3 flex items-center justify-between">
              <h2 className="text-sm font-semibold text-slate-900">
                My Patients ({patients.length})
              </h2>
              {selectedPatientId && (
                <button
                  type="button"
                  onClick={() => setSelectedPatientId("")}
                  className="text-[11px] font-medium text-sky-700 hover:underline"
                >
                  Show all
                </button>
              )}
            </div>

            <form onSubmit={handleSearch} className="mb-3 flex gap-2 text-xs">
              <input
                type="text"
                value={search}
                onChange={(e) => setSearch(e.target.value)}
                placeholder="Search name or MRN..."
                className="flex-1 rounded-lg border border-slate-300 px-2.5 py-1.5 focus:border-sky-600 focus:outline-none"
              />
              <button
                type="submit"
                className="rounded-lg border border-slate-300 px-2.5 py-1.5 text-slate-700 hover:bg-slate-50"
              >
                <Search className="h-3.5 w-3.5" />
              </button>
            </form>

            <form
              onSubmit={handleCreatePatient}
              className="mb-4 space-y-2 rounded-lg border border-slate-200 bg-slate-50 p-3 text-xs"
            >
              <div className="flex items-center gap-1.5 font-semibold text-slate-700">
                <UserPlus className="h-3.5 w-3.5" />
                <span>Quick Add Patient</span>
              </div>
              <input
                type="text"
                value={newName}
                onChange={(e) => setNewName(e.target.value)}
                placeholder="Full name"
                required
                className="w-full rounded border border-slate-300 bg-white px-2.5 py-1.5"
              />
              <div className="flex gap-1.5">
                <input
                  type="text"
                  value={newMrn}
                  onChange={(e) => setNewMrn(e.target.value)}
                  placeholder="MRN"
                  className="w-24 rounded border border-slate-300 bg-white px-2 py-1.5"
                />
                <input
                  type="number"
                  value={newAge}
                  onChange={(e) => setNewAge(e.target.value)}
                  placeholder="Age"
                  className="w-16 rounded border border-slate-300 bg-white px-2 py-1.5"
                />
                <select
                  value={newSex}
                  onChange={(e) => setNewSex(e.target.value as Sex)}
                  className="flex-1 rounded border border-slate-300 bg-white px-2 py-1.5"
                >
                  <option value="unknown">Sex</option>
                  <option value="male">Male</option>
                  <option value="female">Female</option>
                </select>
              </div>
              <button
                type="submit"
                disabled={creatingPatient}
                className="w-full rounded bg-slate-900 py-1.5 font-semibold text-white hover:bg-slate-800"
              >
                Add Patient
              </button>
            </form>

            <ul className="max-h-80 space-y-1.5 overflow-y-auto text-xs">
              {patients.map((p) => {
                const isSelected = selectedPatientId === p.id;
                const vCount = visitCountByPatient[p.id] || 0;
                return (
                  <li
                    key={p.id}
                    onClick={() => setSelectedPatientId(isSelected ? "" : p.id)}
                    className={`flex cursor-pointer items-center justify-between gap-2 rounded-lg border px-3 py-2 transition ${
                      isSelected
                        ? "border-sky-500 bg-sky-50/70"
                        : "border-slate-100 hover:bg-slate-50"
                    }`}
                  >
                    <div className="min-w-0">
                      <div className="flex items-center gap-1.5">
                        <span className="truncate font-semibold text-slate-900">{p.full_name}</span>
                        <span className="rounded-full bg-slate-100 px-1.5 py-0.5 text-[10px] font-medium text-slate-600">
                          {vCount} {vCount === 1 ? "visit" : "visits"}
                        </span>
                      </div>
                      <div className="text-[11px] text-slate-500">
                        {p.mrn || "No MRN"} · {p.age ? `${p.age}y` : "Age —"} · {p.sex}
                      </div>
                    </div>

                    <div className="flex shrink-0 items-center gap-1">
                      <button
                        type="button"
                        title={`New case upload for ${p.full_name}`}
                        onClick={(e) => {
                          e.stopPropagation();
                          setSelectedPatientId(p.id);
                          setUploadOpen(true);
                        }}
                        className="rounded-md border border-slate-200 bg-white px-2 py-1 text-[10px] font-semibold text-sky-700 hover:bg-sky-50"
                      >
                        + Upload
                      </button>
                      <button
                        type="button"
                        title={`Delete ${p.full_name} and all visit history`}
                        onClick={(e) => {
                          e.stopPropagation();
                          setDeleteError(null);
                          setPatientToDelete(p);
                        }}
                        className="rounded-md border border-slate-200 bg-white p-1 text-slate-500 hover:border-rose-200 hover:bg-rose-50 hover:text-rose-700"
                      >
                        <Trash2 className="h-3.5 w-3.5" />
                      </button>
                    </div>
                  </li>
                );
              })}
            </ul>
          </section>

          {/* Recent Case Runs */}
          <section className="rounded-xl border border-slate-200 bg-white p-4 shadow-2xs lg:col-span-2">
            <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
              <div className="flex flex-wrap items-center gap-2">
                <h2 className="text-sm font-semibold text-slate-900">
                  Recent Multimodal Case Runs ({filteredCases.length})
                </h2>
                {activePatientName && (
                  <button
                    type="button"
                    onClick={() => setSelectedPatientId("")}
                    className="inline-flex items-center gap-1 rounded-full bg-sky-100 px-2.5 py-0.5 text-[11px] font-semibold text-sky-900 hover:bg-sky-200"
                  >
                    <span>Patient: {activePatientName}</span>
                    <X className="h-3 w-3" />
                  </button>
                )}
              </div>

              <div className="flex items-center gap-1">
                {(
                  [
                    { id: "all", label: "All" },
                    { id: "high", label: "High/Critical" },
                    { id: "low", label: "Moderate/Low" },
                  ] as const
                ).map((tab) => (
                  <button
                    key={tab.id}
                    type="button"
                    onClick={() => setRiskFilter(tab.id)}
                    className={`rounded-full px-2.5 py-0.5 text-[11px] font-semibold transition ${
                      riskFilter === tab.id
                        ? "bg-slate-900 text-white"
                        : "bg-slate-100 text-slate-600 hover:bg-slate-200"
                    }`}
                  >
                    {tab.label}
                  </button>
                ))}
              </div>
            </div>

            {filteredCases.length === 0 ? (
              <div className="rounded-lg border border-dashed border-slate-300 py-12 text-center text-xs text-slate-500">
                {cases.length === 0
                  ? 'No case runs yet. Open "Demo Simulator" above or click "New Case Upload".'
                  : "No case runs match the selected patient or risk filter."}
              </div>
            ) : (
              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead>
                    <tr className="border-b border-slate-200 text-[11px] text-slate-500">
                      <th className="py-2 pr-3 font-medium">Patient</th>
                      <th className="py-2 pr-3 font-medium">Visit Date</th>
                      <th className="py-2 pr-3 font-medium">Modalities</th>
                      <th className="py-2 pr-3 font-medium">Risk Tier</th>
                      <th className="py-2 pr-3 font-medium">Status</th>
                      <th className="py-2 font-medium">Workspace</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {filteredCases.map((c) => {
                      const pill = riskPillMeta(c.risk_score);
                      return (
                        <tr
                          key={c.id}
                          onClick={() => navigate(`/cases/${c.id}`)}
                          className="cursor-pointer transition hover:bg-slate-50"
                        >
                          <td className="py-2.5 pr-3 font-semibold text-slate-900">
                            {patientNameMap[c.patient_id] || c.patient_id.slice(0, 8)}
                          </td>
                          <td className="py-2.5 pr-3 text-slate-600">
                            {new Date(c.visit_date).toLocaleString()}
                          </td>
                          <td className="py-2.5 pr-3">
                            <div className="flex gap-1 text-[10px] font-semibold">
                              {c.has_labs && (
                                <span className="inline-flex items-center gap-0.5 rounded bg-violet-100 px-1.5 py-0.5 text-violet-800">
                                  <FlaskConical className="h-2.5 w-2.5" />
                                  Labs
                                </span>
                              )}
                              {c.has_vision && (
                                <span className="rounded bg-sky-100 px-1.5 py-0.5 text-sky-800">
                                  X-Ray
                                </span>
                              )}
                              {c.has_notes && (
                                <span className="rounded bg-teal-100 px-1.5 py-0.5 text-teal-800">
                                  Notes
                                </span>
                              )}
                            </div>
                          </td>
                          <td className="py-2.5 pr-3">
                            <span className={`inline-block rounded-full px-2 py-0.5 text-[10px] font-bold ${pill.cls}`}>
                              {pill.label}
                            </span>
                          </td>
                          <td className="py-2.5 pr-3">
                            <span className={`rounded px-2 py-0.5 text-[10px] font-semibold ${statusPillStyle(c.status)}`}>
                              {c.status}
                            </span>
                          </td>
                          <td className="py-2.5" onClick={(e) => e.stopPropagation()}>
                            <Link
                              to={`/cases/${c.id}`}
                              className="font-semibold text-sky-700 hover:underline"
                            >
                              Open Review →
                            </Link>
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            )}
          </section>
        </div>
      </main>

      <CaseUploadModal
        open={uploadOpen}
        patients={patients}
        defaultPatientId={selectedPatientId || undefined}
        onClose={() => setUploadOpen(false)}
        onCompleted={(caseId) => {
          setUploadOpen(false);
          navigate(`/cases/${caseId}`);
        }}
      />

      {patientToDelete && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/50 p-4">
          <div className="w-full max-w-md rounded-2xl bg-white p-5 shadow-xl">
            <div className="flex items-start gap-3">
              <div className="rounded-full bg-rose-100 p-2 text-rose-700">
                <AlertTriangle className="h-5 w-5" />
              </div>
              <div className="flex-1 text-xs">
                <h3 className="text-sm font-bold text-slate-900">
                  Delete Patient & All Visit History?
                </h3>
                <p className="mt-1.5 leading-relaxed text-slate-600">
                  This will permanently remove{" "}
                  <strong className="text-slate-900">{patientToDelete.full_name}</strong>{" "}
                  ({visitCountByPatient[patientToDelete.id] || 0} visit record
                  {(visitCountByPatient[patientToDelete.id] || 0) === 1 ? "" : "s"}), including
                  stored X-rays, Grad-CAM overlays, lab reports, biomarker history, audit logs, and
                  Qdrant note embeddings.
                </p>

                {deleteError && (
                  <div className="mt-2 rounded bg-rose-50 px-2.5 py-1.5 text-rose-700">
                    {deleteError}
                  </div>
                )}

                <div className="mt-4 flex justify-end gap-2">
                  <button
                    type="button"
                    disabled={deletingPatient}
                    onClick={() => setPatientToDelete(null)}
                    className="rounded-lg border border-slate-300 px-3.5 py-1.5 font-semibold text-slate-700 hover:bg-slate-50"
                  >
                    Cancel
                  </button>
                  <button
                    type="button"
                    disabled={deletingPatient}
                    onClick={handleConfirmDeletePatient}
                    className="rounded-lg bg-rose-600 px-3.5 py-1.5 font-semibold text-white hover:bg-rose-700 disabled:opacity-50"
                  >
                    {deletingPatient ? "Deleting..." : "Delete Permanently"}
                  </button>
                </div>
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
