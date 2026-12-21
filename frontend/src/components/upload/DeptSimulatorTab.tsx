import React, { useEffect, useState } from "react";
import { Building2, Play } from "lucide-react";
import { listSimulatorPresets, triggerSimulatorIngest } from "../../api/cases";
import type { Sex, SimulatorPreset } from "../../types/clinical";

interface DeptSimulatorTabProps {
  onCaseCreated: (caseId: string) => void;
}

export function DeptSimulatorTab({ onCaseCreated }: DeptSimulatorTabProps) {
  const [presets, setPresets] = useState<SimulatorPreset[]>([]);
  const [presetId, setPresetId] = useState("respiratory_deterioration");
  const [mrn, setMrn] = useState("OPD-2025-01");
  const [patientName, setPatientName] = useState("Aarav Kulkarni");
  const [age, setAge] = useState("54");
  const [sex, setSex] = useState<Sex>("male");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    listSimulatorPresets()
      .then((items) => {
        setPresets(items);
        if (items.length > 0) setPresetId(items[0].preset_id);
      })
      .catch(() => undefined);
  }, []);

  const handleSimulate = async (e: React.FormEvent) => {
    e.preventDefault();
    setBusy(true);
    setError(null);
    try {
      const res = await triggerSimulatorIngest({
        mrn,
        patient_name: patientName,
        age: age ? parseInt(age, 10) : undefined,
        sex,
        preset_id: presetId,
        sync: true,
      });
      onCaseCreated(res.case_run.id);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Simulator ingest failed.");
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-2xs">
      <div className="mb-3 flex items-center gap-2">
        <Building2 className="h-4 w-4 text-sky-700" />
        <h3 className="text-sm font-semibold text-slate-900">
          Hospital HMS / RIS-PACS / LIS Auto-Routing Simulator (1-Click Demo)
        </h3>
      </div>
      <p className="mb-4 text-xs text-slate-600">
        Simulates automated department webhooks pushing patient registration, Lab PDF, and
        Chest X-Ray straight to your doctor queue. Run twice with the same MRN using different
        presets to demonstrate Red/Amber/Green longitudinal diffs!
      </p>

      <form onSubmit={handleSimulate} className="grid grid-cols-1 gap-3 text-xs md:grid-cols-5">
        <input
          type="text"
          value={mrn}
          onChange={(e) => setMrn(e.target.value)}
          placeholder="MRN (e.g. OPD-101)"
          required
          className="rounded-lg border border-slate-300 px-3 py-2"
        />
        <input
          type="text"
          value={patientName}
          onChange={(e) => setPatientName(e.target.value)}
          placeholder="Patient Name"
          required
          className="rounded-lg border border-slate-300 px-3 py-2"
        />
        <div className="flex gap-2">
          <input
            type="number"
            min={0}
            max={120}
            value={age}
            onChange={(e) => setAge(e.target.value)}
            placeholder="Age"
            className="w-20 rounded-lg border border-slate-300 px-2.5 py-2"
          />
          <select
            value={sex}
            onChange={(e) => setSex(e.target.value as Sex)}
            className="flex-1 rounded-lg border border-slate-300 px-2 py-2"
          >
            <option value="male">Male</option>
            <option value="female">Female</option>
            <option value="unknown">Unknown</option>
          </select>
        </div>
        <select
          value={presetId}
          onChange={(e) => setPresetId(e.target.value)}
          className="rounded-lg border border-slate-300 px-2.5 py-2"
        >
          {presets.length > 0 ? (
            presets.map((p) => (
              <option key={p.preset_id} value={p.preset_id}>
                {p.title}
              </option>
            ))
          ) : (
            <>
              <option value="respiratory_deterioration">Acute Cardiopulmonary Deterioration</option>
              <option value="pneumonia_recovery">Improving Pneumonia Follow-Up</option>
              <option value="diabetes_renal">Uncontrolled Diabetes & Renal Alert</option>
            </>
          )}
        </select>

        <button
          type="submit"
          disabled={busy}
          className="inline-flex items-center justify-center gap-1.5 rounded-lg bg-sky-700 px-4 py-2 font-semibold text-white hover:bg-sky-800 disabled:opacity-50"
        >
          <Play className="h-3.5 w-3.5" />
          {busy ? "Routing..." : "Simulate Visit"}
        </button>
      </form>

      {error && (
        <div className="mt-3 rounded-lg bg-rose-50 px-3 py-2 text-xs text-rose-700">{error}</div>
      )}
    </div>
  );
}
