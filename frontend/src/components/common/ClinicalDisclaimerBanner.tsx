import { ShieldAlert } from "lucide-react";

export function ClinicalDisclaimerBanner() {
  return (
    <div
      role="alert"
      className="flex items-start gap-3 rounded-lg border border-amber-300 bg-amber-50 px-4 py-2.5 text-xs text-amber-950 shadow-xs"
    >
      <ShieldAlert className="mt-0.5 h-4 w-4 shrink-0 text-amber-700" />
      <p>
        <span className="font-semibold">Assistive Clinical Decision Support Only:</span>{" "}
        Lab flags are rule-based and X-ray Grad-CAM overlays are visual region-of-interest cues only.
        All findings require independent clinician review and sign-off before clinical action.
      </p>
    </div>
  );
}
