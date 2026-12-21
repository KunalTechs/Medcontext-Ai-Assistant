import { FileText, Image as ImageIcon, NotebookText, BookOpen } from "lucide-react";

interface CitationBadgeProps {
  label: string;
  onClick?: () => void;
}

export function CitationBadge({ label, onClick }: CitationBadgeProps) {
  const lower = label.toLowerCase();
  const Icon = lower.includes("lab")
    ? FileText
    : lower.includes("x-ray") || lower.includes("cxr")
    ? ImageIcon
    : lower.includes("guideline")
    ? BookOpen
    : NotebookText;

  return (
    <button
      type="button"
      onClick={onClick}
      className="inline-flex items-center gap-1 rounded-md border border-sky-200 bg-sky-50 px-2 py-0.5 text-xs font-medium text-sky-800 transition hover:bg-sky-100"
      title={`Inspect source ${label}`}
    >
      <Icon className="h-3 w-3" />
      <span>{label}</span>
    </button>
  );
}
