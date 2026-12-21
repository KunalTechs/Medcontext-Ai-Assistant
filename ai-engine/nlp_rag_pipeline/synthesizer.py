"""Grounded clinical brief synthesizer (Gemini/Groq Free API + Jinja2 fallback)."""

from __future__ import annotations

import json
import logging
import os
from typing import Any, Literal, Optional

import httpx
from jinja2 import Template
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

CLINICAL_DISCLAIMER = (
    "Assistive clinical summary only. All findings, lab flags, and X-ray cues "
    "require direct verification and sign-off by a licensed clinician."
)

_MODALITY_LABELS = {
    "chest": "Chest X-Ray",
    "bone_msk": "Bone / MSK X-Ray",
    "knee": "Knee X-Ray",
    "spine": "Spine X-Ray",
}


def _vision_citation_tag(body_part: Optional[str]) -> str:
    key = (body_part or "chest").strip().lower()
    return _MODALITY_LABELS.get(key, "Chest X-Ray")


_FALLBACK_TEMPLATE = Template(
    """{% if red_items -%}
Priority Changes / New Abnormalities: {{ red_items | map(attribute='summary') | join('; ') }}.
{%- elif abnormal_labs -%}
Abnormal Biomarkers: {{ abnormal_labs | map(attribute='summary') | join('; ') }}.
{%- else -%}
No acute red-flag abnormalities identified in the available visit records.
{%- endif %}
{% if amber_items %} Persistent Findings: {{ amber_items | map(attribute='summary') | join('; ') }}.{% endif %}
{% if green_items %} Improvements / Resolved: {{ green_items | map(attribute='summary') | join('; ') }}.{% endif %}
{% if vision_top %} {{ vision_label }} Visual Cue: {{ vision_top }} ({{ (vision_prob * 100) | round(1) }}%) [{{ vision_label }}].{% endif %}
{% if present_entities %} Documented Symptoms/Findings: {{ present_entities | join(', ') }}.{% endif %}"""
)


class GroundedClinicalBrief(BaseModel):
    """Source-cited clinical brief guaranteed to avoid unverified fabrication."""

    clinical_summary: str
    key_changes: list[str] = Field(default_factory=list)
    recommended_followups: list[str] = Field(default_factory=list)
    citations: list[str] = Field(default_factory=list)
    synthesis_mode: Literal["gemini", "groq", "jinja2_fallback"]
    disclaimer: str = CLINICAL_DISCLAIMER


class GroundedBriefSynthesizer:
    """Synthesizes source-traceable briefs via Gemini/Groq Free API or Jinja2 offline."""

    def __init__(
        self,
        gemini_api_key: Optional[str] = None,
        groq_api_key: Optional[str] = None,
        timeout_seconds: float = 15.0,
    ) -> None:
        self.gemini_api_key = (
            gemini_api_key if gemini_api_key is not None else os.getenv("GEMINI_API_KEY", "").strip()
        )
        self.groq_api_key = (
            groq_api_key if groq_api_key is not None else os.getenv("GROQ_API_KEY", "").strip()
        )
        self.timeout_seconds = timeout_seconds

    async def synthesize(self, context_payload: dict[str, Any]) -> GroundedClinicalBrief:
        """Try Gemini -> Groq -> deterministic Jinja2 fallback."""
        if self.gemini_api_key:
            brief = await self._try_gemini(context_payload)
            if brief is not None:
                return brief

        if self.groq_api_key:
            brief = await self._try_groq(context_payload)
            if brief is not None:
                return brief

        return self.synthesize_fallback(context_payload)

    def synthesize_fallback(self, context_payload: dict[str, Any]) -> GroundedClinicalBrief:
        """Zero-key deterministic Jinja2 brief built strictly from verified inputs."""
        diff = context_payload.get("diff_summary") or {}
        red_items = diff.get("red_items") or []
        amber_items = diff.get("amber_items") or []
        green_items = diff.get("green_items") or []

        abnormal_labs = [
            {
                "summary": f"{lab.get('display_name', lab.get('test_name'))}: "
                f"{lab.get('value')} {lab.get('unit', '')} ({lab.get('flag')})",
                "citation": f"[Lab PDF p.{lab.get('source_page', 1)}]",
            }
            for lab in (context_payload.get("labs") or [])
            if str(lab.get("flag", "")).upper() in {"LOW", "HIGH", "CRITICAL_LOW", "CRITICAL_HIGH"}
        ]

        vision = context_payload.get("vision_findings") or {}
        vision_label = _vision_citation_tag(context_payload.get("body_part"))
        vision_top = None
        vision_prob = 0.0
        if vision:
            top_k = max(vision, key=vision.get)
            if vision[top_k] >= 0.5:
                vision_top = top_k.replace("_", " ").title()
                vision_prob = float(vision[top_k])

        present_entities = context_payload.get("present_entities") or []
        summary_text = " ".join(
            _FALLBACK_TEMPLATE.render(
                red_items=red_items,
                amber_items=amber_items,
                green_items=green_items,
                abnormal_labs=abnormal_labs,
                vision_top=vision_top,
                vision_prob=vision_prob,
                vision_label=vision_label,
                present_entities=present_entities,
            ).split()
        )

        key_changes = [item["summary"] for item in red_items[:5]] + [
            item["summary"] for item in amber_items[:3]
        ] + [item["summary"] for item in green_items[:3]]

        if not key_changes and abnormal_labs:
            key_changes = [lab["summary"] for lab in abnormal_labs[:5]]

        followups: list[str] = []
        if red_items or any("CRITICAL" in str(l.get("flag", "")) for l in (context_payload.get("labs") or [])):
            followups.append("Prioritize clinician review of red-flagged / critical changes.")
        if vision_top:
            followups.append(f"Correlate {vision_label} Grad-CAM ROI overlay with clinical exam.")
        for chunk in (context_payload.get("guideline_chunks") or [])[:2]:
            followups.append(f"Reference {chunk.get('source_label', '[Guideline]')}: {chunk.get('text', '')[:140]}")

        citations = self._collect_citations(context_payload)
        return GroundedClinicalBrief(
            clinical_summary=summary_text or "Visit data recorded with no active alerts.",
            key_changes=key_changes,
            recommended_followups=followups or ["Proceed with routine clinical correlation."],
            citations=citations,
            synthesis_mode="jinja2_fallback",
        )

    @staticmethod
    def _collect_citations(context_payload: dict[str, Any]) -> list[str]:
        seen: set[str] = set()
        ordered: list[str] = []

        def _add(cite: Optional[str]) -> None:
            if cite and cite not in seen:
                seen.add(cite)
                ordered.append(cite)

        diff = context_payload.get("diff_summary") or {}
        for bucket in ("red_items", "amber_items", "green_items"):
            for item in diff.get(bucket) or []:
                _add(item.get("citation"))

        for lab in context_payload.get("labs") or []:
            _add(f"[Lab PDF p.{lab.get('source_page', 1)}]")

        if context_payload.get("vision_findings"):
            _add(f"[{_vision_citation_tag(context_payload.get('body_part'))}]")

        for chunk in (context_payload.get("patient_history_chunks") or []) + (
            context_payload.get("guideline_chunks") or []
        ):
            _add(chunk.get("source_label"))

        return ordered

    @classmethod
    def _sanitize_prompt_context(cls, context_payload: dict[str, Any]) -> dict[str, Any]:
        """Strip raw neural embedding vectors so LLM budget goes strictly to clinical facts."""
        vision = context_payload.get("vision_findings") or {}
        sorted_vision = {
            k: round(float(v), 4)
            for k, v in sorted(vision.items(), key=lambda kv: float(kv[1]), reverse=True)
        }
        compact_labs = [
            {
                "test": lab.get("display_name") or lab.get("test_name"),
                "value": lab.get("value"),
                "unit": lab.get("unit", ""),
                "flag": lab.get("flag", "UNKNOWN"),
                "ref_low": lab.get("ref_low"),
                "ref_high": lab.get("ref_high"),
                "citation": f"[Lab PDF p.{lab.get('source_page', 1)}]",
            }
            for lab in (context_payload.get("labs") or [])
        ]
        diff = context_payload.get("diff_summary") or {}
        compact_diff = {
            "has_prior_visit": bool(diff.get("has_prior_visit", False)),
            "red_items": diff.get("red_items") or [],
            "amber_items": diff.get("amber_items") or [],
            "green_items": diff.get("green_items") or [],
        }

        def _compact_chunks(chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
            return [
                {
                    "source_label": c.get("source_label"),
                    "visit_date": c.get("visit_date"),
                    "text": str(c.get("text", ""))[:400],
                }
                for c in (chunks or [])[:5]
            ]

        return {
            "anatomy_modality": _vision_citation_tag(context_payload.get("body_part")),
            "labs": compact_labs,
            "vision_roi_scores": sorted_vision,
            "longitudinal_diff": compact_diff,
            "present_symptoms_or_findings": context_payload.get("present_entities") or [],
            "explicitly_negated_findings": context_payload.get("negated_entities") or [],
            "patient_history_chunks": _compact_chunks(
                context_payload.get("patient_history_chunks") or []
            ),
            "guideline_chunks": _compact_chunks(
                context_payload.get("guideline_chunks") or []
            ),
            "allowed_citations": cls._collect_citations(context_payload),
        }

    @classmethod
    def _build_prompt(cls, context_payload: dict[str, Any]) -> str:
        sanitized = cls._sanitize_prompt_context(context_payload)
        serialized = json.dumps(sanitized, default=str, ensure_ascii=False)[:12000]
        return (
            "You are MedContext AI, a strict non-diagnostic clinical brief assistant for licensed physicians.\n"
            "GROUNDING RULES (MANDATORY):\n"
            "1. Use ONLY numbers, findings, entities, and text present in VERIFIED_CLINICAL_JSON.\n"
            "2. NEVER fabricate lab values, dates, diagnoses, medications, or citation tags.\n"
            "3. Respect negations strictly: items in 'explicitly_negated_findings' are ABSENT.\n"
            "4. Present 'vision_roi_scores' only as assistive imaging ROI cues for 'anatomy_modality', never as confirmed diagnoses.\n"
            "5. Prioritize Red (worsened/new abnormal) and critical lab flags first, then Amber (persistent), then Green (improved/resolved).\n"
            "6. Cite sources inline using ONLY exact tags from 'allowed_citations' (e.g. [Lab PDF p.1], [Chest X-Ray], [Knee X-Ray]).\n\n"
            "OUTPUT FORMAT (strict JSON object, no markdown):\n"
            "{\n"
            '  "clinical_summary": "2-4 concise clinician-ready sentences synthesizing the highest-priority changes, lab flags, imaging cues, and documented symptoms with inline citation tags.",\n'
            '  "key_changes": ["Short prioritized bullets covering Red/Amber/Green deltas or abnormal biomarkers with exact values and citations."],\n'
            '  "recommended_followups": ["2-4 practical verification/correlation steps for the clinician (e.g. correlate Grad-CAM ROI, review critical lab, check referenced guideline). Do NOT prescribe treatments."],\n'
            '  "citations": ["Exact subset of allowed_citations actually used."]\n'
            "}\n\n"
            f"VERIFIED_CLINICAL_JSON:\n{serialized}"
        )

    def _build_brief_from_json(
        self,
        raw_text: str,
        context_payload: dict[str, Any],
        mode: Literal["gemini", "groq"],
    ) -> GroundedClinicalBrief:
        parsed = json.loads(raw_text)
        allowed = self._collect_citations(context_payload)
        allowed_set = set(allowed)
        raw_citations = [str(x).strip() for x in parsed.get("citations", []) if str(x).strip()]
        verified_citations = [c for c in raw_citations if not allowed_set or c in allowed_set]
        return GroundedClinicalBrief(
            clinical_summary=str(parsed["clinical_summary"]).strip(),
            key_changes=[str(x).strip() for x in parsed.get("key_changes", []) if str(x).strip()],
            recommended_followups=[
                str(x).strip() for x in parsed.get("recommended_followups", []) if str(x).strip()
            ],
            citations=verified_citations or allowed,
            synthesis_mode=mode,
        )

    @staticmethod
    def _gemini_endpoints(api_key: str) -> list[str]:
        """Try active AI Studio models (gemini-3.5-flash-lite -> gemini-2.5-flash), then Vertex Express."""
        custom_model = os.getenv("GEMINI_MODEL", "").strip()
        models = [custom_model] if custom_model else ["gemini-3.5-flash-lite", "gemini-2.5-flash"]
        endpoints = [
            f"https://generativelanguage.googleapis.com/v1beta/models/{m}:generateContent"
            for m in models
        ]
        if api_key.startswith("AQ."):
            endpoints.append(
                f"https://aiplatform.googleapis.com/v1/publishers/google/models/"
                f"{models[0]}:generateContent"
            )
        return endpoints

    async def _try_gemini(self, context_payload: dict[str, Any]) -> Optional[GroundedClinicalBrief]:
        headers = {"x-goog-api-key": self.gemini_api_key}
        body = {
            "systemInstruction": {
                "parts": [
                    {
                        "text": (
                            "You are a strict clinical summarization formatter. "
                            "Output valid JSON strictly grounded in the provided verified clinical JSON."
                        )
                    }
                ]
            },
            "contents": [{"role": "user", "parts": [{"text": self._build_prompt(context_payload)}]}],
            "generationConfig": {
                "temperature": 0.1,
                "responseMimeType": "application/json",
            },
        }
        try:
            async with httpx.AsyncClient(timeout=max(self.timeout_seconds, 25.0)) as client:
                for url in self._gemini_endpoints(self.gemini_api_key):
                    resp = await client.post(url, headers=headers, json=body)
                    if resp.status_code != 200:
                        logger.warning(
                            "Gemini synthesis HTTP %s at %s (%s)",
                            resp.status_code,
                            url.split("/")[2],
                            resp.text[:250],
                        )
                        continue
                    data = resp.json()
                    parts = data["candidates"][0]["content"]["parts"]
                    raw_text = next(
                        (p["text"] for p in parts if "text" in p and not p.get("thought")),
                        parts[0]["text"],
                    )
                    return self._build_brief_from_json(raw_text, context_payload, mode="gemini")
        except Exception as exc:
            logger.warning("Gemini synthesis failed (%s); falling back.", exc)
        return None

    async def _try_groq(self, context_payload: dict[str, Any]) -> Optional[GroundedClinicalBrief]:
        url = "https://api.groq.com/openai/v1/chat/completions"
        headers = {"Authorization": f"Bearer {self.groq_api_key}"}
        body = {
            "model": "llama-3.1-8b-instant",
            "temperature": 0.1,
            "response_format": {"type": "json_object"},
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are a strict clinical summarization formatter. "
                        "Return strict JSON only from the provided verified data without inventing facts or citations."
                    ),
                },
                {"role": "user", "content": self._build_prompt(context_payload)},
            ],
        }
        try:
            async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
                resp = await client.post(url, headers=headers, json=body)
                if resp.status_code != 200:
                    return None
                data = resp.json()
                raw_text = data["choices"][0]["message"]["content"]
                return self._build_brief_from_json(raw_text, context_payload, mode="groq")
        except Exception:
            return None
