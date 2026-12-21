"""Feature-flagged research differential hypothesis ranker (disabled in production)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any

from .evidence_matrix import build_evidence_matrix


@dataclass
class DifferentialHypothesis:
    """Research-only differential candidate paired with supporting/contradicting cues."""

    condition: str
    confidence_band: str
    supporting: list[str] = field(default_factory=list)
    contradicting: list[str] = field(default_factory=list)


def rank_differential_hypotheses(
    labs: list[dict[str, Any]],
    vision_findings: dict[str, float],
    present_entities: list[str],
    negated_entities: list[str],
    enabled: bool | None = None,
) -> list[DifferentialHypothesis]:
    """Return research-only ranked differentials only when explicitly enabled."""
    is_enabled = (
        enabled
        if enabled is not None
        else os.getenv("ENABLE_DIFFERENTIAL_MODULE", "false").strip().lower() == "true"
    )
    if not is_enabled:
        return []

    matrix = build_evidence_matrix(labs, vision_findings, present_entities, negated_entities)
    candidates: list[DifferentialHypothesis] = []

    lab_flags = {str(l.get("test_name")): str(l.get("flag", "")).upper() for l in labs}
    if vision_findings.get("pleural_effusion", 0.0) >= 0.5 or vision_findings.get("consolidation", 0.0) >= 0.5:
        candidates.append(
            DifferentialHypothesis(
                condition="Lower Respiratory / Pleural Involvement (Research Cue)",
                confidence_band="moderate",
                supporting=matrix["supporting"][:5],
                contradicting=matrix["contradicting"][:3],
            )
        )
    if lab_flags.get("hemoglobin") in {"LOW", "CRITICAL_LOW"}:
        candidates.append(
            DifferentialHypothesis(
                condition="Anemia Spectrum (Research Cue)",
                confidence_band="moderate",
                supporting=matrix["supporting"][:4],
                contradicting=matrix["contradicting"][:3],
            )
        )
    return candidates
