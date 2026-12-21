"""Builds supporting (+) and contradicting (-) evidence matrices for verified findings."""

from __future__ import annotations

from typing import Any


def build_evidence_matrix(
    labs: list[dict[str, Any]],
    vision_findings: dict[str, float],
    present_entities: list[str],
    negated_entities: list[str],
) -> dict[str, list[str]]:
    """Summarize structured supporting and contradicting findings for research review."""
    supporting: list[str] = []
    contradicting: list[str] = []

    for lab in labs:
        flag = str(lab.get("flag", "")).upper()
        label = f"{lab.get('display_name', lab.get('test_name'))} ({lab.get('value')} {lab.get('unit', '')})"
        if flag in {"LOW", "HIGH", "CRITICAL_LOW", "CRITICAL_HIGH"}:
            supporting.append(f"+ {label} [{flag}]")
        elif flag == "NORMAL":
            contradicting.append(f"- {label} [NORMAL]")

    for finding, prob in vision_findings.items():
        if prob >= 0.5:
            supporting.append(f"+ CXR {finding.replace('_', ' ')} ({prob:.2f})")

    for sym in present_entities:
        supporting.append(f"+ Symptom: {sym}")
    for neg in negated_entities:
        contradicting.append(f"- Denied/Absent: {neg}")

    return {"supporting": supporting, "contradicting": contradicting}
