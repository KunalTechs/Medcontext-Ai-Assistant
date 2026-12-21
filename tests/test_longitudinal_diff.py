"""Automated unit tests for backend/app/services/longitudinal_diff.py."""

from datetime import datetime, timezone

import pytest

from app.schemas.case import (
    DiffColor,
    DiffStatus,
    ImagingFindingSnapshot,
    LabObservationSnapshot,
)
from app.services.longitudinal_diff import LongitudinalDiffEngine


def _lab(
    name: str,
    display: str,
    value: float,
    flag: str,
    unit: str = "mg/dL",
    low: float | None = None,
    high: float | None = None,
    page: int = 1,
) -> LabObservationSnapshot:
    return LabObservationSnapshot(
        test_name=name,
        display_name=display,
        value=value,
        unit=unit,
        ref_low=low,
        ref_high=high,
        flag=flag,
        source_page=page,
    )


def test_first_visit_without_prior_baseline() -> None:
    engine = LongitudinalDiffEngine()
    current = [
        _lab("hemoglobin", "Hemoglobin", 10.2, "LOW", "g/dL", 13.0, 17.0),
        _lab("creatinine", "Serum Creatinine", 1.0, "NORMAL", "mg/dL", 0.7, 1.3),
    ]

    result = engine.compute(patient_id="pat-1", current_labs=current)

    assert result.has_prior_visit is False
    assert result.counts == {"red": 1, "amber": 0, "green": 0, "stable_normal": 1, "total_evaluated": 2}
    assert result.red_items[0].status == DiffStatus.NEW_ABNORMAL
    assert result.red_items[0].color == DiffColor.RED
    assert result.red_items[0].citation == "[Lab PDF p.1]"
    assert result.stable_normal_items[0].status == DiffStatus.STABLE_NORMAL


def test_lab_red_amber_green_transitions() -> None:
    engine = LongitudinalDiffEngine()

    prior_labs = [
        _lab("hemoglobin", "Hemoglobin", 12.2, "LOW", "g/dL", 13.0, 17.0),       # Worsened -> 10.0 LOW
        _lab("potassium", "Potassium", 5.5, "HIGH", "mmol/L", 3.5, 5.1),        # Worsened -> 6.3 CRITICAL_HIGH
        _lab("wbc", "WBC", 14.5, "HIGH", "10^3/uL", 4.0, 11.0),                 # Persistent -> 14.2 HIGH (<5% shift)
        _lab("creatinine", "Creatinine", 2.4, "HIGH", "mg/dL", 0.7, 1.3),       # Improved -> 1.6 HIGH
        _lab("glucose_fasting", "Fasting Glucose", 145, "HIGH", "mg/dL", 70, 99),  # Resolved -> 92 NORMAL
        _lab("platelets", "Platelets", 240, "NORMAL", "10^3/uL", 150, 450),     # Stable normal -> 250 NORMAL
    ]

    current_labs = [
        _lab("hemoglobin", "Hemoglobin", 10.0, "LOW", "g/dL", 13.0, 17.0),
        _lab("potassium", "Potassium", 6.3, "CRITICAL_HIGH", "mmol/L", 3.5, 5.1),
        _lab("wbc", "WBC", 14.2, "HIGH", "10^3/uL", 4.0, 11.0),
        _lab("creatinine", "Creatinine", 1.6, "HIGH", "mg/dL", 0.7, 1.3),
        _lab("glucose_fasting", "Fasting Glucose", 92, "NORMAL", "mg/dL", 70, 99),
        _lab("platelets", "Platelets", 250, "NORMAL", "10^3/uL", 150, 450),
    ]

    result = engine.compute(
        patient_id="pat-42",
        prior_case_id="case-prev",
        prior_visit_date=datetime(2025, 10, 1, tzinfo=timezone.utc),
        current_visit_date=datetime(2025, 10, 14, tzinfo=timezone.utc),
        current_labs=current_labs,
        prior_labs=prior_labs,
    )

    assert result.has_prior_visit is True
    assert result.counts == {"red": 2, "amber": 1, "green": 2, "stable_normal": 1, "total_evaluated": 6}

    # Critical potassium should sort first in red_items
    assert result.red_items[0].key == "potassium"
    assert result.red_items[0].status == DiffStatus.WORSENED
    assert result.red_items[1].key == "hemoglobin"
    assert result.red_items[1].abs_delta == pytest.approx(-2.2)

    assert result.amber_items[0].key == "wbc"
    assert result.amber_items[0].status == DiffStatus.PERSISTENT_ABNORMAL

    green_by_key = {item.key: item for item in result.green_items}
    assert green_by_key["creatinine"].status == DiffStatus.IMPROVED
    assert green_by_key["glucose_fasting"].status == DiffStatus.RESOLVED


def test_multimodal_imaging_diff_classification() -> None:
    engine = LongitudinalDiffEngine()

    prior_cxr = [
        ImagingFindingSnapshot(finding_name="pleural_effusion", probability=0.18),
        ImagingFindingSnapshot(finding_name="cardiomegaly", probability=0.72),
        ImagingFindingSnapshot(finding_name="consolidation", probability=0.80),
    ]
    current_cxr = [
        ImagingFindingSnapshot(finding_name="pleural_effusion", probability=0.76),  # New abnormal -> RED
        ImagingFindingSnapshot(finding_name="cardiomegaly", probability=0.74),      # Persistent -> AMBER
        ImagingFindingSnapshot(finding_name="consolidation", probability=0.22),     # Resolved -> GREEN
    ]

    result = engine.compute(
        patient_id="pat-99",
        current_labs=[],
        current_imaging=current_cxr,
        prior_imaging=prior_cxr,
    )

    assert result.counts == {"red": 1, "amber": 1, "green": 1, "stable_normal": 0, "total_evaluated": 3}
    assert result.red_items[0].key == "pleural_effusion"
    assert result.red_items[0].status == DiffStatus.NEW_ABNORMAL
    assert result.amber_items[0].key == "cardiomegaly"
    assert result.amber_items[0].status == DiffStatus.PERSISTENT_ABNORMAL
    assert result.green_items[0].key == "consolidation"
    assert result.green_items[0].status == DiffStatus.RESOLVED
