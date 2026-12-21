"""Deterministic Longitudinal Diff Engine (Stage 6).

Compares a patient's current visit lab observations and X-ray findings against
their most recent prior visit, computing absolute/percentage deltas and
classifying every change into Red (Worsened / New Abnormal), Amber (Persistent
Abnormal), or Green (Improved / Resolved).
"""

from __future__ import annotations

from datetime import datetime
from typing import Optional

from app.schemas.case import (
    DiffColor,
    DiffItem,
    DiffStatus,
    ImagingFindingSnapshot,
    LabObservationSnapshot,
    LongitudinalDiffResult,
)

_ABNORMAL_FLAGS = {"LOW", "HIGH", "CRITICAL_LOW", "CRITICAL_HIGH"}
_CRITICAL_FLAGS = {"CRITICAL_LOW", "CRITICAL_HIGH"}


class LongitudinalDiffEngine:
    """Computes Red / Amber / Green longitudinal deltas without LLM guesswork."""

    def __init__(
        self,
        min_meaningful_lab_pct: float = 5.0,
        min_meaningful_imaging_delta: float = 0.10,
    ) -> None:
        self.min_meaningful_lab_pct = min_meaningful_lab_pct
        self.min_meaningful_imaging_delta = min_meaningful_imaging_delta

    def compute(
        self,
        patient_id: str,
        current_labs: list[LabObservationSnapshot],
        prior_labs: Optional[list[LabObservationSnapshot]] = None,
        current_imaging: Optional[list[ImagingFindingSnapshot]] = None,
        prior_imaging: Optional[list[ImagingFindingSnapshot]] = None,
        prior_case_id: Optional[str] = None,
        prior_visit_date: Optional[datetime] = None,
        current_visit_date: Optional[datetime] = None,
    ) -> LongitudinalDiffResult:
        """Compute full multimodal longitudinal comparison for a patient visit."""
        prior_labs = prior_labs or []
        current_imaging = current_imaging or []
        prior_imaging = prior_imaging or []
        has_prior = bool(prior_case_id or prior_labs or prior_imaging)

        prior_lab_map = {item.test_name: item for item in prior_labs}
        prior_img_map = {item.finding_name: item for item in prior_imaging}

        red_items: list[DiffItem] = []
        amber_items: list[DiffItem] = []
        green_items: list[DiffItem] = []
        stable_normal_items: list[DiffItem] = []

        for curr in current_labs:
            diff_item = self._diff_lab(curr, prior_lab_map.get(curr.test_name))
            self._bucket_item(diff_item, red_items, amber_items, green_items, stable_normal_items)

        for curr_img in current_imaging:
            diff_item = self._diff_imaging(curr_img, prior_img_map.get(curr_img.finding_name))
            self._bucket_item(diff_item, red_items, amber_items, green_items, stable_normal_items)

        # Sort Red items so critical abnormalities surface at the very top
        red_items.sort(
            key=lambda x: (
                0 if x.current_flag in _CRITICAL_FLAGS else 1,
                0 if x.status == DiffStatus.WORSENED else 1,
                x.display_name,
            )
        )

        counts = {
            "red": len(red_items),
            "amber": len(amber_items),
            "green": len(green_items),
            "stable_normal": len(stable_normal_items),
            "total_evaluated": (
                len(red_items) + len(amber_items) + len(green_items) + len(stable_normal_items)
            ),
        }

        return LongitudinalDiffResult(
            patient_id=patient_id,
            prior_case_id=prior_case_id,
            prior_visit_date=prior_visit_date,
            current_visit_date=current_visit_date,
            has_prior_visit=has_prior,
            red_items=red_items,
            amber_items=amber_items,
            green_items=green_items,
            stable_normal_items=stable_normal_items,
            counts=counts,
        )

    def _diff_lab(
        self,
        curr: LabObservationSnapshot,
        prior: Optional[LabObservationSnapshot],
    ) -> DiffItem:
        curr_flag = curr.flag.upper()
        citation = f"[Lab PDF p.{curr.source_page}]" if curr.source_page else "[Lab Report]"

        if prior is None:
            is_abnormal = curr_flag in _ABNORMAL_FLAGS
            color = DiffColor.RED if is_abnormal else DiffColor.NEUTRAL
            status = DiffStatus.NEW_ABNORMAL if is_abnormal else DiffStatus.STABLE_NORMAL
            summary = (
                f"{curr.display_name}: {curr.value:g} {curr.unit} ({curr_flag}, no prior baseline)"
            ).strip()
            return DiffItem(
                modality="lab",
                key=curr.test_name,
                display_name=curr.display_name,
                color=color,
                status=status,
                unit=curr.unit,
                prior_value=None,
                current_value=curr.value,
                abs_delta=None,
                pct_delta=None,
                prior_flag=None,
                current_flag=curr_flag,
                summary=summary,
                citation=citation,
            )

        prior_flag = prior.flag.upper()
        abs_delta = round(curr.value - prior.value, 4)
        pct_delta = (
            round((abs_delta / abs(prior.value)) * 100.0, 2)
            if prior.value != 0
            else None
        )

        color, status = self._classify_lab_transition(curr, prior, pct_delta)
        delta_sign = "+" if abs_delta > 0 else ""
        pct_str = f" ({delta_sign}{pct_delta:g}%)" if pct_delta is not None else ""
        summary = (
            f"{curr.display_name}: {prior.value:g} -> {curr.value:g} {curr.unit} "
            f"[{delta_sign}{abs_delta:g}{pct_str}] ({prior_flag} -> {curr_flag})"
        )

        return DiffItem(
            modality="lab",
            key=curr.test_name,
            display_name=curr.display_name,
            color=color,
            status=status,
            unit=curr.unit,
            prior_value=prior.value,
            current_value=curr.value,
            abs_delta=abs_delta,
            pct_delta=pct_delta,
            prior_flag=prior_flag,
            current_flag=curr_flag,
            summary=summary,
            citation=citation,
        )

    def _classify_lab_transition(
        self,
        curr: LabObservationSnapshot,
        prior: LabObservationSnapshot,
        pct_delta: Optional[float],
    ) -> tuple[DiffColor, DiffStatus]:
        curr_flag = curr.flag.upper()
        prior_flag = prior.flag.upper()
        curr_abn = curr_flag in _ABNORMAL_FLAGS
        prior_abn = prior_flag in _ABNORMAL_FLAGS

        if not prior_abn and not curr_abn:
            return DiffColor.NEUTRAL, DiffStatus.STABLE_NORMAL
        if not prior_abn and curr_abn:
            return DiffColor.RED, DiffStatus.NEW_ABNORMAL
        if prior_abn and not curr_abn:
            return DiffColor.GREEN, DiffStatus.RESOLVED

        # Both visits are abnormal: check critical escalation/de-escalation first
        curr_crit = curr_flag in _CRITICAL_FLAGS
        prior_crit = prior_flag in _CRITICAL_FLAGS
        if curr_crit and not prior_crit:
            return DiffColor.RED, DiffStatus.WORSENED
        if prior_crit and not curr_crit:
            return DiffColor.GREEN, DiffStatus.IMPROVED

        # Compare normalized distance from reference range bounds
        ref_low = curr.ref_low if curr.ref_low is not None else prior.ref_low
        ref_high = curr.ref_high if curr.ref_high is not None else prior.ref_high
        dist_curr = self._distance_from_normal(curr.value, ref_low, ref_high)
        dist_prior = self._distance_from_normal(prior.value, ref_low, ref_high)

        meaningful_shift = pct_delta is not None and abs(pct_delta) >= self.min_meaningful_lab_pct
        if meaningful_shift and dist_curr is not None and dist_prior is not None:
            if dist_curr > dist_prior:
                return DiffColor.RED, DiffStatus.WORSENED
            if dist_curr < dist_prior:
                return DiffColor.GREEN, DiffStatus.IMPROVED

        return DiffColor.AMBER, DiffStatus.PERSISTENT_ABNORMAL

    def _diff_imaging(
        self,
        curr: ImagingFindingSnapshot,
        prior: Optional[ImagingFindingSnapshot],
    ) -> DiffItem:
        label = curr.display_name or curr.finding_name.replace("_", " ").title()
        curr_present = curr.probability >= curr.threshold
        curr_flag = "ABNORMAL" if curr_present else "NORMAL"
        citation = "[Chest X-Ray]"

        if prior is None:
            color = DiffColor.RED if curr_present else DiffColor.NEUTRAL
            status = DiffStatus.NEW_ABNORMAL if curr_present else DiffStatus.STABLE_NORMAL
            return DiffItem(
                modality="imaging",
                key=curr.finding_name,
                display_name=label,
                color=color,
                status=status,
                unit="prob",
                prior_value=None,
                current_value=round(curr.probability, 4),
                abs_delta=None,
                pct_delta=None,
                prior_flag=None,
                current_flag=curr_flag,
                summary=f"{label}: score {curr.probability:.2f} ({curr_flag}, no prior CXR)",
                citation=citation,
            )

        prior_present = prior.probability >= prior.threshold
        prior_flag = "ABNORMAL" if prior_present else "NORMAL"
        abs_delta = round(curr.probability - prior.probability, 4)
        pct_delta = (
            round((abs_delta / prior.probability) * 100.0, 2)
            if prior.probability > 0
            else None
        )

        if not prior_present and not curr_present:
            color, status = DiffColor.NEUTRAL, DiffStatus.STABLE_NORMAL
        elif not prior_present and curr_present:
            color, status = DiffColor.RED, DiffStatus.NEW_ABNORMAL
        elif prior_present and not curr_present:
            color, status = DiffColor.GREEN, DiffStatus.RESOLVED
        elif abs_delta >= self.min_meaningful_imaging_delta:
            color, status = DiffColor.RED, DiffStatus.WORSENED
        elif abs_delta <= -self.min_meaningful_imaging_delta:
            color, status = DiffColor.GREEN, DiffStatus.IMPROVED
        else:
            color, status = DiffColor.AMBER, DiffStatus.PERSISTENT_ABNORMAL

        sign = "+" if abs_delta > 0 else ""
        summary = (
            f"{label}: {prior.probability:.2f} -> {curr.probability:.2f} "
            f"[{sign}{abs_delta:.2f}] ({prior_flag} -> {curr_flag})"
        )
        return DiffItem(
            modality="imaging",
            key=curr.finding_name,
            display_name=label,
            color=color,
            status=status,
            unit="prob",
            prior_value=round(prior.probability, 4),
            current_value=round(curr.probability, 4),
            abs_delta=abs_delta,
            pct_delta=pct_delta,
            prior_flag=prior_flag,
            current_flag=curr_flag,
            summary=summary,
            citation=citation,
        )

    @staticmethod
    def _distance_from_normal(
        value: float,
        ref_low: Optional[float],
        ref_high: Optional[float],
    ) -> Optional[float]:
        """Normalized distance outside [ref_low, ref_high] (0.0 when within bounds)."""
        if ref_low is None and ref_high is None:
            return None
        if ref_low is not None and value < ref_low:
            denom = max(abs(ref_low), 1e-6)
            return (ref_low - value) / denom
        if ref_high is not None and value > ref_high:
            denom = max(abs(ref_high), 1e-6)
            return (value - ref_high) / denom
        return 0.0

    @staticmethod
    def _bucket_item(
        item: DiffItem,
        red: list[DiffItem],
        amber: list[DiffItem],
        green: list[DiffItem],
        neutral: list[DiffItem],
    ) -> None:
        if item.color == DiffColor.RED:
            red.append(item)
        elif item.color == DiffColor.AMBER:
            amber.append(item)
        elif item.color == DiffColor.GREEN:
            green.append(item)
        else:
            neutral.append(item)
