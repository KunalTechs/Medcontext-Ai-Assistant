"""Deterministic clinical rule engine for out-of-range lab flagging.

Evaluates normalized biomarker values against age/sex-aware clinical thresholds
first, falling back to parsed report reference ranges when a test is not in
the canonical dictionary. Never uses probabilistic/LLM logic for math.
"""

from __future__ import annotations

from typing import Optional

from .reference_rules import get_reference_rule
from .schemas import LabExtractionRequestContext, LabFlag, LabObservation, Sex


class LabRuleEngine:
    """Applies deterministic severity classification to LabObservation records."""

    def evaluate(
        self,
        observation: LabObservation,
        age: Optional[int] = None,
        sex: Sex = Sex.UNKNOWN,
    ) -> LabObservation:
        """Classify a single LabObservation as NORMAL, LOW, HIGH, or CRITICAL."""
        rule = get_reference_rule(observation.test_name)
        value = observation.value

        # Use canonical rules when available and units match (or unit was omitted)
        if rule is not None and (
            not observation.unit
            or observation.unit.lower() == rule.canonical_unit.lower()
        ):
            low, high = rule.resolve_bounds(age=age, sex=sex)
            flag = self._classify(
                value=value,
                low=low,
                high=high,
                critical_low=rule.critical_low,
                critical_high=rule.critical_high,
            )
            ref_text = observation.ref_range_text or self._format_range(low, high)
            return observation.model_copy(
                update={
                    "unit": observation.unit or rule.canonical_unit,
                    "ref_low": low if low is not None else observation.ref_low,
                    "ref_high": high if high is not None else observation.ref_high,
                    "ref_range_text": ref_text,
                    "flag": flag,
                    "flag_source": "rule_engine",
                }
            )

        # Fallback: classify using reference bounds parsed directly from the PDF
        if observation.ref_low is not None or observation.ref_high is not None:
            flag = self._classify(
                value=value,
                low=observation.ref_low,
                high=observation.ref_high,
            )
            return observation.model_copy(
                update={
                    "flag": flag,
                    "flag_source": "report_range",
                }
            )

        return observation.model_copy(
            update={
                "flag": LabFlag.UNKNOWN,
                "flag_source": "unknown",
            }
        )

    def evaluate_all(
        self,
        observations: list[LabObservation],
        context: Optional[LabExtractionRequestContext] = None,
    ) -> list[LabObservation]:
        """Classify all extracted observations using optional patient demographics."""
        age = context.patient_age if context else None
        sex = context.patient_sex if context else Sex.UNKNOWN
        return [self.evaluate(obs, age=age, sex=sex) for obs in observations]

    @staticmethod
    def _classify(
        value: float,
        low: Optional[float],
        high: Optional[float],
        critical_low: Optional[float] = None,
        critical_high: Optional[float] = None,
    ) -> LabFlag:
        if critical_low is not None and value < critical_low:
            return LabFlag.CRITICAL_LOW
        if critical_high is not None and value > critical_high:
            return LabFlag.CRITICAL_HIGH
        if low is not None and value < low:
            return LabFlag.LOW
        if high is not None and value > high:
            return LabFlag.HIGH
        if low is None and high is None:
            return LabFlag.UNKNOWN
        return LabFlag.NORMAL

    @staticmethod
    def _format_range(low: Optional[float], high: Optional[float]) -> Optional[str]:
        if low is not None and high is not None:
            return f"{low:g} - {high:g}"
        if high is not None:
            return f"< {high:g}"
        if low is not None:
            return f"> {low:g}"
        return None
