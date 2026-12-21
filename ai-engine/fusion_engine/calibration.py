"""Temperature scaling and clinical risk-tier calibration."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

_DEFAULT_TEMP_PATH = Path(__file__).resolve().parent.parent / "weights" / "fusion_temperature.json"


@dataclass
class RiskProfile:
    """Calibrated multimodal clinical risk profile."""

    raw_logit: float
    temperature: float
    calibrated_score: float
    risk_tier: Literal["LOW", "MODERATE", "HIGH", "CRITICAL"]


class TemperatureCalibrator:
    """Applies scalar temperature scaling sigmoid(logit / T) for calibrated risk scores."""

    def __init__(
        self,
        temperature: float | None = None,
        config_path: str | Path | None = None,
    ) -> None:
        if temperature is not None:
            self.temperature = max(0.05, float(temperature))
        else:
            path = Path(config_path) if config_path else _DEFAULT_TEMP_PATH
            if path.is_file():
                data = json.loads(path.read_text(encoding="utf-8"))
                self.temperature = max(0.05, float(data.get("temperature", 1.25)))
            else:
                self.temperature = 1.25

    def calibrate(self, logit: float) -> RiskProfile:
        """Transform raw fusion logit into calibrated [0, 1] probability and tier."""
        scaled = max(-30.0, min(30.0, float(logit) / self.temperature))
        prob = 1.0 / (1.0 + math.exp(-scaled))
        score = round(prob, 4)

        if score >= 0.85:
            tier: Literal["LOW", "MODERATE", "HIGH", "CRITICAL"] = "CRITICAL"
        elif score >= 0.60:
            tier = "HIGH"
        elif score >= 0.30:
            tier = "MODERATE"
        else:
            tier = "LOW"

        return RiskProfile(
            raw_logit=round(float(logit), 4),
            temperature=self.temperature,
            calibrated_score=score,
            risk_tier=tier,
        )
