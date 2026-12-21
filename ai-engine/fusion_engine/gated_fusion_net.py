"""Gated Multimodal Fusion MLP with strict missing-modality invariance [m_v, m_t]."""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Literal, Optional

import numpy as np

from .calibration import RiskProfile, TemperatureCalibrator

_DEFAULT_WEIGHTS_DIR = Path(__file__).resolve().parent.parent / "weights"
VISION_EMBED_DIM = 256
TEXT_EMBED_DIM = 768
FUSION_DIM = 256
_DEFAULT_CHEST_LABELS = [
    "atelectasis",
    "cardiomegaly",
    "consolidation",
    "edema",
    "effusion",
    "emphysema",
    "fibrosis",
    "hernia",
    "infiltration",
    "mass",
    "nodule",
    "pleural_thickening",
    "pneumonia",
    "pneumothorax",
]


@dataclass
class FusionOutput:
    """Fused multimodal risk output with modality contribution weights."""

    risk_profile: RiskProfile
    vision_gate: float
    text_gate: float
    modality_mask: list[int]
    model_mode: Literal["onnx", "fallback"]
    fused_findings: dict[str, float] = field(default_factory=dict)


def _sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


@lru_cache(maxsize=2)
def _load_fusion_onnx(model_path_str: str):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = int(os.getenv("ORT_INTRA_THREADS", "2"))
    return ort.InferenceSession(
        model_path_str,
        sess_options=opts,
        providers=["CPUExecutionProvider"],
    )


class GatedFusionModel:
    """Fuses vision embedding (z_v) and clinical text embedding (z_t) with masks [m_v, m_t]."""

    def __init__(
        self,
        weights_dir: str | Path | None = None,
        calibrator: Optional[TemperatureCalibrator] = None,
    ) -> None:
        self.weights_dir = Path(weights_dir) if weights_dir else _DEFAULT_WEIGHTS_DIR
        self.model_path = self.weights_dir / "gated_fusion.onnx"
        self.calibrator = calibrator or TemperatureCalibrator(
            config_path=self.weights_dir / "fusion_temperature.json"
        )
        self.fusion_labels = self._load_fusion_labels()

        # Deterministic fixed projection matrices (including 768->256 text translator) for fallback
        rng = np.random.default_rng(42)
        self._w_proj_t = rng.normal(0.0, 0.08, size=(TEXT_EMBED_DIM, FUSION_DIM)).astype(np.float32)
        self._w_gate_v = rng.normal(0.0, 0.15, size=(FUSION_DIM,)).astype(np.float32)
        self._w_gate_t = rng.normal(0.0, 0.15, size=(FUSION_DIM,)).astype(np.float32)
        self._w_head = rng.normal(0.0, 0.25, size=(FUSION_DIM,)).astype(np.float32)

    def _load_fusion_labels(self) -> list[str]:
        labels_path = self.weights_dir / "fusion_labels.json"
        if labels_path.is_file():
            try:
                raw = json.loads(labels_path.read_text(encoding="utf-8"))
                labels = raw.get("labels")
                if isinstance(labels, list) and labels:
                    return [str(x) for x in labels]
            except Exception:
                pass
        return list(_DEFAULT_CHEST_LABELS)

    @property
    def has_onnx_weights(self) -> bool:
        return self.model_path.is_file() and self.model_path.stat().st_size > 0

    def predict(
        self,
        z_v: Optional[list[float]],
        z_t: Optional[list[float]],
        m_v: int,
        m_t: int,
        critical_lab_count: int = 0,
        abnormal_lab_count: int = 0,
        body_part: str = "chest",
        vision_top_prob: Optional[float] = None,
    ) -> FusionOutput:
        """Fuse available modalities while guaranteeing zero leakage from masked inputs.

        Neural GatedFusionMLP (`gated_fusion.onnx`) fuses paired Chest X-ray
        embeddings (`z_v`) and BioBERT clinical text embeddings (`z_t`).
        """
        mask_v = 1 if int(m_v) == 1 else 0
        mask_t = 1 if int(m_t) == 1 else 0
        bp = (body_part or "chest").strip().lower()

        vec_v = self._prepare_masked_vec(z_v, mask_v, target_dim=VISION_EMBED_DIM)
        vec_t = self._prepare_masked_vec(z_t, mask_t, target_dim=TEXT_EMBED_DIM)
        fused_findings: dict[str, float] = {}
        lab_shift = (critical_lab_count * 1.4) + (min(abnormal_lab_count, 5) * 0.25)

        if self.has_onnx_weights and bp == "chest":
            logits_arr, g_v, g_t = self._run_onnx(vec_v, vec_t, mask_v, mask_t)
            mode: Literal["onnx", "fallback"] = "onnx"
            temp = max(0.05, float(self.calibrator.temperature))
            if logits_arr.shape[0] == len(self.fusion_labels) and (mask_v == 1 or mask_t == 1):
                probs = np.asarray(_sigmoid(logits_arr / temp), dtype=np.float32)
                fused_findings = {
                    lbl: round(float(p), 4) for lbl, p in zip(self.fusion_labels, probs)
                }
            neural_logit = float(np.max(logits_arr)) if (mask_v == 1 or mask_t == 1) else -0.8
            logit = neural_logit + lab_shift
        else:
            proj_t = (vec_t @ self._w_proj_t) * float(mask_t)
            logit, g_v, g_t = self._run_fallback(
                vec_v,
                proj_t,
                mask_v,
                mask_t,
                critical_lab_count,
                abnormal_lab_count,
                vision_top_prob=vision_top_prob if mask_v == 1 else None,
            )
            mode = "fallback"

        profile = self.calibrator.calibrate(logit)
        return FusionOutput(
            risk_profile=profile,
            vision_gate=round(float(g_v), 4),
            text_gate=round(float(g_t), 4),
            modality_mask=[mask_v, mask_t],
            model_mode=mode,
            fused_findings=fused_findings,
        )

    @staticmethod
    def _prepare_masked_vec(
        vec: Optional[list[float]],
        mask: int,
        target_dim: int,
    ) -> np.ndarray:
        if mask == 0 or not vec:
            return np.zeros(target_dim, dtype=np.float32)
        arr = np.asarray(vec, dtype=np.float32).reshape(-1)
        if arr.shape[0] < target_dim:
            arr = np.pad(arr, (0, target_dim - arr.shape[0]))
        else:
            arr = arr[:target_dim]
        return arr * float(mask)

    def _run_onnx(
        self,
        vec_v: np.ndarray,
        vec_t: np.ndarray,
        mask_v: int,
        mask_t: int,
    ) -> tuple[np.ndarray, float, float]:
        session = _load_fusion_onnx(str(self.model_path))
        input_shapes = {inp.name: inp.shape for inp in session.get_inputs()}
        feed: dict[str, np.ndarray] = {}

        if "z_v" in input_shapes:
            feed["z_v"] = vec_v[np.newaxis, :]
        if "z_t" in input_shapes:
            expected_t = input_shapes["z_t"][1] if len(input_shapes["z_t"]) > 1 else TEXT_EMBED_DIM
            t_in = vec_t[:FUSION_DIM] if expected_t == FUSION_DIM else vec_t
            feed["z_t"] = t_in[np.newaxis, :]
        if "mask" in input_shapes:
            feed["mask"] = np.array([[float(mask_v), float(mask_t)]], dtype=np.float32)

        outputs = session.run(None, feed)
        logits_arr = np.asarray(outputs[0], dtype=np.float32).reshape(-1)
        g_v = float(mask_v) if len(outputs) < 2 else float(np.asarray(outputs[1]).reshape(-1)[0]) * mask_v
        g_t = float(mask_t) if len(outputs) < 3 else float(np.asarray(outputs[2]).reshape(-1)[0]) * mask_t
        return logits_arr, g_v, g_t

    def _run_fallback(
        self,
        vec_v: np.ndarray,
        vec_t: np.ndarray,
        mask_v: int,
        mask_t: int,
        critical_lab_count: int,
        abnormal_lab_count: int,
        vision_top_prob: Optional[float] = None,
    ) -> tuple[float, float, float]:
        """Deterministic gated combination strictly invariant to masked modalities."""
        g_v = float(_sigmoid(float(np.dot(self._w_gate_v, vec_v)))) * mask_v
        g_t = float(_sigmoid(float(np.dot(self._w_gate_t, vec_t)))) * mask_t

        if mask_v == 1 and vision_top_prob is not None:
            clipped_p = float(np.clip(vision_top_prob, 1e-4, 1.0 - 1e-4))
            neural_logit = math.log(clipped_p / (1.0 - clipped_p)) * float(self.calibrator.temperature)
            if mask_t == 1:
                neural_logit += 0.15 * float(np.tanh(float(np.dot(self._w_head, vec_t))))
            lab_shift = (critical_lab_count * 1.4) + (min(abnormal_lab_count, 5) * 0.25)
            return neural_logit + lab_shift, g_v, g_t

        denom = g_v + g_t
        if denom > 1e-6:
            fused = (g_v * vec_v + g_t * vec_t) / denom
            neural_logit = float(np.dot(self._w_head, fused))
        else:
            neural_logit = -0.8

        # Anchor baseline risk with deterministic lab severity cues
        lab_shift = (critical_lab_count * 1.4) + (min(abnormal_lab_count, 5) * 0.25) - 0.6
        return neural_logit + lab_shift, g_v, g_t
