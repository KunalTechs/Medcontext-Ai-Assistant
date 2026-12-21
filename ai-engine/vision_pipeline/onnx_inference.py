"""Multi-anatomy ONNX Runtime Vision Registry with deterministic fallback."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Literal, Optional

import cv2
import numpy as np

from .preprocessing import (
    _IMAGENET_MEAN,
    _IMAGENET_STD,
    XRayPreprocessResult,
    build_tta_views,
    preprocess_xray_bytes,
)

BodyPart = Literal["chest"]
SUPPORTED_BODY_PARTS: tuple[str, ...] = ("chest",)

CXR_PATHOLOGY_LABELS: list[str] = [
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

_DEFAULT_WEIGHTS_DIR = Path(__file__).resolve().parent.parent / "weights"


@dataclass(frozen=True)
class AnatomyModelSpec:
    """Inference, preprocessing, and label metadata for a specialist vision model."""

    body_part: str
    display_name: str
    onnx_filename: str
    weights_filename: str
    labels_filename: Optional[str]
    default_labels: list[str]
    input_size: int
    clahe: bool
    keep_aspect: bool
    mean: tuple[float, float, float]
    std: tuple[float, float, float]
    activation: Literal["sigmoid", "softmax"]
    tta_mode: Literal["none", "flip_2view", "chest_3view"]
    default_thresholds: dict[str, float]


_IMAGENET_MEAN_TUPLE = (float(_IMAGENET_MEAN[0]), float(_IMAGENET_MEAN[1]), float(_IMAGENET_MEAN[2]))
_IMAGENET_STD_TUPLE = (float(_IMAGENET_STD[0]), float(_IMAGENET_STD[1]), float(_IMAGENET_STD[2]))

MODEL_REGISTRY: dict[str, AnatomyModelSpec] = {
    "chest": AnatomyModelSpec(
        body_part="chest",
        display_name="Chest X-Ray (14 NIH Pathologies)",
        onnx_filename="cxr_densenet121.onnx",
        weights_filename="cxr_classifier_weights.npy",
        labels_filename="cxr_labels.json",
        default_labels=CXR_PATHOLOGY_LABELS,
        input_size=320,
        clahe=False,
        keep_aspect=True,
        mean=(0.449, 0.449, 0.449),
        std=(0.226, 0.226, 0.226),
        activation="sigmoid",
        tta_mode="chest_3view",
        default_thresholds={lbl: 0.20 for lbl in CXR_PATHOLOGY_LABELS},
    ),
}


@dataclass
class VisionAnalysisOutput:
    """Structured X-Ray inference output (scores, thresholds, embedding z_v, CAM inputs)."""

    findings: dict[str, float]
    embedding_256: list[float]
    m_v: int
    top_finding: str
    top_probability: float
    model_mode: Literal["onnx", "fallback"]
    body_part: str = "chest"
    thresholds: dict[str, float] = field(default_factory=dict)
    flagged_findings: list[str] = field(default_factory=list)
    labels_order: list[str] = field(default_factory=list)
    feature_map: Optional[np.ndarray] = field(default=None, repr=False)
    classifier_weights: Optional[np.ndarray] = field(default=None, repr=False)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _softmax(x: np.ndarray) -> np.ndarray:
    shifted = x - np.max(x)
    exp = np.exp(shifted)
    return exp / max(float(np.sum(exp)), 1e-8)


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    return (vec / norm) if norm > 1e-8 else vec


def _effective_threshold(raw_thr: float, body_part: str) -> float:
    """Scale rare-class NIH chest screening cutoffs while capping common classes."""
    val = float(raw_thr)
    if body_part == "chest":
        return min(0.40, max(val, val * 2.5, 0.03))
    return val


@lru_cache(maxsize=6)
def _load_onnx_session(model_path_str: str):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = int(os.getenv("ORT_INTRA_THREADS", "2"))
    return ort.InferenceSession(
        model_path_str,
        sess_options=opts,
        providers=["CPUExecutionProvider"],
    )


def normalize_body_part(body_part: Optional[str]) -> str:
    cleaned = (body_part or "chest").strip().lower()
    if cleaned in MODEL_REGISTRY:
        return cleaned
    raise ValueError(
        f"Unsupported body_part '{body_part}'. Supported: {list(SUPPORTED_BODY_PARTS)}"
    )


def resolve_spec(weights_dir: Path, body_part: str) -> AnatomyModelSpec:
    """Merge MODEL_REGISTRY defaults with any shipped *_labels.json metadata."""
    bp = normalize_body_part(body_part)
    base = MODEL_REGISTRY[bp]
    if not base.labels_filename:
        return base

    cfg_path = weights_dir / base.labels_filename
    if not cfg_path.is_file():
        return base

    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    except Exception:
        return base

    labels = [str(lbl).lower() for lbl in cfg.get("labels", base.default_labels)]
    input_size = int(cfg.get("input_size", base.input_size))
    clahe = bool(cfg.get("clahe", base.clahe))

    raw_mean = cfg.get("mean", base.mean)
    mean = (
        (float(raw_mean), float(raw_mean), float(raw_mean))
        if isinstance(raw_mean, (int, float))
        else tuple(float(v) for v in raw_mean[:3])  # type: ignore[assignment]
    )
    raw_std = cfg.get("std", base.std)
    std = (
        (float(raw_std), float(raw_std), float(raw_std))
        if isinstance(raw_std, (int, float))
        else tuple(float(v) for v in raw_std[:3])  # type: ignore[assignment]
    )

    raw_thresh = cfg.get("thresholds") or {}
    thresholds = {
        lbl: float(raw_thresh.get(lbl, base.default_thresholds.get(lbl, 0.50)))
        for lbl in labels
    }

    return AnatomyModelSpec(
        body_part=base.body_part,
        display_name=base.display_name,
        onnx_filename=base.onnx_filename,
        weights_filename=base.weights_filename,
        labels_filename=base.labels_filename,
        default_labels=labels,
        input_size=input_size,
        clahe=clahe,
        keep_aspect=base.keep_aspect,
        mean=mean,
        std=std,
        activation=base.activation,
        tta_mode=base.tta_mode,
        default_thresholds=thresholds,
    )


class CXRVisionAnalyzer:
    """Runs multi-anatomy specialist DenseNet121 ONNX inference or deterministic fallback."""

    def __init__(self, weights_dir: str | Path | None = None) -> None:
        self.weights_dir = Path(weights_dir) if weights_dir else _DEFAULT_WEIGHTS_DIR
        self.model_path = self.weights_dir / MODEL_REGISTRY["chest"].onnx_filename
        self.cls_weights_path = self.weights_dir / MODEL_REGISTRY["chest"].weights_filename

    @property
    def has_onnx_weights(self) -> bool:
        return self.has_model("chest")

    def has_model(self, body_part: str = "chest") -> bool:
        spec = resolve_spec(self.weights_dir, body_part)
        onnx_path = self.weights_dir / spec.onnx_filename
        return onnx_path.is_file() and onnx_path.stat().st_size > 0

    def available_models(self) -> dict[str, str]:
        return {
            bp: ("onnx" if self.has_model(bp) else "fallback")
            for bp in SUPPORTED_BODY_PARTS
        }

    def get_spec(self, body_part: str = "chest") -> AnatomyModelSpec:
        return resolve_spec(self.weights_dir, body_part)

    def preprocess_bytes(
        self,
        raw_bytes: bytes,
        filename: str = "xray.png",
        body_part: str = "chest",
    ) -> XRayPreprocessResult:
        spec = self.get_spec(body_part)
        return preprocess_xray_bytes(
            raw_bytes,
            filename=filename,
            target_size=spec.input_size,
            clahe=spec.clahe,
            keep_aspect=spec.keep_aspect,
            mean=spec.mean,
            std=spec.std,
        )

    def analyze(
        self,
        tensor_nchw: np.ndarray,
        display_rgb: np.ndarray,
        body_part: str = "chest",
    ) -> VisionAnalysisOutput:
        """Analyze preprocessed NCHW X-ray tensor and return findings + Grad-CAM inputs."""
        spec = self.get_spec(body_part)
        onnx_path = self.weights_dir / spec.onnx_filename
        cls_path = self.weights_dir / spec.weights_filename

        if onnx_path.is_file() and onnx_path.stat().st_size > 0:
            return self._run_onnx(tensor_nchw, spec, onnx_path, cls_path)
        return self._run_deterministic_fallback(display_rgb, spec)

    def _run_onnx(
        self,
        tensor_nchw: np.ndarray,
        spec: AnatomyModelSpec,
        onnx_path: Path,
        cls_path: Path,
    ) -> VisionAnalysisOutput:
        session = _load_onnx_session(str(onnx_path))
        input_name = session.get_inputs()[0].name
        labels = spec.default_labels

        # Adapt tensor spatial size if caller passed pre-resized tensor at another size
        expected_h = spec.input_size
        if tensor_nchw.shape[2] != expected_h or tensor_nchw.shape[3] != expected_h:
            hwc = np.transpose(tensor_nchw[0], (1, 2, 0))
            resized = cv2.resize(hwc, (expected_h, expected_h), interpolation=cv2.INTER_AREA)
            tensor_nchw = np.transpose(resized, (2, 0, 1))[np.newaxis, ...].astype(np.float32)

        views = build_tta_views(tensor_nchw, spec.tta_mode)
        view_probs: list[np.ndarray] = []
        emb0: Optional[np.ndarray] = None
        fmap0: Optional[np.ndarray] = None

        for idx, view in enumerate(views):
            outputs = session.run(None, {input_name: view})
            logits = np.asarray(outputs[0], dtype=np.float32).reshape(-1)[: len(labels)]
            probs = _softmax(logits) if spec.activation == "softmax" else _sigmoid(logits)
            view_probs.append(probs)

            if idx == 0:
                if len(outputs) >= 2 and outputs[1].size >= 256:
                    emb0 = _l2_normalize(np.asarray(outputs[1], dtype=np.float32).reshape(-1)[:256])
                else:
                    padded = np.zeros(256, dtype=np.float32)
                    padded[: len(logits)] = logits[:256]
                    emb0 = _l2_normalize(padded)
                fmap0 = np.asarray(outputs[2], dtype=np.float32).squeeze(0) if len(outputs) >= 3 else None

        avg_probs = np.mean(view_probs, axis=0)
        findings = {
            label: round(float(avg_probs[i]), 4)
            for i, label in enumerate(labels)
        }
        thresholds = {
            label: round(
                _effective_threshold(spec.default_thresholds.get(label, 0.50), spec.body_part),
                4,
            )
            for label in labels
        }
        flagged = self._select_flagged(findings, thresholds, spec)

        cls_weights = (
            np.load(cls_path).astype(np.float32)
            if cls_path.is_file()
            else None
        )

        top_label = max(findings, key=findings.get)
        return VisionAnalysisOutput(
            findings=findings,
            embedding_256=emb0.tolist() if emb0 is not None else [0.0] * 256,
            m_v=1,
            top_finding=top_label,
            top_probability=findings[top_label],
            model_mode="onnx",
            body_part=spec.body_part,
            thresholds=thresholds,
            flagged_findings=flagged,
            labels_order=list(labels),
            feature_map=fmap0,
            classifier_weights=cls_weights,
        )

    @staticmethod
    def _select_flagged(
        findings: dict[str, float],
        thresholds: dict[str, float],
        spec: AnatomyModelSpec,
    ) -> list[str]:
        return [
            lbl
            for lbl, prob in findings.items()
            if prob >= thresholds.get(lbl, 0.50)
        ]

    @staticmethod
    def _run_deterministic_fallback(
        display_rgb: np.ndarray,
        spec: AnatomyModelSpec,
    ) -> VisionAnalysisOutput:
        """Zero-weight deterministic spatial proxy when ONNX files are absent."""
        gray = display_rgb[:, :, 0].astype(np.float32) / 255.0
        blocks = cv2.resize(gray, (7, 7), interpolation=cv2.INTER_AREA)

        center_density = float(blocks[2:5, 2:5].mean())
        lower_left = float(blocks[4:7, 4:7].mean())
        lower_right = float(blocks[4:7, 0:3].mean())
        upper_zone = float(blocks[0:2, :].mean())
        asymmetry = abs(lower_left - lower_right)

        labels = spec.default_labels
        raw_vals = [
            float(np.clip((center_density + asymmetry) * 0.45 + 0.04 * (i % 3), 0.05, 0.85))
            for i in range(len(labels))
        ]
        if spec.activation == "softmax" and raw_vals:
            total = sum(raw_vals)
            raw_vals = [v / total for v in raw_vals]
        elif spec.body_part == "chest":
            chest_proxy = {
                "cardiomegaly": float(np.clip(center_density * 0.65, 0.05, 0.85)),
                "effusion": float(np.clip(max(lower_left, lower_right) * 0.60, 0.05, 0.85)),
                "consolidation": float(np.clip((asymmetry + center_density) * 0.45, 0.05, 0.85)),
                "edema": float(np.clip((lower_left + lower_right) * 0.35, 0.05, 0.85)),
                "atelectasis": float(np.clip(asymmetry * 0.70 + 0.08, 0.05, 0.85)),
                "pneumothorax": float(np.clip((1.0 - upper_zone) * 0.30, 0.05, 0.85)),
            }
            raw_vals = [
                chest_proxy.get(lbl, float(np.clip(center_density * 0.35 + 0.05 * (i % 4), 0.05, 0.70)))
                for i, lbl in enumerate(labels)
            ]

        findings = {lbl: round(val, 4) for lbl, val in zip(labels, raw_vals)}
        thresholds = {
            lbl: round(
                _effective_threshold(spec.default_thresholds.get(lbl, 0.50), spec.body_part),
                4,
            )
            for lbl in labels
        }

        vec = np.zeros(256, dtype=np.float32)
        vec[:49] = blocks.reshape(-1)
        vec[49 : 49 + len(labels)] = [findings[k] for k in labels]
        emb = _l2_normalize(vec)

        top_label = max(findings, key=findings.get)
        return VisionAnalysisOutput(
            findings=findings,
            embedding_256=emb.tolist(),
            m_v=1,
            top_finding=top_label,
            top_probability=findings[top_label],
            model_mode="fallback",
            body_part=spec.body_part,
            thresholds=thresholds,
            flagged_findings=[],
            labels_order=list(labels),
            feature_map=blocks[np.newaxis, ...].astype(np.float32),
            classifier_weights=None,
        )


VisionRegistryAnalyzer = CXRVisionAnalyzer
