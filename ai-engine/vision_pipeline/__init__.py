"""Chest X-Ray preprocessing, DenseNet121 ONNX inference, and Grad-CAM ROI overlay pipeline."""

from .gradcam import generate_gradcam_overlay
from .onnx_inference import (
    CXR_PATHOLOGY_LABELS,
    MODEL_REGISTRY,
    SUPPORTED_BODY_PARTS,
    AnatomyModelSpec,
    CXRVisionAnalyzer,
    VisionAnalysisOutput,
    VisionRegistryAnalyzer,
    normalize_body_part,
)
from .preprocessing import XRayPreprocessResult, preprocess_xray_bytes

__all__ = [
    "AnatomyModelSpec",
    "CXR_PATHOLOGY_LABELS",
    "CXRVisionAnalyzer",
    "MODEL_REGISTRY",
    "SUPPORTED_BODY_PARTS",
    "VisionAnalysisOutput",
    "VisionRegistryAnalyzer",
    "XRayPreprocessResult",
    "generate_gradcam_overlay",
    "normalize_body_part",
    "preprocess_xray_bytes",
]
