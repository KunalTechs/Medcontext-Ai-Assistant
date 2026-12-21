"""Multi-anatomy X-Ray & DICOM preprocessing (PHI stripping, CLAHE, aspect pad, TTA)."""

from __future__ import annotations

import io
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


@dataclass
class XRayPreprocessResult:
    """Preprocessed X-ray tensor paired with display RGB image and quality checks."""

    tensor: np.ndarray            # (1, 3, target_size, target_size) float32 NCHW
    display_rgb: np.ndarray       # (target_size, target_size, 3) uint8 RGB
    original_size: tuple[int, int]
    is_dicom: bool = False
    quality_warnings: list[str] = field(default_factory=list)


def _is_dicom_bytes(data: bytes, filename: str) -> bool:
    if Path(filename).suffix.lower() in {".dcm", ".dicom"}:
        return True
    return len(data) > 132 and data[128:132] == b"DICM"


def _decode_dicom_to_gray_uint8(data: bytes) -> np.ndarray:
    """Decode DICOM pixel array, apply rescale/MONOCHROME1 inversion, and drop PHI tags."""
    import pydicom

    ds = pydicom.dcmread(io.BytesIO(data), force=True)
    pixels = ds.pixel_array.astype(np.float32)

    slope = float(getattr(ds, "RescaleSlope", 1.0))
    intercept = float(getattr(ds, "RescaleIntercept", 0.0))
    pixels = pixels * slope + intercept

    if pixels.ndim == 3:
        pixels = pixels[0] if pixels.shape[0] < pixels.shape[2] else pixels.mean(axis=2)

    photometric = str(getattr(ds, "PhotometricInterpretation", "")).upper()
    p_min, p_max = float(np.percentile(pixels, 0.5)), float(np.percentile(pixels, 99.5))
    if p_max <= p_min:
        p_min, p_max = float(pixels.min()), float(pixels.max())
    denom = max(p_max - p_min, 1e-5)
    norm = np.clip((pixels - p_min) / denom, 0.0, 1.0)

    if photometric == "MONOCHROME1":
        norm = 1.0 - norm

    return (norm * 255.0).astype(np.uint8)


def resize_with_pad(gray: np.ndarray, size: int) -> np.ndarray:
    """Resize grayscale X-ray preserving aspect ratio and zero-padding into square canvas."""
    h, w = gray.shape[:2]
    scale = size / float(max(h, w))
    nh, nw = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
    resized = cv2.resize(gray, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((size, size), dtype=np.uint8)
    top, left = (size - nh) // 2, (size - nw) // 2
    canvas[top:top + nh, left:left + nw] = resized
    return canvas


def _as_channel_vec(val: float | Sequence[float]) -> np.ndarray:
    if isinstance(val, (int, float)):
        return np.array([float(val), float(val), float(val)], dtype=np.float32)
    arr = np.asarray(list(val), dtype=np.float32).reshape(-1)
    if arr.size == 1:
        return np.repeat(arr, 3)
    return arr[:3]


def preprocess_xray_bytes(
    data: bytes,
    filename: str = "xray.png",
    target_size: int = 224,
    *,
    clahe: bool = True,
    keep_aspect: bool = False,
    mean: float | Sequence[float] = _IMAGENET_MEAN,
    std: float | Sequence[float] = _IMAGENET_STD,
) -> XRayPreprocessResult:
    """Decode PNG/JPEG/DICOM X-ray, run quality checks, and format to model contract."""
    if not data:
        raise ValueError("Uploaded X-ray file is empty.")

    warnings: list[str] = []
    is_dicom = _is_dicom_bytes(data, filename)

    if is_dicom:
        gray = _decode_dicom_to_gray_uint8(data)
    else:
        arr = np.frombuffer(data, dtype=np.uint8)
        decoded = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
        if decoded is None:
            raise ValueError(f"Unable to decode X-ray image: {filename}")
        gray = decoded

    orig_h, orig_w = gray.shape[:2]
    if min(orig_h, orig_w) < 128:
        warnings.append(f"Low input resolution ({orig_w}x{orig_h}); visual accuracy may degrade.")

    aspect = orig_w / max(orig_h, 1)
    if aspect < 0.35 or aspect > 2.5:
        warnings.append(f"Unusual X-ray aspect ratio ({aspect:.2f}).")

    if float(gray.std()) < 8.0:
        warnings.append("Extremely low image contrast detected.")

    if clahe:
        clahe_op = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        processed = clahe_op.apply(gray)
    else:
        processed = gray

    if keep_aspect:
        resized = resize_with_pad(processed, target_size)
    else:
        resized = cv2.resize(processed, (target_size, target_size), interpolation=cv2.INTER_AREA)

    display_rgb = cv2.cvtColor(resized, cv2.COLOR_GRAY2RGB)
    float_rgb = display_rgb.astype(np.float32) / 255.0
    mean_v = _as_channel_vec(mean)
    std_v = _as_channel_vec(std)
    norm_rgb = (float_rgb - mean_v) / std_v
    tensor = np.transpose(norm_rgb, (2, 0, 1))[np.newaxis, ...].astype(np.float32)

    return XRayPreprocessResult(
        tensor=tensor,
        display_rgb=display_rgb,
        original_size=(orig_w, orig_h),
        is_dicom=is_dicom,
        quality_warnings=warnings,
    )


def build_tta_views(tensor_nchw: np.ndarray, tta_mode: str) -> list[np.ndarray]:
    """Generate deterministic TTA input views matching training/eval notebooks."""
    if tta_mode == "flip_2view":
        flipped = np.ascontiguousarray(tensor_nchw[:, :, :, ::-1])
        return [tensor_nchw, flipped]

    if tta_mode == "chest_3view":
        flipped = np.ascontiguousarray(tensor_nchw[:, :, :, ::-1])
        h, w = tensor_nchw.shape[2], tensor_nchw.shape[3]
        crop = min(8, max(1, min(h, w) // 20))
        # Zoom crop in NCHW: convert CHW -> HWC, resize bilinear, back to NCHW
        chw = tensor_nchw[0, :, crop : h - crop, crop : w - crop]
        hwc = np.transpose(chw, (1, 2, 0))
        zoom_hwc = cv2.resize(hwc, (w, h), interpolation=cv2.INTER_LINEAR)
        zoom = np.transpose(zoom_hwc, (2, 0, 1))[np.newaxis, ...].astype(np.float32)
        return [tensor_nchw, flipped, zoom]

    return [tensor_nchw]
