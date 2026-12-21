"""Pure NumPy/OpenCV Grad-CAM / CAM heatmap overlay renderer (zero PyTorch)."""

from __future__ import annotations

from typing import Optional

import cv2
import numpy as np


def generate_gradcam_overlay(
    display_rgb: np.ndarray,
    feature_map: Optional[np.ndarray],
    classifier_weights: Optional[np.ndarray] = None,
    class_index: int = 0,
    alpha: float = 0.42,
) -> bytes:
    """Render an anatomical CAM heatmap overlay PNG from final conv features."""
    h, w = display_rgb.shape[:2]

    if feature_map is None or feature_map.size == 0:
        # Return grayscale-RGB PNG cleanly if no spatial map was provided
        ok, buf = cv2.imencode(".png", cv2.cvtColor(display_rgb, cv2.COLOR_RGB2BGR))
        if not ok:
            raise RuntimeError("Failed to encode PNG fallback image.")
        return buf.tobytes()

    fmap = np.asarray(feature_map, dtype=np.float32)
    if fmap.ndim == 2:
        fmap = fmap[np.newaxis, ...]

    if (
        classifier_weights is not None
        and classifier_weights.ndim == 2
        and class_index < classifier_weights.shape[0]
        and classifier_weights.shape[1] == fmap.shape[0]
    ):
        weights = classifier_weights[class_index][:, np.newaxis, np.newaxis]
        cam = np.sum(weights * fmap, axis=0)
    else:
        # Energy-weighted positive activation map when linear weights aren't supplied
        cam = np.mean(np.maximum(fmap, 0.0), axis=0)

    cam = np.maximum(cam, 0.0)
    cam_min, cam_max = float(cam.min()), float(cam.max())
    if cam_max > cam_min + 1e-8:
        cam = (cam - cam_min) / (cam_max - cam_min)
    else:
        cam = np.zeros_like(cam)

    cam_resized = cv2.resize(cam, (w, h), interpolation=cv2.INTER_CUBIC)
    cam_uint8 = np.clip(cam_resized * 255.0, 0, 255).astype(np.uint8)

    heatmap_bgr = cv2.applyColorMap(cam_uint8, cv2.COLORMAP_JET)
    base_bgr = cv2.cvtColor(display_rgb, cv2.COLOR_RGB2BGR)
    blended_bgr = cv2.addWeighted(base_bgr, 1.0 - alpha, heatmap_bgr, alpha, 0.0)

    ok, png_buf = cv2.imencode(".png", blended_bgr)
    if not ok:
        raise RuntimeError("Failed to encode Grad-CAM overlay PNG.")
    return png_buf.tobytes()
