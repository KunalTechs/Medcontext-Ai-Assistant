"""Ablation benchmark script: Vision-Only vs Text-Only vs Multimodal Gated Fusion."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def binary_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Compute ROC AUC cleanly using rank statistics (zero heavy dependencies)."""
    pos = y_score[y_true == 1]
    neg = y_score[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    wins = 0.0
    for p in pos:
        wins += float((p > neg).sum()) + 0.5 * float((p == neg).sum())
    return wins / float(len(pos) * len(neg))


def binary_f1(y_true: np.ndarray, y_score: np.ndarray, threshold: float = 0.5) -> float:
    preds = (y_score >= threshold).astype(int)
    tp = int(((preds == 1) & (y_true == 1)).sum())
    fp = int(((preds == 1) & (y_true == 0)).sum())
    fn = int(((preds == 0) & (y_true == 1)).sum())
    denom = 2 * tp + fp + fn
    return (2.0 * tp / denom) if denom > 0 else 0.0


def evaluate_predictions(predictions_npz: Path) -> dict[str, dict[str, float]]:
    data = np.load(predictions_npz)
    y_true = data["y_true"].astype(int)
    results = {}
    for key in ("vision_only", "text_only", "concat_fusion", "gated_fusion"):
        if key in data:
            scores = data[key].astype(float)
            results[key] = {
                "auroc": round(binary_auroc(y_true, scores), 4),
                "f1": round(binary_f1(y_true, scores), 4),
            }
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate multimodal ablation ROC/F1 report.")
    parser.add_argument("--predictions", type=Path, required=True, help="Path to .npz test predictions")
    parser.add_argument("--out-json", type=Path, default=Path("ablation_metrics.json"))
    args = parser.parse_args()

    metrics = evaluate_predictions(args.predictions)
    args.out_json.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
