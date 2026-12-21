"""[FUTURE EXTENSION] Toggleable Differential Research Module (disabled by default)."""

from .evidence_matrix import build_evidence_matrix
from .hypothesis_ranker import DifferentialHypothesis, rank_differential_hypotheses

__all__ = [
    "DifferentialHypothesis",
    "build_evidence_matrix",
    "rank_differential_hypotheses",
]
