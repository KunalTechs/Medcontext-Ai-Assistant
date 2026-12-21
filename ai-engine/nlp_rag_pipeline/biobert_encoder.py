"""INT8 Quantized BioBERT ONNX encoder with zero-weight deterministic fallback."""

from __future__ import annotations

import hashlib
import os
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Literal

import numpy as np

_DEFAULT_WEIGHTS_DIR = Path(__file__).resolve().parent.parent / "weights"

_CLINICAL_TERMS = (
    "fever",
    "cough",
    "dyspnea",
    "shortness of breath",
    "chest pain",
    "pleural effusion",
    "consolidation",
    "edema",
    "orthopnea",
    "hemoptysis",
    "tachypnea",
    "wheezing",
    "fatigue",
    "anemia",
    "hypertension",
    "diabetes",
    "chronic kidney disease",
    "hypoxia",
    "palpitations",
    "weight loss",
)

_NEGATION_TRIGGER = re.compile(
    r"\b(?:no|denies|denied|without|absent|negative for|rules? out)\b",
    re.IGNORECASE,
)
_CLAUSE_BREAK = re.compile(r"(?:[.;!\n]|but\b|however\b|\bhas\b|\bhave\b|\breports?\b)", re.IGNORECASE)


@dataclass
class NLPEncodingOutput:
    """Output from frozen Bio_Discharge_Summary_BERT clinical note encoder (768-d)."""

    embedding_768: list[float]
    m_t: int
    present_entities: list[str] = field(default_factory=list)
    negated_entities: list[str] = field(default_factory=list)
    model_mode: Literal["onnx", "fallback"] = "fallback"


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    return (vec / norm) if norm > 1e-8 else vec


def extract_clinical_entities(text: str) -> tuple[list[str], list[str]]:
    """Deterministic negation-aware clinical symptom/condition extractor."""
    if not text or not text.strip():
        return [], []

    lowered = text.lower()
    present: list[str] = []
    negated: list[str] = []

    for term in _CLINICAL_TERMS:
        for match in re.finditer(rf"\b{re.escape(term)}\b", lowered):
            window_start = max(0, match.start() - 45)
            prefix = lowered[window_start : match.start()]
            # Restrict negation scope to the current clause
            parts = _CLAUSE_BREAK.split(prefix)
            clause_prefix = parts[-1] if parts else prefix
            if _NEGATION_TRIGGER.search(clause_prefix):
                if term not in negated:
                    negated.append(term)
            else:
                if term not in present:
                    present.append(term)

    # Remove from present if explicitly negated elsewhere in the same short note
    present = [t for t in present if t not in negated]
    return present, negated


@lru_cache(maxsize=2)
def _load_biobert_onnx(model_path_str: str):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = int(os.getenv("ORT_INTRA_THREADS", "2"))
    return ort.InferenceSession(
        model_path_str,
        sess_options=opts,
        providers=["CPUExecutionProvider"],
    )


@lru_cache(maxsize=2)
def _load_tokenizer(tokenizer_path_str: str):
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(tokenizer_path_str)
    tok.enable_truncation(max_length=256)
    tok.enable_padding(length=256)
    return tok


class BioBERTEncoder:
    """Encodes clinical notes into universal L2-normalized 768-d embeddings (INT8 ONNX or fallback)."""

    def __init__(self, weights_dir: str | Path | None = None) -> None:
        self.weights_dir = Path(weights_dir) if weights_dir else _DEFAULT_WEIGHTS_DIR
        self.model_path = self.weights_dir / "biobert_int8.onnx"
        self.tokenizer_path = self.weights_dir / "biobert_tokenizer.json"

    @property
    def has_onnx_weights(self) -> bool:
        return (
            self.model_path.is_file()
            and self.model_path.stat().st_size > 0
            and self.tokenizer_path.is_file()
        )

    def encode(self, text: str) -> NLPEncodingOutput:
        """Encode clinical notes into 768-d vector; returns zero vector and m_t=0 if blank."""
        cleaned = (text or "").strip()
        if not cleaned:
            return NLPEncodingOutput(
                embedding_768=[0.0] * 768,
                m_t=0,
                present_entities=[],
                negated_entities=[],
                model_mode="onnx" if self.has_onnx_weights else "fallback",
            )

        present, negated = extract_clinical_entities(cleaned)
        if self.has_onnx_weights:
            vec = self._encode_onnx(cleaned)
            mode: Literal["onnx", "fallback"] = "onnx"
        else:
            vec = self._encode_deterministic_fallback(cleaned)
            mode = "fallback"

        return NLPEncodingOutput(
            embedding_768=vec.tolist(),
            m_t=1,
            present_entities=present,
            negated_entities=negated,
            model_mode=mode,
        )

    def _encode_onnx(self, text: str) -> np.ndarray:
        tokenizer = _load_tokenizer(str(self.tokenizer_path))
        session = _load_biobert_onnx(str(self.model_path))

        encoded = tokenizer.encode(text)
        input_ids = np.array([encoded.ids], dtype=np.int64)
        attention_mask = np.array([encoded.attention_mask], dtype=np.int64)

        feed: dict[str, np.ndarray] = {}
        input_names = {inp.name for inp in session.get_inputs()}
        if "input_ids" in input_names:
            feed["input_ids"] = input_ids
        if "attention_mask" in input_names:
            feed["attention_mask"] = attention_mask
        if "token_type_ids" in input_names:
            feed["token_type_ids"] = np.zeros_like(input_ids, dtype=np.int64)

        outputs = session.run(None, feed)
        first = np.asarray(outputs[0], dtype=np.float32)

        # Support pre-pooled (1, 768) or token-level hidden states (1, seq, 768)
        if first.ndim == 2 and first.shape[1] == 768:
            pooled = first[0]
        elif first.ndim == 3:
            mask = attention_mask[0][:, np.newaxis].astype(np.float32)
            pooled = (first[0] * mask).sum(axis=0) / max(float(mask.sum()), 1.0)
        else:
            flat = first.reshape(-1)
            pooled = flat[:768] if flat.shape[0] >= 768 else np.pad(flat, (0, 768 - flat.shape[0]))

        return _l2_normalize(pooled.astype(np.float32))

    @staticmethod
    def _encode_deterministic_fallback(text: str) -> np.ndarray:
        """Signed feature-hashed 768-d clinical unigram+bigram embedding (zero weights)."""
        tokens = re.findall(r"[a-z0-9]+", text.lower())
        if not tokens:
            return np.zeros(768, dtype=np.float32)

        features = list(tokens) + [f"{tokens[i]}_{tokens[i + 1]}" for i in range(len(tokens) - 1)]
        vec = np.zeros(768, dtype=np.float32)

        for feat in features:
            digest = hashlib.sha256(feat.encode("utf-8")).digest()
            bucket = int.from_bytes(digest[:2], "little") % 768
            sign = 1.0 if (digest[2] & 1) == 0 else -1.0
            vec[bucket] += sign

        return _l2_normalize(vec)
