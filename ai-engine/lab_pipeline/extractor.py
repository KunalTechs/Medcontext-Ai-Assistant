"""Hybrid Lab Report Extractor (PyMuPDF coordinate parser + RapidOCR/PaddleOCR fallback).

Digital PDFs are parsed directly via PyMuPDF word bounding boxes clustered by
vertical row position. Pages with sparse/missing digital text are rendered at
300 DPI and passed through RapidOCR (ONNX Runtime running PP-OCR weights) or an
optional PaddleOCR backend.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from datetime import date, datetime
from functools import lru_cache
from pathlib import Path
from statistics import median
from typing import Optional, Protocol

import cv2
import fitz  # PyMuPDF
import numpy as np

from .reference_rules import canonicalize_test_name, normalize_unit_and_value
from .rule_engine import LabRuleEngine
from .schemas import (
    ExtractionMethod,
    LabExtractionRequestContext,
    LabExtractionResponse,
    LabFlag,
    LabObservation,
    Sex,
)


@dataclass
class _WordBox:
    x0: float
    y0: float
    x1: float
    y1: float
    text: str
    confidence: float = 1.0

    @property
    def y_center(self) -> float:
        return (self.y0 + self.y1) / 2.0

    @property
    def height(self) -> float:
        return max(1.0, self.y1 - self.y0)


class OCRBackend(Protocol):
    """Protocol for pluggable OCR engines returning word/line bounding boxes."""

    def recognize(self, image_bgr: np.ndarray) -> list[_WordBox]:
        ...


class RapidOCRBackend:
    """Default zero-cost CPU OCR backend using PP-OCR models via ONNX Runtime."""

    def __init__(self) -> None:
        self._engine = None

    def _get_engine(self):
        if self._engine is None:
            from rapidocr_onnxruntime import RapidOCR

            self._engine = RapidOCR()
        return self._engine

    def recognize(self, image_bgr: np.ndarray) -> list[_WordBox]:
        engine = self._get_engine()
        result, _ = engine(image_bgr)
        if not result:
            return []
        boxes: list[_WordBox] = []
        for item in result:
            poly, text, conf = item[0], str(item[1]).strip(), float(item[2])
            if not text:
                continue
            xs = [pt[0] for pt in poly]
            ys = [pt[1] for pt in poly]
            boxes.append(
                _WordBox(
                    x0=float(min(xs)),
                    y0=float(min(ys)),
                    x1=float(max(xs)),
                    y1=float(max(ys)),
                    text=text,
                    confidence=max(0.0, min(1.0, conf)),
                )
            )
        return boxes


class PaddleOCRBackend:
    """Optional PaddleOCR backend selected via OCR_BACKEND=paddleocr."""

    def __init__(self) -> None:
        self._engine = None

    def _get_engine(self):
        if self._engine is None:
            from paddleocr import PaddleOCR

            self._engine = PaddleOCR(use_angle_cls=True, lang="en", show_log=False)
        return self._engine

    def recognize(self, image_bgr: np.ndarray) -> list[_WordBox]:
        engine = self._get_engine()
        result = engine.ocr(image_bgr, cls=True)
        if not result or not result[0]:
            return []
        boxes: list[_WordBox] = []
        for item in result[0]:
            poly, (text, conf) = item[0], item[1]
            text = str(text).strip()
            if not text:
                continue
            xs = [pt[0] for pt in poly]
            ys = [pt[1] for pt in poly]
            boxes.append(
                _WordBox(
                    x0=float(min(xs)),
                    y0=float(min(ys)),
                    x1=float(max(xs)),
                    y1=float(max(ys)),
                    text=text,
                    confidence=max(0.0, min(1.0, float(conf))),
                )
            )
        return boxes


_HEADER_SKIP_PATTERNS = (
    "test name",
    "investigation",
    "parameter",
    "observed value",
    "result",
    "biological ref",
    "reference interval",
    "reference range",
    "normal range",
    "patient name",
    "age / sex",
    "referred by",
    "sample type",
    "specimen",
    "end of report",
    "laboratory",
    "diagnostics",
    "page ",
    "printed on",
    "collected on",
    "reported on",
    "method:",
)

_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}

_DATE_PATTERNS = [
    r"(?:report\s*date|reported\s*on|collection\s*date|collected\s*on|sample\s*date|date)\s*[:\-]?\s*(\d{1,2}[/-]\d{1,2}[/-]\d{2,4})",
    r"(?:report\s*date|reported\s*on|collection\s*date|collected\s*on|sample\s*date|date)\s*[:\-]?\s*(\d{1,2}[\s\-][A-Za-z]{3,9}[\s\-,]*\d{2,4})",
    r"(?:report\s*date|reported\s*on|collection\s*date|collected\s*on|sample\s*date|date)\s*[:\-]?\s*(\d{4}[/-]\d{1,2}[/-]\d{1,2})",
    r"\b(\d{1,2}[\s\-](?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*[\s\-,]*\d{4})\b",
    r"\b(\d{1,2}[/-]\d{1,2}[/-]\d{4})\b",
    r"\b(\d{4}-\d{2}-\d{2})\b",
]

_DATE_FORMATS = (
    "%d/%m/%Y",
    "%d-%m-%Y",
    "%d/%m/%y",
    "%d-%m-%y",
    "%Y-%m-%d",
    "%Y/%m/%d",
    "%d-%b-%Y",
    "%d %b %Y",
    "%d-%B-%Y",
    "%d %B %Y",
    "%d %b, %Y",
)

# Matches numeric value tokens such as "11.2", "8,500", "< 0.5", ">400"
_VALUE_REGEX = re.compile(r"^([<>]=?\s*)?(\d{1,3}(?:,\d{3})+|\d+)(?:\.(\d+))?$")
_RANGE_DASH_REGEX = re.compile(
    r"(\d+(?:\.\d+)?)\s*(?:-|–|—|to)\s*(\d+(?:\.\d+)?)", re.IGNORECASE
)
_RANGE_UPPER_REGEX = re.compile(r"(?:<=|<|up\s*to|below)\s*(\d+(?:\.\d+)?)", re.IGNORECASE)
_RANGE_LOWER_REGEX = re.compile(r"(?:>=|>|above)\s*(\d+(?:\.\d+)?)", re.IGNORECASE)
_UNIT_TOKEN_REGEX = re.compile(
    r"^(?:"
    r"g/dl|gm/dl|g/l|gm/l|gm%|g%|mg/dl|mg%|mg/l|ug/dl|ng/ml|pg/ml|pg|fl|"
    r"mmol/l|meq/l|umol/l|u/l|iu/l|uiu/ml|miu/ml|mm/hr|%|"
    r"(?:10\^3|10e3|k|thou|x10\^3|×?10[³\^3]|lakhs?|lacs?|mill?|million|10\^6|10e6|10[⁶]|cells?)?/"
    r"(?:ul|µl|μl|cumm|cu\.mm|mm3|l)|"
    r"×?10[⁹\^9]/l|×?10\^12/l"
    r")$",
    re.IGNORECASE,
)


@lru_cache(maxsize=2)
def _get_cached_ocr_backend(choice: str) -> OCRBackend:
    """Cache OCR backend instance per process so ONNX models load only once."""
    if choice == "paddleocr":
        return PaddleOCRBackend()
    return RapidOCRBackend()


def _create_default_ocr_backend() -> OCRBackend:
    choice = os.getenv("OCR_BACKEND", "rapidocr").strip().lower()
    return _get_cached_ocr_backend(choice)


class LabReportExtractor:
    """Extracts and normalizes structured lab observations from PDFs and images."""

    def __init__(
        self,
        ocr_backend: Optional[OCRBackend] = None,
        rule_engine: Optional[LabRuleEngine] = None,
        min_digital_chars: int = 40,
        ocr_dpi: int = 300,
        max_pages: int = 20,
        max_ocr_dim: int = 2200,
    ) -> None:
        self.ocr_backend = ocr_backend or _create_default_ocr_backend()
        self.rule_engine = rule_engine or LabRuleEngine()
        self.min_digital_chars = min_digital_chars
        self.ocr_dpi = ocr_dpi
        self.max_pages = max_pages
        self.max_ocr_dim = max_ocr_dim

    def extract_file(
        self,
        file_path: str | Path,
        context: Optional[LabExtractionRequestContext] = None,
    ) -> LabExtractionResponse:
        """Extract lab observations from a PDF or scanned image file path."""
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"Lab report file not found: {path}")

        if path.suffix.lower() in _IMAGE_EXTENSIONS:
            image = cv2.imread(str(path))
            if image is None:
                raise ValueError(f"Unable to decode image file: {path}")
            return self._extract_from_image_array(image, context=context)

        with fitz.open(str(path)) as doc:
            return self._extract_from_pdf_doc(doc, context=context)

    def extract_bytes(
        self,
        data: bytes,
        filename: str = "report.pdf",
        context: Optional[LabExtractionRequestContext] = None,
    ) -> LabExtractionResponse:
        """Extract lab observations from raw PDF or image bytes."""
        suffix = Path(filename).suffix.lower()
        if suffix in _IMAGE_EXTENSIONS:
            arr = np.frombuffer(data, dtype=np.uint8)
            image = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError(f"Unable to decode image bytes for {filename}")
            return self._extract_from_image_array(image, context=context)

        with fitz.open(stream=data, filetype="pdf") as doc:
            return self._extract_from_pdf_doc(doc, context=context)

    def _extract_from_image_array(
        self,
        image_bgr: np.ndarray,
        context: Optional[LabExtractionRequestContext] = None,
    ) -> LabExtractionResponse:
        preprocessed = self._preprocess_for_ocr(image_bgr, max_dim=self.max_ocr_dim)
        boxes = self.ocr_backend.recognize(preprocessed)
        rows = self._cluster_boxes_into_rows(boxes, is_ocr=True)
        full_text = "\n".join(" ".join(cells) for cells in rows)
        report_date = self._extract_report_date(full_text) or (
            context.fallback_date if context else None
        )

        observations, unparsed = self._parse_rows(
            rows=rows,
            page_num=1,
            method=ExtractionMethod.IMAGE_OCR,
            report_date=report_date,
        )
        deduped = self._deduplicate_observations(observations)
        evaluated = self.rule_engine.evaluate_all(deduped, context=context)
        return self._build_response(
            observations=evaluated,
            unparsed=unparsed,
            report_date=report_date,
            total_pages=1,
            ocr_pages=[1],
            context=context,
        )

    def _extract_from_pdf_doc(
        self,
        doc: fitz.Document,
        context: Optional[LabExtractionRequestContext] = None,
    ) -> LabExtractionResponse:
        all_observations: list[LabObservation] = []
        all_unparsed: list[str] = []
        ocr_pages: list[int] = []
        warnings: list[str] = []
        page_texts: list[str] = []
        page_rows_with_meta: list[tuple[int, ExtractionMethod, list[list[str]]]] = []

        total_doc_pages = len(doc)
        pages_to_process = min(total_doc_pages, self.max_pages)
        if total_doc_pages > self.max_pages:
            warnings.append(
                f"Document has {total_doc_pages} pages; truncated to {self.max_pages} pages for safety."
            )

        for idx in range(pages_to_process):
            page = doc[idx]
            page_num = idx + 1
            digital_text = page.get_text("text") or ""
            stripped_chars = len(re.sub(r"\s+", "", digital_text))

            if stripped_chars >= self.min_digital_chars:
                words = page.get_text("words")
                boxes = [
                    _WordBox(
                        x0=float(w[0]),
                        y0=float(w[1]),
                        x1=float(w[2]),
                        y1=float(w[3]),
                        text=str(w[4]).strip(),
                        confidence=1.0,
                    )
                    for w in words
                    if str(w[4]).strip()
                ]
                rows = self._cluster_boxes_into_rows(boxes, is_ocr=False)
                method = ExtractionMethod.PYMUPDF
                page_texts.append(digital_text)
            else:
                pix = page.get_pixmap(dpi=self.ocr_dpi, alpha=False)
                img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(
                    pix.height, pix.width, pix.n
                )
                img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
                preprocessed = self._preprocess_for_ocr(img_bgr, max_dim=self.max_ocr_dim)
                boxes = self.ocr_backend.recognize(preprocessed)
                rows = self._cluster_boxes_into_rows(boxes, is_ocr=True)
                method = ExtractionMethod.OCR
                ocr_pages.append(page_num)
                page_texts.append("\n".join(" ".join(c) for c in rows))
                if not boxes:
                    warnings.append(f"No OCR text detected on page {page_num}.")

            page_rows_with_meta.append((page_num, method, rows))

        combined_text = "\n".join(page_texts)
        report_date = self._extract_report_date(combined_text) or (
            context.fallback_date if context else None
        )

        for page_num, method, rows in page_rows_with_meta:
            obs, unparsed = self._parse_rows(
                rows=rows,
                page_num=page_num,
                method=method,
                report_date=report_date,
            )
            all_observations.extend(obs)
            all_unparsed.extend(unparsed)

        deduped = self._deduplicate_observations(all_observations)
        evaluated = self.rule_engine.evaluate_all(deduped, context=context)
        return self._build_response(
            observations=evaluated,
            unparsed=all_unparsed,
            report_date=report_date,
            total_pages=total_doc_pages,
            ocr_pages=ocr_pages,
            context=context,
            warnings=warnings,
        )

    @classmethod
    def _preprocess_for_ocr(
        cls,
        image_bgr: np.ndarray,
        max_dim: int = 2200,
    ) -> np.ndarray:
        """Resize oversized scans, deskew tilted photos, and enhance contrast with CLAHE."""
        h, w = image_bgr.shape[:2]
        longest = max(h, w)
        if longest > max_dim:
            scale = max_dim / float(longest)
            image_bgr = cv2.resize(
                image_bgr,
                (int(w * scale), int(h * scale)),
                interpolation=cv2.INTER_AREA,
            )

        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        gray = cls._deskew_gray(gray)
        clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)
        return cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)

    @staticmethod
    def _deskew_gray(gray: np.ndarray) -> np.ndarray:
        """Estimate tilt from horizontal text-line contours and deskew if angle is 1-15 deg."""
        _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 3))
        dilated = cv2.dilate(thresh, kernel, iterations=1)
        contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        angles: list[float] = []
        for cnt in contours:
            rect = cv2.minAreaRect(cnt)
            rw, rh = rect[1]
            angle = rect[2]
            if rw == 0 or rh == 0:
                continue
            long_side = max(rw, rh)
            short_side = min(rw, rh)
            if long_side < 60 or long_side < 3.0 * short_side:
                continue
            # Normalize OpenCV angle so it reflects tilt of the long horizontal axis
            if rw < rh:
                angle = angle - 90.0
            if -15.0 <= angle <= 15.0:
                angles.append(angle)

        if len(angles) < 2:
            return gray

        med_angle = float(median(angles))
        if abs(med_angle) < 1.0:
            return gray

        h, w = gray.shape[:2]
        center = (w / 2.0, h / 2.0)
        rot_mat = cv2.getRotationMatrix2D(center, med_angle, 1.0)
        return cv2.warpAffine(
            gray,
            rot_mat,
            (w, h),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=255,
        )

    @staticmethod
    def _deduplicate_observations(
        observations: list[LabObservation],
    ) -> list[LabObservation]:
        """Keep first occurrence for exact duplicate (test_name, value, source_page) rows."""
        seen: set[tuple[str, float, int]] = set()
        unique: list[LabObservation] = []
        for obs in observations:
            key = (obs.test_name, obs.value, obs.source_page)
            if key in seen:
                continue
            seen.add(key)
            unique.append(obs)
        return unique

    @staticmethod
    def _cluster_boxes_into_rows(
        boxes: list[_WordBox],
        is_ocr: bool,
    ) -> list[list[str]]:
        """Group word boxes into vertical rows and merge nearby horizontal tokens into cells."""
        if not boxes:
            return []

        med_height = median(b.height for b in boxes)
        y_tol = max(4.0, min(20.0, med_height * 0.6))
        x_cell_gap = max(14.0 if is_ocr else 8.0, med_height * (1.2 if is_ocr else 0.85))

        sorted_boxes = sorted(boxes, key=lambda b: (b.y_center, b.x0))
        row_groups: list[list[_WordBox]] = []

        for box in sorted_boxes:
            if not row_groups:
                row_groups.append([box])
                continue
            current_row = row_groups[-1]
            row_y = sum(b.y_center for b in current_row) / len(current_row)
            if abs(box.y_center - row_y) <= y_tol:
                current_row.append(box)
            else:
                row_groups.append([box])

        rows_of_cells: list[list[str]] = []
        for row in row_groups:
            row.sort(key=lambda b: b.x0)
            cells: list[str] = []
            current_tokens: list[str] = [row[0].text]
            prev_x1 = row[0].x1

            for box in row[1:]:
                if (box.x0 - prev_x1) <= x_cell_gap:
                    current_tokens.append(box.text)
                else:
                    cells.append(" ".join(current_tokens).strip())
                    current_tokens = [box.text]
                prev_x1 = max(prev_x1, box.x1)

            if current_tokens:
                cells.append(" ".join(current_tokens).strip())
            rows_of_cells.append([c for c in cells if c])

        return rows_of_cells

    @classmethod
    def _extract_report_date(cls, text: str) -> Optional[date]:
        for pattern in _DATE_PATTERNS:
            match = re.search(pattern, text, flags=re.IGNORECASE)
            if not match:
                continue
            raw_date = re.sub(r"\s+", " ", match.group(1).strip())
            for fmt in _DATE_FORMATS:
                try:
                    return datetime.strptime(raw_date, fmt).date()
                except ValueError:
                    continue
        return None

    def _parse_rows(
        self,
        rows: list[list[str]],
        page_num: int,
        method: ExtractionMethod,
        report_date: Optional[date],
    ) -> tuple[list[LabObservation], list[str]]:
        observations: list[LabObservation] = []
        unparsed: list[str] = []

        for cells in rows:
            joined = " | ".join(cells)
            lowered = joined.lower()
            if len(cells) < 2 or any(skip in lowered for skip in _HEADER_SKIP_PATTERNS):
                continue

            obs = self._parse_single_row(
                cells=cells,
                page_num=page_num,
                method=method,
                report_date=report_date,
            )
            if obs is not None:
                observations.append(obs)
            elif any(ch.isdigit() for ch in joined) and len(joined) > 6:
                unparsed.append(" ".join(cells))

        return observations, unparsed

    def _parse_single_row(
        self,
        cells: list[str],
        page_num: int,
        method: ExtractionMethod,
        report_date: Optional[date],
    ) -> Optional[LabObservation]:
        # Re-split single multi-space OCR cells if columns were close together
        tokens: list[str] = []
        for cell in cells:
            tokens.append(cell)

        # Find the first cell (after cell 0) that looks like a standalone lab result value
        val_idx: Optional[int] = None
        parsed_value: Optional[float] = None
        raw_value_str = ""
        inline_unit = ""

        for idx in range(1, len(tokens)):
            candidate = tokens[idx].strip()
            num, raw_val, unit_tail = self._parse_value_cell(candidate)
            if num is not None:
                val_idx = idx
                parsed_value = num
                raw_value_str = raw_val
                inline_unit = unit_tail
                break

        # Fallback: single-line regex when Test Name and Value merged into one cell
        if val_idx is None:
            merged_line = " ".join(tokens)
            obs_inline = self._parse_merged_line(merged_line, page_num, method, report_date)
            return obs_inline

        raw_name = " ".join(tokens[:val_idx]).strip(" :-|")
        if not raw_name or len(raw_name) < 2 or raw_name.replace(".", "").isdigit():
            return None

        trailing_cells = tokens[val_idx + 1 :]
        raw_unit, ref_low, ref_high, ref_text = self._extract_unit_and_range(
            inline_unit=inline_unit,
            trailing_cells=trailing_cells,
        )

        canonical_name, display_name, is_canonical = canonicalize_test_name(raw_name)
        norm_value, norm_unit = normalize_unit_and_value(
            canonical_name=canonical_name,
            value=parsed_value,
            raw_unit=raw_unit,
        )

        return LabObservation(
            test_name=canonical_name,
            display_name=display_name,
            raw_name=raw_name,
            value=norm_value,
            raw_value=raw_value_str,
            unit=norm_unit,
            raw_unit=raw_unit,
            ref_low=ref_low,
            ref_high=ref_high,
            ref_range_text=ref_text,
            observed_date=report_date,
            flag=LabFlag.UNKNOWN,
            flag_source="unknown",
            extraction_method=method,
            source_page=page_num,
            confidence=1.0 if method == ExtractionMethod.PYMUPDF else 0.9,
            is_canonical=is_canonical,
        )

    def _parse_merged_line(
        self,
        line: str,
        page_num: int,
        method: ExtractionMethod,
        report_date: Optional[date],
    ) -> Optional[LabObservation]:
        """Fallback parser when a row collapsed into a single text line."""
        match = re.match(
            r"^([A-Za-z][A-Za-z0-9\s\(\)\.\+\/\-]{1,50}?)\s+"
            r"([<>]=?\s*\d+(?:,\d{3})*(?:\.\d+)?|\d+(?:,\d{3})*(?:\.\d+)?)\s*"
            r"(?:H|L|HIGH|LOW|\*)?\s*(.*)$",
            line.strip(),
            flags=re.IGNORECASE,
        )
        if not match:
            return None

        raw_name = match.group(1).strip(" :-|")
        raw_val_token = match.group(2).strip()
        rest = match.group(3).strip()

        num, raw_val, _ = self._parse_value_cell(raw_val_token)
        if num is None:
            return None

        trailing = rest.split() if rest else []
        raw_unit, ref_low, ref_high, ref_text = self._extract_unit_and_range(
            inline_unit="",
            trailing_cells=trailing,
        )
        canonical_name, display_name, is_canonical = canonicalize_test_name(raw_name)
        norm_value, norm_unit = normalize_unit_and_value(
            canonical_name=canonical_name,
            value=num,
            raw_unit=raw_unit,
        )
        return LabObservation(
            test_name=canonical_name,
            display_name=display_name,
            raw_name=raw_name,
            value=norm_value,
            raw_value=raw_val,
            unit=norm_unit,
            raw_unit=raw_unit,
            ref_low=ref_low,
            ref_high=ref_high,
            ref_range_text=ref_text,
            observed_date=report_date,
            flag=LabFlag.UNKNOWN,
            flag_source="unknown",
            extraction_method=method,
            source_page=page_num,
            confidence=0.85,
            is_canonical=is_canonical,
        )

    @staticmethod
    def _parse_value_cell(cell: str) -> tuple[Optional[float], str, str]:
        """Parse numeric reading from a cell, normalizing OCR digit confusions safely."""
        cleaned = re.sub(r"\s+(?:H|L|HIGH|LOW|\*+)$", "", cell.strip(), flags=re.IGNORECASE)
        parts = cleaned.split(maxsplit=1)
        first = parts[0]
        # Handle "< 0.5" where space separated operator and digits
        if first in {"<", ">", "<=", ">="} and len(parts) > 1:
            subparts = parts[1].split(maxsplit=1)
            candidate = f"{first}{subparts[0]}"
            tail = subparts[1] if len(subparts) > 1 else ""
        else:
            candidate = first
            tail = parts[1] if len(parts) > 1 else ""

        # Conservative OCR typo repair only when token already contains a digit
        if any(ch.isdigit() for ch in candidate):
            candidate = (
                candidate.replace("O", "0")
                .replace("o", "0")
                .replace("I", "1")
                .replace("l", "1")
            )

        match = _VALUE_REGEX.match(candidate)
        if not match:
            return None, "", ""

        num_str = (match.group(2) + (f".{match.group(3)}" if match.group(3) else "")).replace(",", "")
        try:
            return float(num_str), candidate, tail.strip()
        except ValueError:
            return None, "", ""

    @staticmethod
    def _extract_unit_and_range(
        inline_unit: str,
        trailing_cells: list[str],
    ) -> tuple[str, Optional[float], Optional[float], Optional[str]]:
        raw_unit = inline_unit
        remaining: list[str] = []

        for idx, cell in enumerate(trailing_cells):
            token = cell.strip()
            # Strip standalone leading H/L/HIGH/LOW/* flag markers if attached to cell
            token_clean = re.sub(
                r"^(?:HIGH|LOW|H|L|\*+)(?=\s|$)\s*",
                "",
                token,
                flags=re.IGNORECASE,
            ).strip()
            if not token_clean:
                continue
            if not raw_unit and idx == 0:
                first_word = token_clean.split()[0]
                if _UNIT_TOKEN_REGEX.match(first_word):
                    raw_unit = first_word
                    rest = token_clean[len(first_word) :].strip()
                    if rest:
                        remaining.append(rest)
                    continue
                # Also accept non-numeric short unit strings before a range cell
                if not any(ch.isdigit() for ch in token_clean) and len(token_clean) <= 16:
                    raw_unit = token_clean
                    continue
            remaining.append(token_clean)

        range_blob = " ".join(remaining).strip()
        ref_low: Optional[float] = None
        ref_high: Optional[float] = None
        ref_text: Optional[str] = None

        if range_blob:
            dash_match = _RANGE_DASH_REGEX.search(range_blob)
            if dash_match:
                ref_low = float(dash_match.group(1))
                ref_high = float(dash_match.group(2))
                ref_text = f"{ref_low:g} - {ref_high:g}"
            else:
                upper_match = _RANGE_UPPER_REGEX.search(range_blob)
                lower_match = _RANGE_LOWER_REGEX.search(range_blob)
                if upper_match:
                    ref_high = float(upper_match.group(1))
                    ref_text = f"< {ref_high:g}"
                elif lower_match:
                    ref_low = float(lower_match.group(1))
                    ref_text = f"> {ref_low:g}"

        return raw_unit, ref_low, ref_high, ref_text

    @staticmethod
    def _build_response(
        observations: list[LabObservation],
        unparsed: list[str],
        report_date: Optional[date],
        total_pages: int,
        ocr_pages: list[int],
        context: Optional[LabExtractionRequestContext],
        warnings: Optional[list[str]] = None,
    ) -> LabExtractionResponse:
        abnormal_count = sum(
            1
            for o in observations
            if o.flag
            in {LabFlag.LOW, LabFlag.HIGH, LabFlag.CRITICAL_LOW, LabFlag.CRITICAL_HIGH}
        )
        critical_count = sum(
            1 for o in observations if o.flag in {LabFlag.CRITICAL_LOW, LabFlag.CRITICAL_HIGH}
        )
        return LabExtractionResponse(
            report_date=report_date,
            patient_age=context.patient_age if context else None,
            patient_sex=context.patient_sex if context else Sex.UNKNOWN,
            total_pages=total_pages,
            ocr_pages=ocr_pages,
            observations=observations,
            abnormal_count=abnormal_count,
            critical_count=critical_count,
            unparsed_lines=unparsed,
            warnings=warnings or [],
        )
