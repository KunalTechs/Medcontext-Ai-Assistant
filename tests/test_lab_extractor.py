"""Automated unit and integration tests for ai-engine/lab_pipeline."""

from datetime import date
from pathlib import Path

import fitz  # PyMuPDF
import pytest
from PIL import Image, ImageDraw, ImageFont

from lab_pipeline import (
    ExtractionMethod,
    LabExtractionRequestContext,
    LabFlag,
    LabObservation,
    LabReportExtractor,
    LabRuleEngine,
    Sex,
    canonicalize_test_name,
    normalize_unit_and_value,
)


def _build_digital_lab_pdf(path: Path) -> Path:
    """Create a realistic synthetic Indian digital CBC + Lipid + Renal lab PDF."""
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)

    page.insert_text((40, 45), "MEDCONTEXT DIAGNOSTICS - SAMPLE LAB REPORT", fontsize=13)
    page.insert_text((40, 68), "Report Date: 14-Oct-2025", fontsize=10)
    page.insert_text((40, 95), "Test Name", fontsize=10)
    page.insert_text((260, 95), "Observed Value", fontsize=10)
    page.insert_text((365, 95), "Unit", fontsize=10)
    page.insert_text((455, 95), "Biological Ref.", fontsize=10)

    rows = [
        ("Hemoglobin (Hb)", "10.8", "g/dL", "13.0 - 17.0"),
        ("Total Leukocyte Count (TLC)", "14500", "cells/cumm", "4000 - 11000"),
        ("Platelet Count", "2.10", "lakhs/cumm", "1.5 - 4.5"),
        ("Fasting Blood Sugar", "148", "mg/dL", "70 - 99"),
        ("Total Cholesterol", "235", "mg/dL", "< 200"),
        ("Serum Potassium (K+)", "6.3", "mmol/L", "3.5 - 5.1"),
        ("Serum Creatinine", "1.1", "mg/dL", "0.7 - 1.3"),
        ("Vitamin B12 Custom", "165", "pg/mL", "200 - 900"),
    ]

    y = 125
    for name, val, unit, ref in rows:
        page.insert_text((40, y), name, fontsize=10)
        page.insert_text((275, y), val, fontsize=10)
        page.insert_text((365, y), unit, fontsize=10)
        page.insert_text((455, y), ref, fontsize=10)
        y += 24

    doc.save(str(path))
    doc.close()
    return path


def _build_scanned_lab_pdf(path: Path) -> Path:
    """Render a crisp synthetic scanned lab report image and wrap it into an image-only PDF."""
    img = Image.new("RGB", (1650, 1200), color="white")
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=28)

    lines = [
        (80, 70, "CITY PATHOLOGY LAB - SCANNED REPORT"),
        (80, 130, "Report Date: 18/10/2025"),
        (80, 210, "Investigation"),
        (680, 210, "Result"),
        (950, 210, "Unit"),
        (1220, 210, "Reference Range"),
        (80, 290, "Hemoglobin"),
        (680, 290, "6.4"),
        (950, 290, "g/dL"),
        (1220, 290, "12.0 - 15.5"),
        (80, 370, "Fasting Blood Glucose"),
        (680, 370, "88"),
        (950, 370, "mg/dL"),
        (1220, 370, "70 - 99"),
        (80, 450, "Serum Creatinine"),
        (680, 450, "1.8"),
        (950, 450, "mg/dL"),
        (1220, 450, "0.6 - 1.1"),
    ]
    for x, y, text in lines:
        draw.text((x, y), text, fill="black", font=font)

    img_path = path.with_suffix(".png")
    img.save(str(img_path))

    doc = fitz.open()
    page = doc.new_page(width=595, height=432)
    page.insert_image(page.rect, filename=str(img_path))
    doc.save(str(path))
    doc.close()
    return path


def test_canonicalization_and_indian_unit_normalization() -> None:
    name, display, is_canon = canonicalize_test_name("Total Leukocyte Count (TLC)")
    assert name == "wbc"
    assert is_canon is True
    assert "WBC" in display

    val, unit = normalize_unit_and_value("wbc", 14500, "cells/cumm")
    assert val == pytest.approx(14.5)
    assert unit == "10^3/uL"

    plt_val, plt_unit = normalize_unit_and_value("platelets", 2.1, "lakhs/cumm")
    assert plt_val == pytest.approx(210.0)
    assert plt_unit == "10^3/uL"

    glu_val, glu_unit = normalize_unit_and_value("glucose_fasting", 7.0, "mmol/L")
    assert glu_val == pytest.approx(126.13, abs=0.1)
    assert glu_unit == "mg/dL"

    hb_val, hb_unit = normalize_unit_and_value("hemoglobin", 135, "g/L")
    assert hb_val == pytest.approx(13.5)
    assert hb_unit == "g/dL"


def test_rule_engine_sex_and_critical_flags() -> None:
    engine = LabRuleEngine()

    # 12.5 g/dL is NORMAL for female, LOW for male
    hb = LabObservation(
        test_name="hemoglobin",
        display_name="Hemoglobin",
        raw_name="Hb",
        value=12.5,
        raw_value="12.5",
        unit="g/dL",
        extraction_method=ExtractionMethod.PYMUPDF,
        source_page=1,
    )
    assert engine.evaluate(hb, age=34, sex=Sex.FEMALE).flag == LabFlag.NORMAL
    assert engine.evaluate(hb, age=34, sex=Sex.MALE).flag == LabFlag.LOW

    # Critical high potassium (> 6.0 mmol/L)
    k = LabObservation(
        test_name="potassium",
        display_name="Serum Potassium (K+)",
        raw_name="K+",
        value=6.3,
        raw_value="6.3",
        unit="mmol/L",
        extraction_method=ExtractionMethod.PYMUPDF,
        source_page=1,
    )
    assert engine.evaluate(k).flag == LabFlag.CRITICAL_HIGH

    # Unrecognized biomarker falls back to parsed PDF reference range
    custom = LabObservation(
        test_name="vitamin_b12_custom",
        display_name="Vitamin B12 Custom",
        raw_name="Vitamin B12 Custom",
        value=165.0,
        raw_value="165",
        unit="pg/mL",
        ref_low=200.0,
        ref_high=900.0,
        extraction_method=ExtractionMethod.PYMUPDF,
        source_page=1,
        is_canonical=False,
    )
    evaluated_custom = engine.evaluate(custom)
    assert evaluated_custom.flag == LabFlag.LOW
    assert evaluated_custom.flag_source == "report_range"


def test_digital_pdf_extraction_end_to_end(tmp_path: Path) -> None:
    pdf_path = _build_digital_lab_pdf(tmp_path / "digital_lab.pdf")
    extractor = LabReportExtractor()
    context = LabExtractionRequestContext(patient_age=45, patient_sex=Sex.MALE)

    result = extractor.extract_file(pdf_path, context=context)

    assert result.total_pages == 1
    assert result.ocr_pages == []
    assert result.report_date == date(2025, 10, 14)

    by_name = {obs.test_name: obs for obs in result.observations}
    assert by_name["hemoglobin"].flag == LabFlag.LOW
    assert by_name["wbc"].value == pytest.approx(14.5)
    assert by_name["wbc"].flag == LabFlag.HIGH
    assert by_name["platelets"].value == pytest.approx(210.0)
    assert by_name["platelets"].flag == LabFlag.NORMAL
    assert by_name["glucose_fasting"].flag == LabFlag.HIGH
    assert by_name["total_cholesterol"].flag == LabFlag.HIGH
    assert by_name["potassium"].flag == LabFlag.CRITICAL_HIGH
    assert by_name["creatinine"].flag == LabFlag.NORMAL
    assert by_name["vitamin_b12_custom"].flag == LabFlag.LOW
    assert result.critical_count == 1
    assert result.abnormal_count == 6


def test_scanned_pdf_triggers_rapidocr_fallback(tmp_path: Path) -> None:
    pdf_path = _build_scanned_lab_pdf(tmp_path / "scanned_lab.pdf")
    extractor = LabReportExtractor()
    context = LabExtractionRequestContext(patient_age=38, patient_sex=Sex.FEMALE)

    result = extractor.extract_file(pdf_path, context=context)

    assert result.total_pages == 1
    assert result.ocr_pages == [1]
    assert result.report_date == date(2025, 10, 18)

    by_name = {obs.test_name: obs for obs in result.observations}
    assert "hemoglobin" in by_name
    assert by_name["hemoglobin"].extraction_method == ExtractionMethod.OCR
    assert by_name["hemoglobin"].value == pytest.approx(6.4, abs=0.1)
    assert by_name["hemoglobin"].flag == LabFlag.CRITICAL_LOW

    assert "glucose_fasting" in by_name
    assert by_name["glucose_fasting"].flag == LabFlag.NORMAL

    assert "creatinine" in by_name
    assert by_name["creatinine"].flag == LabFlag.HIGH


def test_unicode_units_parentheticals_and_ocr_digit_repair() -> None:
    name, _, is_canon = canonicalize_test_name("Hemoglobin (Cyanmethemoglobin)")
    assert name == "hemoglobin"
    assert is_canon is True

    wbc_val, wbc_unit = normalize_unit_and_value("wbc", 12.4, "×10³/µL")
    assert wbc_val == pytest.approx(12.4)
    assert wbc_unit == "10^3/uL"

    parsed, raw_tok, _ = LabReportExtractor._parse_value_cell("1O.8 L")
    assert parsed == pytest.approx(10.8)
    assert raw_tok == "10.8"

    parsed2, _, _ = LabReportExtractor._parse_value_cell("l4.5")
    assert parsed2 == pytest.approx(14.5)


def test_tilted_phone_scan_deskew_and_singleton_cache(tmp_path: Path) -> None:
    # Two separate extractors share the cached OCR backend instance
    ext1 = LabReportExtractor()
    ext2 = LabReportExtractor()
    assert ext1.ocr_backend is ext2.ocr_backend

    # Create a slightly tilted (4 deg) PNG lab report
    img = Image.new("RGB", (1500, 900), color="white")
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=28)
    lines = [
        (80, 100, "Report Date: 20/10/2025"),
        (80, 220, "Hemoglobin"),
        (650, 220, "10.5"),
        (900, 220, "g/dL"),
        (1150, 220, "13.0 - 17.0"),
        (80, 320, "Serum Potassium"),
        (650, 320, "4.2"),
        (900, 320, "mmol/L"),
        (1150, 320, "3.5 - 5.1"),
    ]
    for x, y, text in lines:
        draw.text((x, y), text, fill="black", font=font)

    tilted = img.rotate(4.0, resample=Image.Resampling.BICUBIC, fillcolor="white")
    tilted_path = tmp_path / "tilted_scan.png"
    tilted.save(str(tilted_path))

    result = ext1.extract_file(
        tilted_path,
        context=LabExtractionRequestContext(patient_age=40, patient_sex=Sex.MALE),
    )
    by_name = {obs.test_name: obs for obs in result.observations}
    assert "hemoglobin" in by_name
    assert by_name["hemoglobin"].value == pytest.approx(10.5, abs=0.1)
    assert by_name["hemoglobin"].flag == LabFlag.LOW
    assert "potassium" in by_name
    assert by_name["potassium"].flag == LabFlag.NORMAL


def test_max_pages_guard_truncates_safely(tmp_path: Path) -> None:
    doc = fitz.open()
    for i in range(4):
        page = doc.new_page(width=595, height=842)
        page.insert_text((40, 60), f"Page {i + 1} MedContext Report Date: 21/10/2025", fontsize=11)
        page.insert_text((40, 100), "Hemoglobin", fontsize=11)
        page.insert_text((250, 100), "14.0", fontsize=11)
        page.insert_text((350, 100), "g/dL", fontsize=11)
    pdf_path = tmp_path / "multipage.pdf"
    doc.save(str(pdf_path))
    doc.close()

    extractor = LabReportExtractor(max_pages=2)
    result = extractor.extract_file(pdf_path)
    assert result.total_pages == 4
    assert any("truncated to 2 pages" in w for w in result.warnings)
