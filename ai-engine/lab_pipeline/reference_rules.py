"""Biomarker aliases, unit normalization, and age/sex-aware reference rules.

All thresholds are deterministic clinical reference rules designed to eliminate
LLM math hallucinations. Units are normalized to a canonical standard per test
before applying range comparisons.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable, Optional

from .schemas import Sex


@dataclass(frozen=True)
class ReferenceRule:
    """Clinical bounds for a canonical biomarker in its canonical unit."""

    canonical_name: str
    display_name: str
    canonical_unit: str
    default_low: Optional[float]
    default_high: Optional[float]
    male_low: Optional[float] = None
    male_high: Optional[float] = None
    female_low: Optional[float] = None
    female_high: Optional[float] = None
    pediatric_low: Optional[float] = None
    pediatric_high: Optional[float] = None
    critical_low: Optional[float] = None
    critical_high: Optional[float] = None

    def resolve_bounds(
        self,
        age: Optional[int] = None,
        sex: Sex = Sex.UNKNOWN,
    ) -> tuple[Optional[float], Optional[float]]:
        """Return (low, high) adjusted for age (<14 pediatric) and biological sex."""
        if age is not None and age < 14 and (
            self.pediatric_low is not None or self.pediatric_high is not None
        ):
            return (
                self.pediatric_low if self.pediatric_low is not None else self.default_low,
                self.pediatric_high if self.pediatric_high is not None else self.default_high,
            )
        if sex == Sex.MALE and (self.male_low is not None or self.male_high is not None):
            return (
                self.male_low if self.male_low is not None else self.default_low,
                self.male_high if self.male_high is not None else self.default_high,
            )
        if sex == Sex.FEMALE and (self.female_low is not None or self.female_high is not None):
            return (
                self.female_low if self.female_low is not None else self.default_low,
                self.female_high if self.female_high is not None else self.default_high,
            )
        return self.default_low, self.default_high


# Canonical clinical reference table (standard Indian & international lab units).
REFERENCE_RULES: dict[str, ReferenceRule] = {
    # --- Complete Blood Count (CBC) ---
    "hemoglobin": ReferenceRule(
        canonical_name="hemoglobin",
        display_name="Hemoglobin",
        canonical_unit="g/dL",
        default_low=12.0,
        default_high=17.0,
        male_low=13.0,
        male_high=17.0,
        female_low=12.0,
        female_high=15.5,
        pediatric_low=11.5,
        pediatric_high=15.5,
        critical_low=7.0,
        critical_high=20.0,
    ),
    "rbc": ReferenceRule(
        canonical_name="rbc",
        display_name="RBC Count",
        canonical_unit="10^6/uL",
        default_low=4.0,
        default_high=5.8,
        male_low=4.5,
        male_high=5.9,
        female_low=4.0,
        female_high=5.2,
    ),
    "wbc": ReferenceRule(
        canonical_name="wbc",
        display_name="WBC (Total Leukocyte Count)",
        canonical_unit="10^3/uL",
        default_low=4.0,
        default_high=11.0,
        pediatric_low=4.5,
        pediatric_high=13.5,
        critical_low=2.0,
        critical_high=30.0,
    ),
    "platelets": ReferenceRule(
        canonical_name="platelets",
        display_name="Platelet Count",
        canonical_unit="10^3/uL",
        default_low=150.0,
        default_high=450.0,
        critical_low=50.0,
        critical_high=1000.0,
    ),
    "hematocrit": ReferenceRule(
        canonical_name="hematocrit",
        display_name="Hematocrit (PCV)",
        canonical_unit="%",
        default_low=36.0,
        default_high=50.0,
        male_low=40.0,
        male_high=50.0,
        female_low=36.0,
        female_high=44.0,
        critical_low=20.0,
        critical_high=60.0,
    ),
    "mcv": ReferenceRule(
        canonical_name="mcv",
        display_name="MCV",
        canonical_unit="fL",
        default_low=80.0,
        default_high=100.0,
    ),
    "mch": ReferenceRule(
        canonical_name="mch",
        display_name="MCH",
        canonical_unit="pg",
        default_low=27.0,
        default_high=32.0,
    ),
    "mchc": ReferenceRule(
        canonical_name="mchc",
        display_name="MCHC",
        canonical_unit="g/dL",
        default_low=32.0,
        default_high=36.0,
    ),
    "neutrophils": ReferenceRule(
        canonical_name="neutrophils",
        display_name="Neutrophils",
        canonical_unit="%",
        default_low=40.0,
        default_high=75.0,
    ),
    "lymphocytes": ReferenceRule(
        canonical_name="lymphocytes",
        display_name="Lymphocytes",
        canonical_unit="%",
        default_low=20.0,
        default_high=45.0,
    ),
    "esr": ReferenceRule(
        canonical_name="esr",
        display_name="ESR",
        canonical_unit="mm/hr",
        default_low=0.0,
        default_high=20.0,
        male_low=0.0,
        male_high=15.0,
        female_low=0.0,
        female_high=20.0,
    ),
    # --- Glucose & Diabetes ---
    "glucose_fasting": ReferenceRule(
        canonical_name="glucose_fasting",
        display_name="Fasting Blood Glucose",
        canonical_unit="mg/dL",
        default_low=70.0,
        default_high=99.0,
        critical_low=45.0,
        critical_high=400.0,
    ),
    "glucose_pp": ReferenceRule(
        canonical_name="glucose_pp",
        display_name="Post-Prandial Blood Glucose",
        canonical_unit="mg/dL",
        default_low=70.0,
        default_high=140.0,
        critical_low=45.0,
        critical_high=450.0,
    ),
    "glucose_random": ReferenceRule(
        canonical_name="glucose_random",
        display_name="Random Blood Glucose",
        canonical_unit="mg/dL",
        default_low=70.0,
        default_high=140.0,
        critical_low=45.0,
        critical_high=450.0,
    ),
    "hba1c": ReferenceRule(
        canonical_name="hba1c",
        display_name="HbA1c",
        canonical_unit="%",
        default_low=4.0,
        default_high=5.6,
        critical_high=12.0,
    ),
    # --- Lipid Profile ---
    "total_cholesterol": ReferenceRule(
        canonical_name="total_cholesterol",
        display_name="Total Cholesterol",
        canonical_unit="mg/dL",
        default_low=0.0,
        default_high=200.0,
    ),
    "triglycerides": ReferenceRule(
        canonical_name="triglycerides",
        display_name="Triglycerides",
        canonical_unit="mg/dL",
        default_low=0.0,
        default_high=150.0,
        critical_high=500.0,
    ),
    "hdl_cholesterol": ReferenceRule(
        canonical_name="hdl_cholesterol",
        display_name="HDL Cholesterol",
        canonical_unit="mg/dL",
        default_low=40.0,
        default_high=100.0,
        male_low=40.0,
        male_high=100.0,
        female_low=50.0,
        female_high=100.0,
    ),
    "ldl_cholesterol": ReferenceRule(
        canonical_name="ldl_cholesterol",
        display_name="LDL Cholesterol",
        canonical_unit="mg/dL",
        default_low=0.0,
        default_high=100.0,
    ),
    "vldl_cholesterol": ReferenceRule(
        canonical_name="vldl_cholesterol",
        display_name="VLDL Cholesterol",
        canonical_unit="mg/dL",
        default_low=2.0,
        default_high=30.0,
    ),
    # --- Renal Function (KFT) & Electrolytes ---
    "creatinine": ReferenceRule(
        canonical_name="creatinine",
        display_name="Serum Creatinine",
        canonical_unit="mg/dL",
        default_low=0.6,
        default_high=1.3,
        male_low=0.7,
        male_high=1.3,
        female_low=0.6,
        female_high=1.1,
        pediatric_low=0.3,
        pediatric_high=0.8,
        critical_high=5.0,
    ),
    "blood_urea": ReferenceRule(
        canonical_name="blood_urea",
        display_name="Blood Urea",
        canonical_unit="mg/dL",
        default_low=13.0,
        default_high=43.0,
        critical_high=100.0,
    ),
    "bun": ReferenceRule(
        canonical_name="bun",
        display_name="Blood Urea Nitrogen (BUN)",
        canonical_unit="mg/dL",
        default_low=7.0,
        default_high=20.0,
        critical_high=80.0,
    ),
    "uric_acid": ReferenceRule(
        canonical_name="uric_acid",
        display_name="Serum Uric Acid",
        canonical_unit="mg/dL",
        default_low=3.4,
        default_high=7.0,
        male_low=3.5,
        male_high=7.2,
        female_low=2.6,
        female_high=6.0,
    ),
    "sodium": ReferenceRule(
        canonical_name="sodium",
        display_name="Serum Sodium (Na+)",
        canonical_unit="mmol/L",
        default_low=136.0,
        default_high=145.0,
        critical_low=120.0,
        critical_high=160.0,
    ),
    "potassium": ReferenceRule(
        canonical_name="potassium",
        display_name="Serum Potassium (K+)",
        canonical_unit="mmol/L",
        default_low=3.5,
        default_high=5.1,
        critical_low=2.8,
        critical_high=6.0,
    ),
    "chloride": ReferenceRule(
        canonical_name="chloride",
        display_name="Serum Chloride (Cl-)",
        canonical_unit="mmol/L",
        default_low=98.0,
        default_high=107.0,
        critical_low=80.0,
        critical_high=120.0,
    ),
    # --- Liver Function (LFT) ---
    "bilirubin_total": ReferenceRule(
        canonical_name="bilirubin_total",
        display_name="Total Bilirubin",
        canonical_unit="mg/dL",
        default_low=0.2,
        default_high=1.2,
        critical_high=12.0,
    ),
    "bilirubin_direct": ReferenceRule(
        canonical_name="bilirubin_direct",
        display_name="Direct Bilirubin",
        canonical_unit="mg/dL",
        default_low=0.0,
        default_high=0.3,
    ),
    "sgpt_alt": ReferenceRule(
        canonical_name="sgpt_alt",
        display_name="SGPT (ALT)",
        canonical_unit="U/L",
        default_low=7.0,
        default_high=45.0,
        male_low=10.0,
        male_high=50.0,
        female_low=7.0,
        female_high=35.0,
        critical_high=500.0,
    ),
    "sgot_ast": ReferenceRule(
        canonical_name="sgot_ast",
        display_name="SGOT (AST)",
        canonical_unit="U/L",
        default_low=8.0,
        default_high=40.0,
        male_low=10.0,
        male_high=40.0,
        female_low=8.0,
        female_high=32.0,
        critical_high=500.0,
    ),
    "alkaline_phosphatase": ReferenceRule(
        canonical_name="alkaline_phosphatase",
        display_name="Alkaline Phosphatase (ALP)",
        canonical_unit="U/L",
        default_low=44.0,
        default_high=147.0,
        pediatric_low=100.0,
        pediatric_high=350.0,
    ),
    "total_protein": ReferenceRule(
        canonical_name="total_protein",
        display_name="Total Protein",
        canonical_unit="g/dL",
        default_low=6.0,
        default_high=8.3,
    ),
    "albumin": ReferenceRule(
        canonical_name="albumin",
        display_name="Serum Albumin",
        canonical_unit="g/dL",
        default_low=3.5,
        default_high=5.2,
        critical_low=2.0,
    ),
    # --- Inflammatory / Endocrine ---
    "tsh": ReferenceRule(
        canonical_name="tsh",
        display_name="TSH",
        canonical_unit="uIU/mL",
        default_low=0.4,
        default_high=4.5,
    ),
    "crp": ReferenceRule(
        canonical_name="crp",
        display_name="C-Reactive Protein (CRP)",
        canonical_unit="mg/L",
        default_low=0.0,
        default_high=5.0,
        critical_high=100.0,
    ),
    "d_dimer": ReferenceRule(
        canonical_name="d_dimer",
        display_name="D-Dimer",
        canonical_unit="ng/mL",
        default_low=0.0,
        default_high=500.0,
        critical_high=2000.0,
    ),
    "ferritin": ReferenceRule(
        canonical_name="ferritin",
        display_name="Serum Ferritin",
        canonical_unit="ng/mL",
        default_low=20.0,
        default_high=250.0,
        male_low=30.0,
        male_high=400.0,
        female_low=15.0,
        female_high=150.0,
    ),
}


# Alias lookup keys are normalized with `_clean_label()`.
_RAW_ALIASES: dict[str, str] = {
    # Hemoglobin
    "hb": "hemoglobin",
    "hgb": "hemoglobin",
    "hemoglobin": "hemoglobin",
    "haemoglobin": "hemoglobin",
    "hemoglobin hb": "hemoglobin",
    "haemoglobin hb": "hemoglobin",
    # RBC
    "rbc": "rbc",
    "rbc count": "rbc",
    "red blood cell count": "rbc",
    "total rbc": "rbc",
    "total rbc count": "rbc",
    "erythrocytes": "rbc",
    # WBC
    "wbc": "wbc",
    "wbc count": "wbc",
    "total wbc": "wbc",
    "total wbc count": "wbc",
    "tlc": "wbc",
    "total leucocyte count": "wbc",
    "total leukocyte count": "wbc",
    "leucocyte count": "wbc",
    "leukocyte count": "wbc",
    "white blood cell count": "wbc",
    # Platelets
    "platelet": "platelets",
    "platelets": "platelets",
    "platelet count": "platelets",
    "plt": "platelets",
    "thrombocytes": "platelets",
    # Hematocrit
    "hematocrit": "hematocrit",
    "haematocrit": "hematocrit",
    "hct": "hematocrit",
    "pcv": "hematocrit",
    "packed cell volume": "hematocrit",
    "packed cell volume pcv": "hematocrit",
    # Red cell indices & differentials
    "mcv": "mcv",
    "mean corpuscular volume": "mcv",
    "mch": "mch",
    "mean corpuscular hemoglobin": "mch",
    "mchc": "mchc",
    "neutrophils": "neutrophils",
    "polymorphs": "neutrophils",
    "lymphocytes": "lymphocytes",
    "esr": "esr",
    "erythrocyte sedimentation rate": "esr",
    # Glucose / HbA1c
    "fbs": "glucose_fasting",
    "fasting blood sugar": "glucose_fasting",
    "fasting blood glucose": "glucose_fasting",
    "glucose fasting": "glucose_fasting",
    "blood glucose fasting": "glucose_fasting",
    "fasting plasma glucose": "glucose_fasting",
    "ppbs": "glucose_pp",
    "post prandial blood sugar": "glucose_pp",
    "postprandial blood glucose": "glucose_pp",
    "glucose pp": "glucose_pp",
    "blood glucose pp": "glucose_pp",
    "rbs": "glucose_random",
    "random blood sugar": "glucose_random",
    "random blood glucose": "glucose_random",
    "glucose random": "glucose_random",
    "blood glucose random": "glucose_random",
    "hba1c": "hba1c",
    "glycated hemoglobin": "hba1c",
    "glycosylated hemoglobin": "hba1c",
    "a1c": "hba1c",
    # Lipids
    "total cholesterol": "total_cholesterol",
    "cholesterol total": "total_cholesterol",
    "serum cholesterol": "total_cholesterol",
    "s cholesterol": "total_cholesterol",
    "triglycerides": "triglycerides",
    "serum triglycerides": "triglycerides",
    "tg": "triglycerides",
    "hdl": "hdl_cholesterol",
    "hdl cholesterol": "hdl_cholesterol",
    "cholesterol hdl": "hdl_cholesterol",
    "ldl": "ldl_cholesterol",
    "ldl cholesterol": "ldl_cholesterol",
    "cholesterol ldl": "ldl_cholesterol",
    "vldl": "vldl_cholesterol",
    "vldl cholesterol": "vldl_cholesterol",
    # Renal & Electrolytes
    "creatinine": "creatinine",
    "serum creatinine": "creatinine",
    "s creatinine": "creatinine",
    "urea": "blood_urea",
    "blood urea": "blood_urea",
    "serum urea": "blood_urea",
    "bun": "bun",
    "blood urea nitrogen": "bun",
    "uric acid": "uric_acid",
    "serum uric acid": "uric_acid",
    "sodium": "sodium",
    "serum sodium": "sodium",
    "na": "sodium",
    "na+": "sodium",
    "potassium": "potassium",
    "serum potassium": "potassium",
    "k": "potassium",
    "k+": "potassium",
    "chloride": "chloride",
    "serum chloride": "chloride",
    "cl": "chloride",
    # Liver
    "total bilirubin": "bilirubin_total",
    "bilirubin total": "bilirubin_total",
    "s bilirubin total": "bilirubin_total",
    "serum bilirubin total": "bilirubin_total",
    "direct bilirubin": "bilirubin_direct",
    "bilirubin direct": "bilirubin_direct",
    "conjugated bilirubin": "bilirubin_direct",
    "sgpt": "sgpt_alt",
    "alt": "sgpt_alt",
    "sgpt alt": "sgpt_alt",
    "alt sgpt": "sgpt_alt",
    "alanine aminotransferase": "sgpt_alt",
    "sgot": "sgot_ast",
    "ast": "sgot_ast",
    "sgot ast": "sgot_ast",
    "ast sgot": "sgot_ast",
    "aspartate aminotransferase": "sgot_ast",
    "alkaline phosphatase": "alkaline_phosphatase",
    "alp": "alkaline_phosphatase",
    "total protein": "total_protein",
    "serum total protein": "total_protein",
    "albumin": "albumin",
    "serum albumin": "albumin",
    # Endocrine / Inflammatory
    "tsh": "tsh",
    "thyroid stimulating hormone": "tsh",
    "crp": "crp",
    "c reactive protein": "crp",
    "hs crp": "crp",
    "d dimer": "d_dimer",
    "ddimer": "d_dimer",
    "ferritin": "ferritin",
    "serum ferritin": "ferritin",
}


def _clean_label(label: str) -> str:
    """Split CamelCase OCR merges, lowercase, and normalize punctuation for alias lookup."""
    text = re.sub(r"([a-z])([A-Z])", r"\1 \2", label.strip())
    text = text.lower()
    text = text.replace("+", "+ ")
    text = re.sub(r"[^a-z0-9+]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


BIOMARKER_ALIASES: dict[str, str] = {
    _clean_label(k): v for k, v in _RAW_ALIASES.items()
}
_SPACELESS_ALIASES: dict[str, str] = {
    k.replace(" ", ""): v for k, v in BIOMARKER_ALIASES.items() if len(k.replace(" ", "")) >= 3
}


def canonicalize_test_name(raw_name: str) -> tuple[str, str, bool]:
    """Map raw report label to (canonical_key, display_name, is_canonical)."""
    cleaned = _clean_label(raw_name)
    if cleaned in BIOMARKER_ALIASES:
        canonical = BIOMARKER_ALIASES[cleaned]
        rule = REFERENCE_RULES[canonical]
        return canonical, rule.display_name, True

    # Try stripping trailing parenthetical method/specimen notes, e.g. "Hemoglobin (Cyanmethemoglobin)"
    stripped_parens = _clean_label(re.sub(r"\([^)]*\)", " ", raw_name))
    if stripped_parens and stripped_parens in BIOMARKER_ALIASES:
        canonical = BIOMARKER_ALIASES[stripped_parens]
        rule = REFERENCE_RULES[canonical]
        return canonical, rule.display_name, True

    spaceless = cleaned.replace(" ", "")
    if spaceless in _SPACELESS_ALIASES:
        canonical = _SPACELESS_ALIASES[spaceless]
        rule = REFERENCE_RULES[canonical]
        return canonical, rule.display_name, True

    # Prefix/substring fallback for labels with method suffixes like "Hemoglobin (Cyanmethemoglobin)"
    for alias, canonical in sorted(BIOMARKER_ALIASES.items(), key=lambda x: len(x[0]), reverse=True):
        if len(alias) >= 4 and (cleaned.startswith(alias + " ") or f" {alias} " in f" {cleaned} "):
            rule = REFERENCE_RULES[canonical]
            return canonical, rule.display_name, True

    slug = cleaned.replace(" ", "_") or "unknown_test"
    return slug, raw_name.strip(), False


def get_reference_rule(canonical_name: str) -> Optional[ReferenceRule]:
    """Fetch ReferenceRule for a canonical biomarker if present."""
    return REFERENCE_RULES.get(canonical_name)


def _clean_unit(raw_unit: str) -> str:
    """Normalize Unicode superscripts, micro symbols, spacing, and case in unit strings."""
    u = raw_unit.strip().lower()
    u = (
        u.replace("μ", "u")
        .replace("µ", "u")
        .replace("mc", "u")
        .replace("×", "x")
        .replace("³", "^3")
        .replace("⁶", "^6")
        .replace("⁹", "^9")
        .replace("²", "^2")
    )
    u = u.replace("cu.mm", "cumm").replace("cu mm", "cumm").replace("mm3", "cumm")
    u = re.sub(r"\s+", "", u)
    return u


# Per-biomarker conversion rules: (cleaned_unit_regex, canonical_unit, converter_fn)
_CONVERSION_TABLE: dict[str, list[tuple[str, str, Callable[[float], float]]]] = {
    "hemoglobin": [
        (r"^g/l$|^gm/l$", "g/dL", lambda v: v / 10.0),
        (r"^g/dl$|^gm/dl$|^gm%$|^g%$", "g/dL", lambda v: v),
    ],
    "wbc": [
        (r"^(10\^3|10e3|k|thou|x10\^3)/(ul|cumm|mm3)$|^10\^9/l$", "10^3/uL", lambda v: v),
        (r"^(cells?/)?(cumm|ul)$", "10^3/uL", lambda v: v / 1000.0 if v > 50 else v),
    ],
    "platelets": [
        (r"^(lakhs?|lacs?)/(cumm|ul)$", "10^3/uL", lambda v: v * 100.0),
        (r"^(10\^3|10e3|k|thou|x10\^3)/(ul|cumm)$|^10\^9/l$", "10^3/uL", lambda v: v),
        (r"^(cells?/)?(cumm|ul)$", "10^3/uL", lambda v: v / 1000.0 if v > 2000 else v),
    ],
    "rbc": [
        (r"^(mill?|million|10\^6|10e6)/(cumm|ul)$|^10\^12/l$", "10^6/uL", lambda v: v),
    ],
    "glucose_fasting": [
        (r"^mmol/l$", "mg/dL", lambda v: round(v * 18.018, 2)),
        (r"^mg/dl$|^mg%$", "mg/dL", lambda v: v),
    ],
    "glucose_pp": [
        (r"^mmol/l$", "mg/dL", lambda v: round(v * 18.018, 2)),
        (r"^mg/dl$|^mg%$", "mg/dL", lambda v: v),
    ],
    "glucose_random": [
        (r"^mmol/l$", "mg/dL", lambda v: round(v * 18.018, 2)),
        (r"^mg/dl$|^mg%$", "mg/dL", lambda v: v),
    ],
    "total_cholesterol": [
        (r"^mmol/l$", "mg/dL", lambda v: round(v * 38.67, 2)),
        (r"^mg/dl$", "mg/dL", lambda v: v),
    ],
    "hdl_cholesterol": [
        (r"^mmol/l$", "mg/dL", lambda v: round(v * 38.67, 2)),
        (r"^mg/dl$", "mg/dL", lambda v: v),
    ],
    "ldl_cholesterol": [
        (r"^mmol/l$", "mg/dL", lambda v: round(v * 38.67, 2)),
        (r"^mg/dl$", "mg/dL", lambda v: v),
    ],
    "triglycerides": [
        (r"^mmol/l$", "mg/dL", lambda v: round(v * 88.57, 2)),
        (r"^mg/dl$", "mg/dL", lambda v: v),
    ],
    "creatinine": [
        (r"^umol/l$", "mg/dL", lambda v: round(v * 0.01131, 2)),
        (r"^mg/dl$", "mg/dL", lambda v: v),
    ],
    "bilirubin_total": [
        (r"^umol/l$", "mg/dL", lambda v: round(v / 17.104, 2)),
        (r"^mg/dl$", "mg/dL", lambda v: v),
    ],
    "bilirubin_direct": [
        (r"^umol/l$", "mg/dL", lambda v: round(v / 17.104, 2)),
        (r"^mg/dl$", "mg/dL", lambda v: v),
    ],
    "sodium": [
        (r"^(meq|mmol)/l$", "mmol/L", lambda v: v),
    ],
    "potassium": [
        (r"^(meq|mmol)/l$", "mmol/L", lambda v: v),
    ],
    "chloride": [
        (r"^(meq|mmol)/l$", "mmol/L", lambda v: v),
    ],
    "crp": [
        (r"^mg/dl$", "mg/L", lambda v: round(v * 10.0, 2)),
        (r"^mg/l$", "mg/L", lambda v: v),
    ],
}


def normalize_unit_and_value(
    canonical_name: str,
    value: float,
    raw_unit: str,
) -> tuple[float, str]:
    """Convert value to canonical unit when a conversion rule matches."""
    cleaned_unit = _clean_unit(raw_unit)
    rule = get_reference_rule(canonical_name)

    if not cleaned_unit:
        # Handle unscaled Indian counts when unit is omitted on WBC/platelets
        if canonical_name == "wbc" and value > 50:
            return round(value / 1000.0, 3), "10^3/uL"
        if canonical_name == "platelets" and value > 2000:
            return round(value / 1000.0, 3), "10^3/uL"
        return value, (rule.canonical_unit if rule else "")

    for pattern, target_unit, convert in _CONVERSION_TABLE.get(canonical_name, []):
        if re.match(pattern, cleaned_unit):
            return round(convert(value), 4), target_unit

    return value, raw_unit.strip()
