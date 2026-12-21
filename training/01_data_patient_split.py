"""Strict patient_id-level dataset splitter (zero data leakage across visits).

Splits IU X-Ray / paired multimodal metadata strictly by unique patient_id so
no patient's prior and follow-up visits ever appear across train/val/test folds.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import pandas as pd


def split_by_patient(
    df: pd.DataFrame,
    patient_col: str = "patient_id",
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Deterministically assign every patient_id to train, val, or test split."""
    if patient_col not in df.columns:
        raise ValueError(f"Column '{patient_col}' missing from dataset.")

    patients = sorted(df[patient_col].astype(str).unique())
    train_ids, val_ids, test_ids = set(), set(), set()

    for pid in patients:
        digest = hashlib.sha256(f"{seed}:{pid}".encode("utf-8")).hexdigest()
        bucket = int(digest[:8], 16) / float(0xFFFFFFFF)
        if bucket < train_ratio:
            train_ids.add(pid)
        elif bucket < train_ratio + val_ratio:
            val_ids.add(pid)
        else:
            test_ids.add(pid)

    # Zero-leakage assertion
    assert train_ids.isdisjoint(val_ids)
    assert train_ids.isdisjoint(test_ids)
    assert val_ids.isdisjoint(test_ids)

    train_df = df[df[patient_col].astype(str).isin(train_ids)].copy()
    val_df = df[df[patient_col].astype(str).isin(val_ids)].copy()
    test_df = df[df[patient_col].astype(str).isin(test_ids)].copy()
    return train_df, val_df, test_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Split multimodal CXR dataset by patient_id.")
    parser.add_argument("--input-csv", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("./splits"))
    parser.add_argument("--patient-col", type=str, default="patient_id")
    args = parser.parse_args()

    df = pd.read_csv(args.input_csv)
    train_df, val_df, test_df = split_by_patient(df, patient_col=args.patient_col)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(args.out_dir / "train.csv", index=False)
    val_df.to_csv(args.out_dir / "val.csv", index=False)
    test_df.to_csv(args.out_dir / "test.csv", index=False)
    print(f"Saved splits -> train={len(train_df)}, val={len(val_df)}, test={len(test_df)}")


if __name__ == "__main__":
    main()
