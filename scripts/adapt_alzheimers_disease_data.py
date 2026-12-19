"""
Adapt the public Kaggle Alzheimer's CSV for this classification pipeline.

Usage:
  python scripts/adapt_alzheimers_disease_data.py

Input:  ../Downloads/alzheimers_disease_data.csv (or path via --input)
Output: data/alzheimers_disease_data_adapted.csv
"""

import os
import sys
import argparse
import pandas as pd

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)
sys.path.insert(0, os.path.join(project_root, "src"))

# Column renames: source -> pipeline
RENAME = {
    "Age": "age",
    "Gender": "sex",
    "Diagnosis": "diagnosis",
}

# Drop identifiers and other non-features
DROP = ["PatientID", "DoctorInCharge"]


def main():
    ap = argparse.ArgumentParser(description="Adapt Alzheimer's disease CSV for pipeline")
    ap.add_argument(
        "--input",
        default=os.path.join(os.path.expanduser("~"), "Downloads", "alzheimers_disease_data.csv"),
        help="Path to alzheimers_disease_data.csv",
    )
    ap.add_argument(
        "--output",
        default=os.path.join(project_root, "data", "alzheimers_disease_data_adapted.csv"),
        help="Output path for adapted CSV",
    )
    args = ap.parse_args()

    if not os.path.isfile(args.input):
        print(f"Input not found: {args.input}")
        print("Use --input /path/to/alzheimers_disease_data.csv")
        sys.exit(1)

    df = pd.read_csv(args.input)

    # Rename required columns
    for old, new in RENAME.items():
        if old in df.columns:
            df = df.rename(columns={old: new})
        else:
            print(f"Warning: column '{old}' not found")

    # Drop identifiers
    for c in DROP:
        if c in df.columns:
            df = df.drop(columns=[c])

    # Ensure target is 0/1
    if "diagnosis" in df.columns:
        uniq = df["diagnosis"].dropna().unique()
        if not all(v in (0, 1) for v in uniq):
            print("Warning: diagnosis had non-binary values; mapping to 0/1")
            df["diagnosis"] = (df["diagnosis"] != 0).astype(int)

    # Keep only numeric feature columns + diagnosis
    feature_cols = [c for c in df.columns if c != "diagnosis"]
    numeric = [c for c in feature_cols if pd.api.types.is_numeric_dtype(df[c])]
    non_numeric = [c for c in feature_cols if c not in numeric]
    if non_numeric:
        print(f"Dropping non-numeric columns: {non_numeric}")
        df = df.drop(columns=[c for c in non_numeric if c in df.columns])

    # Require age, sex, diagnosis
    for col in ["age", "sex", "diagnosis"]:
        if col not in df.columns:
            print(f"Error: required column '{col}' missing after adaptation")
            sys.exit(1)

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    df.to_csv(args.output, index=False)
    print(f"Adapted shape: {df.shape}")
    print(f"Class distribution:\n{df['diagnosis'].value_counts().sort_index()}")
    print(f"Written: {args.output}")


if __name__ == "__main__":
    main()
