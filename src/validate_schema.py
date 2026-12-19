"""
Data Schema Validation Module

Validates that loaded data matches the current project schema:
a tabular Alzheimer's classification CSV with demographic, lifestyle,
clinical, cognitive, and symptom features plus a binary diagnosis label.
"""

import pandas as pd
from typing import List, Tuple, Dict


REQUIRED_COLUMNS = [
    "age",
    "sex",
    "Ethnicity",
    "EducationLevel",
    "BMI",
    "Smoking",
    "AlcoholConsumption",
    "PhysicalActivity",
    "DietQuality",
    "SleepQuality",
    "FamilyHistoryAlzheimers",
    "CardiovascularDisease",
    "Diabetes",
    "Depression",
    "HeadInjury",
    "Hypertension",
    "SystolicBP",
    "DiastolicBP",
    "CholesterolTotal",
    "CholesterolLDL",
    "CholesterolHDL",
    "CholesterolTriglycerides",
    "MMSE",
    "FunctionalAssessment",
    "MemoryComplaints",
    "BehavioralProblems",
    "ADL",
    "Confusion",
    "Disorientation",
    "PersonalityChanges",
    "DifficultyCompletingTasks",
    "Forgetfulness",
    "diagnosis",
]

CLINICAL_FEATURES = ["age", "sex"]

COGNITIVE_FEATURES = [
    "MMSE",
    "FunctionalAssessment",
    "MemoryComplaints",
    "BehavioralProblems",
    "ADL",
    "Confusion",
    "Disorientation",
    "PersonalityChanges",
    "DifficultyCompletingTasks",
    "Forgetfulness",
]

RISK_FEATURES = [
    col for col in REQUIRED_COLUMNS
    if col not in COGNITIVE_FEATURES and col != "diagnosis"
]

TARGET_COLUMN = "diagnosis"

EXPECTED_RANGES = {
    "age": (60, 90),
    "sex": (0, 1),
    "MMSE": (0, 30),
    "FunctionalAssessment": (0, 10),
    "ADL": (0, 10),
    "diagnosis": (0, 1),
}


class SchemaValidationError(Exception):
    """Raised when data schema validation fails."""
    pass


def validate_schema(df: pd.DataFrame,
                   strict: bool = False,
                   check_ranges: bool = False) -> Tuple[bool, List[str]]:
    """
    Validate that DataFrame matches the current classification schema.
    """
    errors = []

    if df.empty:
        error_msg = "DataFrame is empty"
        if strict:
            raise SchemaValidationError(error_msg)
        errors.append(error_msg)
        return False, errors

    missing_required = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_required:
        error_msg = f"Missing required columns: {missing_required}"
        if strict:
            raise SchemaValidationError(error_msg)
        errors.append(error_msg)

    unexpected_cols = [col for col in df.columns if col not in REQUIRED_COLUMNS]
    if unexpected_cols:
        errors.append(f"Additional columns present: {unexpected_cols}")

    if len(df) > 0:
        for col in REQUIRED_COLUMNS:
            if col in df.columns and not pd.api.types.is_numeric_dtype(df[col]):
                error_msg = f"Column '{col}' should be numeric but is {df[col].dtype}"
                if strict:
                    raise SchemaValidationError(error_msg)
                errors.append(error_msg)

        if TARGET_COLUMN in df.columns:
            missing_target = df[TARGET_COLUMN].isna().sum()
            if missing_target > 0:
                error_msg = f"Found {missing_target} missing values in target column '{TARGET_COLUMN}'"
                if strict:
                    raise SchemaValidationError(error_msg)
                errors.append(error_msg)

            unique_values = df[TARGET_COLUMN].dropna().unique()
            if not all(v in [0, 1] for v in unique_values):
                error_msg = (
                    f"Target column '{TARGET_COLUMN}' must contain only 0 and 1, "
                    f"found: {unique_values}"
                )
                if strict:
                    raise SchemaValidationError(error_msg)
                errors.append(error_msg)

        if check_ranges:
            for col, (min_val, max_val) in EXPECTED_RANGES.items():
                if col in df.columns:
                    col_min = df[col].dropna().min()
                    col_max = df[col].dropna().max()
                    if col_min < min_val or col_max > max_val:
                        error_msg = (
                            f"Column '{col}' values out of expected range "
                            f"[{min_val}, {max_val}]: found [{col_min:.2f}, {col_max:.2f}]"
                        )
                        errors.append(error_msg)

        if "SystolicBP" in df.columns and "DiastolicBP" in df.columns:
            inverted_bp = int((df["DiastolicBP"] > df["SystolicBP"]).sum())
            if inverted_bp > 0:
                errors.append(
                    f"Data quality note: {inverted_bp} rows have diastolic BP greater than systolic BP"
                )

    blocking_tokens = ("Missing required", "should be", "must contain", "DataFrame is empty")
    is_valid = len([e for e in errors if any(token in e for token in blocking_tokens)]) == 0

    if strict and not is_valid:
        raise SchemaValidationError("\n".join(errors))

    return is_valid, errors


def get_feature_columns(df: pd.DataFrame) -> Dict[str, List[str]]:
    """Extract feature column names by category."""
    available_clinical = [col for col in CLINICAL_FEATURES if col in df.columns]
    available_cognitive = [col for col in COGNITIVE_FEATURES if col in df.columns]
    available_risk = [col for col in RISK_FEATURES if col in df.columns]
    all_features = [col for col in df.columns if col != TARGET_COLUMN]

    return {
        "clinical": available_clinical,
        "cognitive": available_cognitive,
        "risk": available_risk,
        "all_features": all_features,
        "target": TARGET_COLUMN if TARGET_COLUMN in df.columns else None,
    }


def load_and_validate(filepath: str,
                     strict: bool = True,
                     check_ranges: bool = False) -> pd.DataFrame:
    """Load CSV and validate schema."""
    try:
        df = pd.read_csv(filepath)
    except FileNotFoundError:
        raise FileNotFoundError(
            f"Data file not found: {filepath}. "
            "Provide a CSV matching data/placeholder_schema.csv."
        )

    is_valid, errors = validate_schema(df, strict=strict, check_ranges=check_ranges)

    if not is_valid and strict:
        raise SchemaValidationError("Schema validation failed:\n" + "\n".join(errors))
    if errors:
        print("Schema validation warnings:")
        for error in errors:
            print(f"  - {error}")

    return df


if __name__ == "__main__":
    import os

    schema_path = os.path.join(os.path.dirname(__file__), "..", "data", "placeholder_schema.csv")
    print("Testing schema validation...")
    print(f"Loading: {schema_path}")

    try:
        df = pd.read_csv(schema_path, comment="#")
        print(f"Loaded DataFrame shape: {df.shape}")
        print(f"Columns: {list(df.columns)}")
        is_valid, errors = validate_schema(df, strict=False)
        print(f"\nValidation result: {'PASSED' if is_valid else 'FAILED'}")
        if errors:
            print("\nErrors/Warnings:")
            for error in errors:
                print(f"  - {error}")
        features = get_feature_columns(df)
        print("\nFeature categories:")
        print(f"  Clinical: {features['clinical']}")
        print(f"  Cognitive: {features['cognitive']}")
        print(f"  Risk/lifestyle: {features['risk']}")
        print(f"  All features: {features['all_features']}")
        print(f"  Target: {features['target']}")
    except Exception as e:
        print(f"Error: {e}")
