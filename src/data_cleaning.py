"""
data_cleaning.py
----------------
Step 1-3 of the Student Performance Analysis project:

    1. Load ``StudentsPerformance.csv`` with Pandas.
    2. Clean and validate the data (missing values, duplicates, bad scores).
    3. Create new features: ``total_score``, ``average_score`` and ``result``.

Run this file directly for a step-by-step console report::

    python src/data_cleaning.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Project constants
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "StudentsPerformance.csv"

# Column order used throughout the project (snake_case names)
REQUIRED_COLUMNS = [
    "gender",
    "race_ethnicity",
    "parental_level_of_education",
    "lunch",
    "test_preparation_course",
    "math_score",
    "reading_score",
    "writing_score",
]
CATEGORICAL_COLUMNS = REQUIRED_COLUMNS[:5]
SCORE_COLUMNS = REQUIRED_COLUMNS[5:]

SUBJECT_LABELS = {
    "math_score": "Math",
    "reading_score": "Reading",
    "writing_score": "Writing",
}

PASS_MARK = 40          # a student passes when average_score >= 40
MIN_SCORE = 0
MAX_SCORE = 100

# Original CSV column names (lower-cased) mapped to clean snake_case names.
# Snake_case variants are included too, so an already-renamed CSV still works.
_COLUMN_NAME_MAP = {
    "gender": "gender",
    "race/ethnicity": "race_ethnicity",
    "race_ethnicity": "race_ethnicity",
    "parental level of education": "parental_level_of_education",
    "parental_level_of_education": "parental_level_of_education",
    "lunch": "lunch",
    "test preparation course": "test_preparation_course",
    "test_preparation_course": "test_preparation_course",
    "math score": "math_score",
    "math_score": "math_score",
    "reading score": "reading_score",
    "reading_score": "reading_score",
    "writing score": "writing_score",
    "writing_score": "writing_score",
}

# Display labels for the known category values (keys are lower-cased raw values).
# Values that are not listed are kept as they are.
_VALUE_LABELS = {
    "gender": {
        "female": "Female",
        "male": "Male",
    },
    "race_ethnicity": {
        "group a": "Group A",
        "group b": "Group B",
        "group c": "Group C",
        "group d": "Group D",
        "group e": "Group E",
    },
    "parental_level_of_education": {
        "some high school": "Some High School",
        "high school": "High School",
        "some college": "Some College",
        "associate's degree": "Associate's Degree",
        "bachelor's degree": "Bachelor's Degree",
        "master's degree": "Master's Degree",
    },
    "lunch": {
        "standard": "Standard",
        "free/reduced": "Free/Reduced",
    },
    "test_preparation_course": {
        "none": "None",
        "completed": "Completed",
    },
}

# Preferred ordering of categories in tables and charts.
# Parental education is ordered from the lowest to the highest level:
# "some high school" = attended high school without graduating, "high school" = graduate.
CATEGORY_ORDERS = {
    "gender": ["Female", "Male"],
    "race_ethnicity": ["Group A", "Group B", "Group C", "Group D", "Group E"],
    "parental_level_of_education": [
        "Some High School",
        "High School",
        "Some College",
        "Associate's Degree",
        "Bachelor's Degree",
        "Master's Degree",
    ],
    "lunch": ["Free/Reduced", "Standard"],
    "test_preparation_course": ["None", "Completed"],
}


# ---------------------------------------------------------------------------
# Shared helper
# ---------------------------------------------------------------------------
def ordered_categories(values, preferred_order: list[str]) -> list[str]:
    """Return unique category values: known values in preferred order, then unknown values sorted.

    Used by the charts and the dashboard to keep dropdowns, legends and axes in a
    readable order while still supporting categories that are not in the standard list.
    """
    unique_values = list(dict.fromkeys(str(value) for value in values))
    known = [value for value in preferred_order if value in unique_values]
    extras = sorted(value for value in unique_values if value not in preferred_order)
    return known + extras


# ---------------------------------------------------------------------------
# Step 1: Loading
# ---------------------------------------------------------------------------
def load_data(filepath: str | Path = DATA_PATH) -> pd.DataFrame:
    """Load the raw dataset from a CSV file.

    Raises a clear error if the file is missing, empty or cannot be parsed.
    ``utf-8-sig`` also handles CSV files that start with a byte-order mark.
    """
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}\n"
            "Please place 'StudentsPerformance.csv' inside the 'data' folder of the project."
        )
    try:
        return pd.read_csv(path, encoding="utf-8-sig")
    except pd.errors.EmptyDataError as exc:
        raise ValueError(f"Dataset file is empty: {path}") from exc
    except pd.errors.ParserError as exc:
        raise ValueError(f"Could not parse the CSV file '{path}': {exc}") from exc


# ---------------------------------------------------------------------------
# Step 2: Cleaning helpers
# ---------------------------------------------------------------------------
def _standardise_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """Rename columns to snake_case and check that all required columns exist."""
    renamed = df.rename(
        columns=lambda col: _COLUMN_NAME_MAP.get(str(col).strip().lower(), str(col).strip().lower())
    )

    missing_columns = [col for col in REQUIRED_COLUMNS if col not in renamed.columns]
    if missing_columns:
        raise ValueError("Dataset is missing required column(s): " + ", ".join(missing_columns))

    # Expected columns first (fixed order), any extra columns preserved at the end.
    ordered = REQUIRED_COLUMNS + [col for col in renamed.columns if col not in REQUIRED_COLUMNS]
    return renamed[ordered].copy()


def _standardise_text_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Trim whitespace and convert category values to consistent display labels.

    Blank strings are treated as missing values (NA) so they can be imputed later.
    """
    for col in CATEGORICAL_COLUMNS:
        raw = df[col].astype("string").str.strip().str.replace(r"\s+", " ", regex=True)
        raw = raw.mask(raw == "")                       # "" -> NA
        lookup = raw.str.lower()                        # case-insensitive matching
        mapped = lookup.map(_VALUE_LABELS[col])         # unknown values -> NA
        df[col] = mapped.fillna(raw)                    # keep unknown values as they are
    return df


def _coerce_scores(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Convert score columns to numbers; invalid values become NA.

    A value is invalid when it is not numeric or lies outside 0-100.
    Returns the cleaned DataFrame and the number of invalid values found.
    """
    invalid_count = 0
    for col in SCORE_COLUMNS:
        original_present = df[col].notna()
        numeric = pd.to_numeric(df[col], errors="coerce")
        not_numeric = original_present & numeric.isna()
        out_of_range = numeric.notna() & ((numeric < MIN_SCORE) | (numeric > MAX_SCORE))
        invalid_count += int((not_numeric | out_of_range).sum())
        df[col] = numeric.mask(out_of_range)
    return df, invalid_count


def verify_data(df: pd.DataFrame) -> dict[str, bool]:
    """Run consistency checks on a cleaned, feature-engineered DataFrame."""
    scores = df[SCORE_COLUMNS]
    return {
        "required_columns_present": all(col in df.columns for col in REQUIRED_COLUMNS),
        "row_count_positive": len(df) > 0,
        "no_missing_values": bool(df[REQUIRED_COLUMNS].isna().sum().sum() == 0),
        "no_duplicate_rows": bool(df.duplicated().sum() == 0),
        "scores_are_numeric": all(pd.api.types.is_numeric_dtype(df[col]) for col in SCORE_COLUMNS),
        "scores_within_0_and_100": bool(((scores >= MIN_SCORE) & (scores <= MAX_SCORE)).all().all()),
    }


def clean_data(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Clean the raw dataset and return ``(cleaned_df, report)``.

    Cleaning steps:
        1. Standardise column names and category labels.
        2. Convert scores to numbers and flag invalid values.
        3. Remove exact duplicate rows.
        4. Fill missing score values with the column median.
        5. Fill missing category values with the column mode.
        6. Run verification checks.
    """
    if df is None or df.empty:
        raise ValueError("The dataset is empty - nothing to clean.")

    data = df.copy()
    rows_before = len(data)

    # 1. Column names and text values
    data = _standardise_column_names(data)
    data = _standardise_text_columns(data)

    # 2. Scores as numbers (invalid values -> NA)
    data, invalid_scores = _coerce_scores(data)

    # Missing values before deduplication and imputation
    missing_before = data[REQUIRED_COLUMNS].isna().sum()
    missing_before = {col: int(count) for col, count in missing_before.items() if count > 0}

    # 3. Remove exact duplicates
    before_dedup = len(data)
    data = data.drop_duplicates().reset_index(drop=True)
    duplicates_removed = before_dedup - len(data)

    if data.empty:
        raise ValueError("No rows left after removing duplicate records - nothing to analyse.")

    # 4. Missing numeric values -> median
    numeric_imputed: dict[str, dict] = {}
    for col in SCORE_COLUMNS:
        missing_count = int(data[col].isna().sum())
        if missing_count == 0:
            continue
        median_value = data[col].median()
        if pd.isna(median_value):  # the whole column is missing / invalid
            raise ValueError(f"Column '{col}' has no valid score values - cannot impute.")
        data[col] = data[col].fillna(median_value)
        numeric_imputed[col] = {"missing": missing_count, "filled_with": round(float(median_value), 2)}

    # 5. Missing category values -> mode (most frequent value)
    categorical_imputed: dict[str, dict] = {}
    for col in CATEGORICAL_COLUMNS:
        missing_count = int(data[col].isna().sum())
        if missing_count == 0:
            continue
        modes = data[col].mode()
        fill_value = str(modes.iloc[0]) if not modes.empty else "Unknown"
        data[col] = data[col].fillna(fill_value)
        categorical_imputed[col] = {"missing": missing_count, "filled_with": fill_value}

    # Exam scores are whole numbers, so store them as integers
    for col in SCORE_COLUMNS:
        data[col] = data[col].round().astype(int)

    # 6. Verification
    checks = verify_data(data)
    failed_checks = [name for name, passed in checks.items() if not passed]
    if failed_checks:
        raise ValueError("Data verification failed: " + ", ".join(failed_checks))

    report = {
        "rows_before": rows_before,
        "rows_after": len(data),
        "missing_before": missing_before,
        "total_missing_before": int(sum(missing_before.values())),
        "duplicates_removed": duplicates_removed,
        "invalid_scores_fixed": invalid_scores,
        "numeric_imputed": numeric_imputed,
        "categorical_imputed": categorical_imputed,
        "checks": checks,
    }
    return data, report


# ---------------------------------------------------------------------------
# Step 3: Feature engineering
# ---------------------------------------------------------------------------
def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create ``student_id``, ``total_score``, ``average_score`` and ``result``.

    A student passes when ``average_score >= PASS_MARK`` (40).
    """
    data = df.copy()

    # Simple row number (1-based) so students can be referred to in tables
    if "student_id" not in data.columns:
        data.insert(0, "student_id", np.arange(1, len(data) + 1))

    data["total_score"] = data[SCORE_COLUMNS].sum(axis=1)
    data["average_score"] = (data["total_score"] / len(SCORE_COLUMNS)).round(2)
    data["result"] = np.where(data["average_score"] >= PASS_MARK, "Pass", "Fail")
    return data


def prepare_data(filepath: str | Path = DATA_PATH) -> pd.DataFrame:
    """One-call pipeline: load -> clean -> engineer features.

    This is the function used by the analysis script, the charts and the dashboard.
    """
    raw = load_data(filepath)
    cleaned, _ = clean_data(raw)
    return engineer_features(cleaned)


def verify_prepared_data(df: pd.DataFrame) -> dict[str, bool]:
    """Run all verification checks, including the engineered columns."""
    checks = verify_data(df)
    checks["result_values_valid"] = bool(set(df["result"].unique()) <= {"Pass", "Fail"})
    expected_total = df[SCORE_COLUMNS].sum(axis=1)
    checks["total_score_correct"] = bool((df["total_score"] == expected_total).all())
    expected_average = (expected_total / len(SCORE_COLUMNS)).round(2)
    checks["average_score_correct"] = bool((df["average_score"] == expected_average).all())
    expected_result = np.where(expected_average >= PASS_MARK, "Pass", "Fail")
    checks["result_matches_average"] = bool((df["result"].to_numpy() == expected_result).all())
    return checks


# ---------------------------------------------------------------------------
# Console report
# ---------------------------------------------------------------------------
def _print_heading(title: str) -> None:
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)


def main() -> None:
    """Run Steps 1-3 and print a readable report to the console."""
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 200)

    # ---- Step 1 -----------------------------------------------------------
    _print_heading("STEP 1: DATA LOADING")
    raw = load_data()
    print(f"Dataset loaded from : {DATA_PATH}")
    print(f"\nFirst five records:\n{raw.head().to_string(index=False)}")
    print(f"\nShape       : {raw.shape[0]} rows x {raw.shape[1]} columns")
    print(f"Columns     : {list(raw.columns)}")
    print(f"Data types  :\n{raw.dtypes.to_string()}")

    # ---- Step 2 -----------------------------------------------------------
    _print_heading("STEP 2: DATA CLEANING")
    cleaned, report = clean_data(raw)

    if report["total_missing_before"] == 0:
        print("Missing values found        : 0")
    else:
        print(f"Missing values found        : {report['total_missing_before']} -> {report['missing_before']}")
        for col, info in report["numeric_imputed"].items():
            print(f"  - {col}: {info['missing']} missing value(s) filled with median {info['filled_with']}")
        for col, info in report["categorical_imputed"].items():
            print(f"  - {col}: {info['missing']} missing value(s) filled with mode '{info['filled_with']}'")
    print(f"Duplicate rows removed      : {report['duplicates_removed']}")
    print(f"Invalid score values fixed  : {report['invalid_scores_fixed']}")
    print("\nVerification checks (all must be PASS):")
    for name, passed in report["checks"].items():
        print(f"  [{'PASS' if passed else 'FAIL'}] {name}")
    print(f"\nClean dataset shape         : {cleaned.shape[0]} rows x {cleaned.shape[1]} columns")

    # ---- Step 3 -----------------------------------------------------------
    _print_heading("STEP 3: FEATURE ENGINEERING")
    final = engineer_features(cleaned)
    added_columns = [col for col in final.columns if col not in cleaned.columns]
    print(f"New columns added: {added_columns}")
    print("\nFirst 10 students with the new features:")
    preview_columns = ["student_id", *SCORE_COLUMNS, "total_score", "average_score", "result"]
    print(final[preview_columns].head(10).to_string(index=False))

    print("\nFinal verification checks:")
    for name, passed in verify_prepared_data(final).items():
        print(f"  [{'PASS' if passed else 'FAIL'}] {name}")

    pass_count = int((final["result"] == "Pass").sum())
    print(f"\nStudents who passed (average >= {PASS_MARK}): {pass_count} / {len(final)} "
          f"({pass_count / len(final) * 100:.2f}%)")


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, ValueError) as error:
        print(f"ERROR: {error}")
        sys.exit(1)
