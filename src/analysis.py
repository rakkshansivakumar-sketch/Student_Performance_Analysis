"""
analysis.py
-----------
Step 4 of the Student Performance Analysis project: Exploratory Data Analysis.

Every function takes the prepared DataFrame (output of
``data_cleaning.prepare_data``) and returns a plain Python result
(dict, DataFrame or Series) so it can be reused by the console report,
the charts, the notebook and the Streamlit dashboard.

Run this file directly for a full console report::

    python src/analysis.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

if __package__:  # imported as part of the package, e.g. "from src.analysis import ..."
    from .data_cleaning import (
        CATEGORY_ORDERS,
        PASS_MARK,
        SCORE_COLUMNS,
        SUBJECT_LABELS,
        prepare_data,
    )
else:  # run directly, e.g. "python src/analysis.py"
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from data_cleaning import (  # type: ignore[no-redef]
        CATEGORY_ORDERS,
        PASS_MARK,
        SCORE_COLUMNS,
        SUBJECT_LABELS,
        prepare_data,
    )


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------
def _sort_by_category(frame: pd.DataFrame, column: str, order: list[str]) -> pd.DataFrame:
    """Sort a summary table by a preferred category order (unknown values last)."""
    order_map = {value: position for position, value in enumerate(order)}
    frame = frame.copy()
    frame["_order"] = frame[column].map(order_map).fillna(len(order))
    frame = frame.sort_values(["_order", column], kind="mergesort").drop(columns="_order")
    return frame.reset_index(drop=True)


def _performance_by(df: pd.DataFrame, group_col: str) -> pd.DataFrame:
    """Average scores, student count and pass % for each category of ``group_col``."""
    grouped = df.groupby(group_col, observed=True)
    summary = grouped.agg(
        students=("average_score", "size"),
        math_score=("math_score", "mean"),
        reading_score=("reading_score", "mean"),
        writing_score=("writing_score", "mean"),
        average_score=("average_score", "mean"),
        pass_percentage=("result", lambda values: (values == "Pass").mean() * 100),
    ).round(2)
    return summary.reset_index()


# ---------------------------------------------------------------------------
# Overall and subject-wise performance
# ---------------------------------------------------------------------------
def overall_average_scores(df: pd.DataFrame) -> dict[str, float]:
    """Average score for each subject and the overall average across all students."""
    return {
        "math_score": round(float(df["math_score"].mean()), 2),
        "reading_score": round(float(df["reading_score"].mean()), 2),
        "writing_score": round(float(df["writing_score"].mean()), 2),
        "overall_average": round(float(df["average_score"].mean()), 2),
    }


def highest_lowest_scores(df: pd.DataFrame) -> pd.DataFrame:
    """Highest and lowest score per subject, with spread statistics."""
    rows = []
    for subject in SCORE_COLUMNS:
        rows.append(
            {
                "subject": SUBJECT_LABELS[subject],
                "highest_score": int(df[subject].max()),
                "lowest_score": int(df[subject].min()),
                "mean": round(float(df[subject].mean()), 2),
                "median": round(float(df[subject].median()), 2),
                "std_dev": round(float(df[subject].std()), 2),
            }
        )
    return pd.DataFrame(rows)


def subject_performance(df: pd.DataFrame) -> pd.DataFrame:
    """Subject-wise summary: averages, spread, range and pass percentage."""
    rows = []
    for subject in SCORE_COLUMNS:
        passed = int((df[subject] >= PASS_MARK).sum())
        rows.append(
            {
                "subject": SUBJECT_LABELS[subject],
                "average_score": round(float(df[subject].mean()), 2),
                "median_score": round(float(df[subject].median()), 2),
                "highest_score": int(df[subject].max()),
                "lowest_score": int(df[subject].min()),
                "pass_percentage": round(passed / len(df) * 100, 2),
            }
        )
    return pd.DataFrame(rows)


def pass_percentages(df: pd.DataFrame) -> dict:
    """Pass percentages per subject and overall.

    * Subject pass percentage: share of students scoring >= PASS_MARK in that subject.
    * all_three_subjects_percentage: share of students passing all three subjects.
    * overall_pass_percentage: share of students with average_score >= PASS_MARK.
    """
    subject_pass = {}
    for subject in SCORE_COLUMNS:
        passed = (df[subject] >= PASS_MARK).mean() * 100
        subject_pass[SUBJECT_LABELS[subject]] = round(float(passed), 2)

    passed_all_three = (df[SCORE_COLUMNS] >= PASS_MARK).all(axis=1).mean() * 100
    overall_pass = (df["result"] == "Pass").mean() * 100

    return {
        "pass_mark": PASS_MARK,
        "subject_pass_percentage": subject_pass,
        "all_three_subjects_percentage": round(float(passed_all_three), 2),
        "overall_pass_percentage": round(float(overall_pass), 2),
    }


def pass_fail_distribution(df: pd.DataFrame) -> pd.DataFrame:
    """Number and percentage of students in each result category (Pass / Fail)."""
    counts = df["result"].value_counts().reindex(["Pass", "Fail"], fill_value=0)
    distribution = counts.rename_axis("result").reset_index(name="students")
    distribution["percentage"] = (distribution["students"] / len(df) * 100).round(2)
    return distribution


def correlation_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Pearson correlation matrix of the three subject scores."""
    return df[SCORE_COLUMNS].corr()


# ---------------------------------------------------------------------------
# Group comparisons
# ---------------------------------------------------------------------------
def gender_performance(df: pd.DataFrame) -> pd.DataFrame:
    """Gender-wise performance comparison."""
    summary = _performance_by(df, "gender")
    return _sort_by_category(summary, "gender", CATEGORY_ORDERS["gender"])


def lunch_performance(df: pd.DataFrame) -> pd.DataFrame:
    """Lunch-type performance comparison (free/reduced vs standard)."""
    summary = _performance_by(df, "lunch")
    return _sort_by_category(summary, "lunch", CATEGORY_ORDERS["lunch"])


def test_preparation_performance(df: pd.DataFrame) -> pd.DataFrame:
    """Performance comparison by test preparation course status."""
    summary = _performance_by(df, "test_preparation_course")
    return _sort_by_category(summary, "test_preparation_course", CATEGORY_ORDERS["test_preparation_course"])


def parental_education_performance(df: pd.DataFrame) -> pd.DataFrame:
    """Performance by parental level of education (lowest to highest level)."""
    summary = _performance_by(df, "parental_level_of_education")
    return _sort_by_category(summary, "parental_level_of_education", CATEGORY_ORDERS["parental_level_of_education"])


# ---------------------------------------------------------------------------
# Top students
# ---------------------------------------------------------------------------
def top_students(df: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    """Return the top ``n`` students ranked by total score (highest first)."""
    sort_columns = ["total_score", "math_score", "reading_score", "writing_score"]
    ranked = df.sort_values(sort_columns, ascending=False, kind="mergesort").head(n).copy()
    ranked.insert(0, "rank", range(1, len(ranked) + 1))

    columns = [
        "rank", "student_id", "gender", "race_ethnicity", "parental_level_of_education",
        "lunch", "test_preparation_course", "math_score", "reading_score", "writing_score",
        "total_score", "average_score",
    ]
    return ranked[columns].reset_index(drop=True)


# ---------------------------------------------------------------------------
# Full analysis bundle
# ---------------------------------------------------------------------------
def run_full_analysis(df: pd.DataFrame) -> dict:
    """Run every analysis and return the results in one dictionary."""
    return {
        "overall_average": overall_average_scores(df),
        "highest_lowest": highest_lowest_scores(df),
        "subject_performance": subject_performance(df),
        "pass_percentages": pass_percentages(df),
        "gender_performance": gender_performance(df),
        "lunch_performance": lunch_performance(df),
        "parental_education_performance": parental_education_performance(df),
        "test_preparation_performance": test_preparation_performance(df),
        "top_students": top_students(df),
        "correlation": correlation_matrix(df),
        "pass_fail_distribution": pass_fail_distribution(df),
    }


# ---------------------------------------------------------------------------
# Console report
# ---------------------------------------------------------------------------
def _print_heading(title: str) -> None:
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)


def print_analysis_report(df: pd.DataFrame) -> None:
    """Print the complete EDA report for a prepared DataFrame."""
    results = run_full_analysis(df)

    _print_heading("OVERALL AVERAGE SCORES")
    for name, value in results["overall_average"].items():
        print(f"{name:<18}: {value:.2f}")

    _print_heading("HIGHEST AND LOWEST SCORES")
    print(results["highest_lowest"].to_string(index=False))

    _print_heading("SUBJECT-WISE PERFORMANCE")
    print(results["subject_performance"].to_string(index=False))

    _print_heading(f"PASS PERCENTAGES (pass mark = {PASS_MARK})")
    percentages = results["pass_percentages"]
    for subject, value in percentages["subject_pass_percentage"].items():
        print(f"{subject + ' pass %':<30}: {value:.2f}%")
    print(f"{'Pass all three subjects %':<30}: {percentages['all_three_subjects_percentage']:.2f}%")
    print(f"{'Overall pass % (average)':<30}: {percentages['overall_pass_percentage']:.2f}%")

    _print_heading("GENDER-WISE PERFORMANCE")
    print(results["gender_performance"].to_string(index=False))

    _print_heading("LUNCH-TYPE PERFORMANCE")
    print(results["lunch_performance"].to_string(index=False))

    _print_heading("PARENTAL EDUCATION vs PERFORMANCE")
    print(results["parental_education_performance"].to_string(index=False))

    _print_heading("TEST PREPARATION COURSE vs PERFORMANCE")
    print(results["test_preparation_performance"].to_string(index=False))

    _print_heading("TOP 10 STUDENTS (by total score)")
    print(results["top_students"].to_string(index=False))

    _print_heading("SUBJECT CORRELATION MATRIX")
    print(results["correlation"].round(3).to_string())

    _print_heading("PASS vs FAIL DISTRIBUTION")
    print(results["pass_fail_distribution"].to_string(index=False))


def main() -> None:
    """Load and prepare the data, then print the complete analysis report."""
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 220)

    df = prepare_data()
    print(f"Analysing cleaned dataset: {df.shape[0]} students x {df.shape[1]} columns")
    print_analysis_report(df)


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, ValueError) as error:
        print(f"ERROR: {error}")
        sys.exit(1)
