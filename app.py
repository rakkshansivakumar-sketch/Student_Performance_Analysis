"""
app.py
------
Step 6 of the Student Performance Analysis project: an interactive Streamlit dashboard.

Run it from the project folder with::

    streamlit run app.py

The dashboard reuses the cleaning pipeline (``src/data_cleaning.py``), the analysis
functions (``src/analysis.py``) and the chart functions (``src/visualization.py``).
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # charts are rendered inside Streamlit, so no display window is needed

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src.analysis import (
    gender_performance,
    lunch_performance,
    overall_average_scores,
    parental_education_performance,
    pass_percentages,
    subject_performance,
    test_preparation_performance,
    top_students,
)
from src.data_cleaning import (
    CATEGORY_ORDERS,
    DATA_PATH,
    PASS_MARK,
    ordered_categories,
    prepare_data,
)
from src.visualization import (
    plot_gender_score_comparison,
    plot_lunch_type_performance,
    plot_math_score_histogram,
    plot_parental_education_vs_average,
    plot_pass_fail_distribution,
    plot_reading_score_histogram,
    plot_subject_correlation_heatmap,
    plot_test_preparation_comparison,
    plot_top_10_students,
    plot_writing_score_histogram,
)

# ---------------------------------------------------------------------------
# Page configuration (must be the first Streamlit command in the script)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Student Performance Analysis",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Sidebar filters: DataFrame column -> label shown to the user
FILTER_COLUMNS = {
    "gender": "Gender",
    "lunch": "Lunch type",
    "test_preparation_course": "Test preparation course",
}

# Readable table headers
GROUP_COLUMN_LABELS = {
    "gender": "Gender",
    "lunch": "Lunch Type",
    "test_preparation_course": "Test Preparation Course",
    "parental_level_of_education": "Parental Level of Education",
}
SUMMARY_COLUMN_LABELS = {
    **GROUP_COLUMN_LABELS,
    "students": "Students",
    "math_score": "Math Avg",
    "reading_score": "Reading Avg",
    "writing_score": "Writing Avg",
    "average_score": "Overall Avg",
    "pass_percentage": "Pass %",
}
SUBJECT_TABLE_LABELS = {
    "subject": "Subject",
    "average_score": "Average Score",
    "median_score": "Median Score",
    "highest_score": "Highest Score",
    "lowest_score": "Lowest Score",
    "pass_percentage": f"Pass % (score ≥ {PASS_MARK})",
}
TOP_TABLE_LABELS = {
    "rank": "Rank",
    "student_id": "Student ID",
    "gender": "Gender",
    "race_ethnicity": "Race / Ethnicity",
    "parental_level_of_education": "Parental Education",
    "lunch": "Lunch",
    "test_preparation_course": "Test Prep",
    "math_score": "Math",
    "reading_score": "Reading",
    "writing_score": "Writing",
    "total_score": "Total (out of 300)",
    "average_score": "Average",
}

# Comparison choices for the "Student Performance Comparison" tab
# label -> (column, summary function, plotting function)
COMPARISONS = {
    "Gender": ("gender", gender_performance, plot_gender_score_comparison),
    "Lunch type": ("lunch", lunch_performance, plot_lunch_type_performance),
    "Test preparation course": (
        "test_preparation_course",
        test_preparation_performance,
        plot_test_preparation_comparison,
    ),
    "Parental education": (
        "parental_level_of_education",
        parental_education_performance,
        plot_parental_education_vs_average,
    ),
}


# ---------------------------------------------------------------------------
# Data, filters and small display helpers
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner="Loading and preparing the dataset ...")
def load_dashboard_data() -> pd.DataFrame:
    """Load, clean and prepare the dataset once; Streamlit caches the result."""
    return prepare_data(DATA_PATH)


def apply_filters(df: pd.DataFrame, selections: dict[str, list[str]]) -> pd.DataFrame:
    """Keep only the students whose values are selected in every filter."""
    mask = pd.Series(True, index=df.index)
    for column, selected_values in selections.items():
        mask &= df[column].isin(selected_values)
    return df.loc[mask].copy()


def build_sidebar_filters(df: pd.DataFrame) -> dict[str, list[str]]:
    """Draw the interactive filters in the sidebar and return the current selections."""
    st.sidebar.header("🔍 Filters")
    st.sidebar.caption("Narrow down the students. Every number, chart and table updates instantly.")

    selections: dict[str, list[str]] = {}
    for column, label in FILTER_COLUMNS.items():
        options = ordered_categories(df[column].tolist(), CATEGORY_ORDERS[column])
        selections[column] = st.sidebar.multiselect(
            label,
            options=options,
            default=options,  # start with every option selected
            key=f"filter_{column}",
            placeholder="Choose at least one option",
        )
    return selections


def render_chart(fig) -> None:
    """Display a Matplotlib figure in Streamlit and free its memory afterwards."""
    st.pyplot(fig, width="stretch")
    plt.close(fig)


def show_summary_table(df: pd.DataFrame, group_column: str) -> None:
    """Show a styled performance table with readable column headers."""
    headers = {key: value for key, value in SUMMARY_COLUMN_LABELS.items() if key in df.columns}
    st.dataframe(df.rename(columns=headers), hide_index=True, width="stretch")


# ---------------------------------------------------------------------------
# Dashboard sections
# ---------------------------------------------------------------------------
def show_kpis(df: pd.DataFrame, total_students: int) -> dict:
    """Show the headline metrics for the currently filtered students."""
    averages = overall_average_scores(df)
    passes = pass_percentages(df)

    columns = st.columns(6)
    columns[0].metric("Total Students", f"{len(df):,}", help=f"{total_students:,} students in the full dataset")
    columns[1].metric(
        "Overall Average Score",
        f"{averages['overall_average']:.2f}",
        help="Mean of every student's average score (Math + Reading + Writing) / 3",
    )
    columns[2].metric("Math Average", f"{averages['math_score']:.2f}")
    columns[3].metric("Reading Average", f"{averages['reading_score']:.2f}")
    columns[4].metric("Writing Average", f"{averages['writing_score']:.2f}")
    columns[5].metric(
        "Pass Percentage",
        f"{passes['overall_pass_percentage']:.1f}%",
        help=f"Share of students with an average score of {PASS_MARK} or more",
    )

    st.caption(
        f"Showing **{len(df):,} of {total_students:,}** students · "
        f"Pass = average score ≥ {PASS_MARK} · "
        f"**{passes['all_three_subjects_percentage']:.1f}%** of the shown students passed "
        f"all three subjects individually (score ≥ {PASS_MARK} in each)."
    )
    return passes


def show_subject_tab(df: pd.DataFrame, passes: dict) -> None:
    """Tab 1: score distributions, correlation, pass/fail chart and subject summary."""
    st.subheader("Score distributions")
    st.caption(
        "Each histogram uses 5-point score bins. The dashed line is the mean of the "
        "currently shown students; the dotted red line is the pass mark (40)."
    )

    histogram_columns = st.columns(3)
    histograms = [
        (plot_math_score_histogram, "Mathematics score distribution"),
        (plot_reading_score_histogram, "Reading score distribution"),
        (plot_writing_score_histogram, "Writing score distribution"),
    ]
    for column, (plot_function, alt_text) in zip(histogram_columns, histograms):
        with column:
            render_chart(plot_function(df, figsize=(6, 4.4)))
            st.caption(alt_text)

    st.subheader("Correlation and pass rate")
    left, right = st.columns(2)
    with left:
        render_chart(plot_subject_correlation_heatmap(df, figsize=(6.5, 5.2)))
        st.caption("Pearson correlation between subject scores (−1 to +1; closer to 1 = stronger positive relationship).")
    with right:
        render_chart(plot_pass_fail_distribution(df, figsize=(6.5, 5)))
        st.caption(f"Pass = average score ≥ {PASS_MARK}; Fail = average score below {PASS_MARK}.")

    st.subheader("Subject-wise summary")
    subject_table = subject_performance(df).rename(columns=SUBJECT_TABLE_LABELS)
    st.dataframe(subject_table, hide_index=True, width="stretch")
    pass_by_subject = passes["subject_pass_percentage"]
    st.caption(
        f"Pass rate per subject (score ≥ {PASS_MARK}): "
        f"Math {pass_by_subject['Math']:.1f}% · Reading {pass_by_subject['Reading']:.1f}% · "
        f"Writing {pass_by_subject['Writing']:.1f}% · "
        f"All three subjects {passes['all_three_subjects_percentage']:.1f}%"
    )


def show_comparison_tab(df: pd.DataFrame) -> None:
    """Tab 2: compare subject averages between groups."""
    choice = st.selectbox("Choose a comparison", list(COMPARISONS), key="comparison_choice")
    group_column, summary_function, plot_function = COMPARISONS[choice]

    render_chart(plot_function(df, figsize=(10, 5)))
    st.caption(
        "n = number of currently shown students in each group. Bar labels show the group "
        "average for each subject; hover over a bar to see its exact value."
    )

    st.subheader(f"{choice}: summary table")
    show_summary_table(summary_function(df), group_column)
    st.caption(
        "Pass % = share of students in the group whose average score is 40 or more. "
        "Group differences describe the data; they do not prove that a factor causes a score change."
    )


def show_top_students_tab(df: pd.DataFrame) -> None:
    """Tab 3: Top 10 students chart and table."""
    top = top_students(df, n=10)

    render_chart(plot_top_10_students(df, n=10, figsize=(10, 5.5)))
    st.caption(
        "Top 10 students among the currently shown students, ranked by total score. "
        "Ties are ordered by Math, then Reading, then Writing score."
    )

    st.subheader("Top 10 students table")
    st.dataframe(top.rename(columns=TOP_TABLE_LABELS), hide_index=True, width="stretch")
    st.caption(
        "Student ID = row number of the student in the original CSV file. "
        "Total = Math + Reading + Writing; Average = Total / 3."
    )


# ---------------------------------------------------------------------------
# Main dashboard
# ---------------------------------------------------------------------------
def main() -> None:
    # ---- Data --------------------------------------------------------------
    try:
        data = load_dashboard_data()
    except (FileNotFoundError, ValueError) as error:
        st.error(f"Could not load the dataset.\n\n{error}")
        st.stop()

    # ---- Title and introduction -------------------------------------------
    st.title("🎓 Student Performance Analysis")
    st.markdown(
        "This dashboard explores how **gender**, **parental level of education**, **lunch type** "
        "and **test preparation course** relate to students' **mathematics, reading and writing** "
        "scores. Use the filters in the left sidebar to explore different groups of students."
    )

    # ---- Filters -----------------------------------------------------------
    selections = build_sidebar_filters(data)
    filtered = apply_filters(data, selections)

    if filtered.empty:
        st.warning(
            "No students match the selected filters. Please choose at least one option in each filter."
        )
        st.stop()

    st.sidebar.divider()
    st.sidebar.download_button(
        "⬇️ Download shown students (CSV)",
        data=filtered.to_csv(index=False).encode("utf-8"),
        file_name="filtered_students.csv",
        mime="text/csv",
        width="stretch",
    )
    st.sidebar.caption(
        f"Dataset: Students Performance in Exams (Kaggle) · {len(data):,} students, 8 columns · "
        f"Pass mark: average score ≥ {PASS_MARK}."
    )

    # ---- Headline metrics ---------------------------------------------------
    passes = show_kpis(filtered, total_students=len(data))

    # ---- Tabs -----------------------------------------------------------------
    subject_tab, comparison_tab, top_tab = st.tabs(
        ["📊 Subject Performance", "👥 Student Performance Comparison", "🏆 Top 10 Students"]
    )
    with subject_tab:
        show_subject_tab(filtered, passes)
    with comparison_tab:
        show_comparison_tab(filtered)
    with top_tab:
        show_top_students_tab(filtered)

    st.divider()
    st.caption(
        "Student Performance Analysis Using Python · Built with Pandas, Matplotlib, Seaborn and Streamlit · "
        "All metrics, charts and tables are calculated live from the dataset."
    )


if __name__ == "__main__":
    main()
