"""
visualization.py
----------------
Step 5 of the Student Performance Analysis project: data visualization.

Creates the 10 required charts with Matplotlib and Seaborn and saves them as
PNG files inside ``outputs/charts/``::

    python src/visualization.py

Every ``plot_*`` function returns a Matplotlib ``Figure`` without saving it,
so the same functions are reused by the Streamlit dashboard (``app.py``).
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

if __package__:  # imported as part of the package, e.g. "from src.visualization import ..."
    from .analysis import (
        correlation_matrix,
        gender_performance,
        lunch_performance,
        parental_education_performance,
        pass_fail_distribution,
        test_preparation_performance,
        top_students,
    )
    from .data_cleaning import (
        CATEGORY_ORDERS,
        PASS_MARK,
        SCORE_COLUMNS,
        SUBJECT_LABELS,
        ordered_categories,
        prepare_data,
    )
else:  # run directly, e.g. "python src/visualization.py"
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from analysis import (  # type: ignore[no-redef]
        correlation_matrix,
        gender_performance,
        lunch_performance,
        parental_education_performance,
        pass_fail_distribution,
        test_preparation_performance,
        top_students,
    )
    from data_cleaning import (  # type: ignore[no-redef]
        CATEGORY_ORDERS,
        PASS_MARK,
        SCORE_COLUMNS,
        SUBJECT_LABELS,
        ordered_categories,
        prepare_data,
    )

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
CHARTS_DIR = PROJECT_ROOT / "outputs" / "charts"
CHART_DPI = 150

# One colour per subject and per result, used consistently in every chart
SUBJECT_COLORS = {"Math": "#4C72B0", "Reading": "#DD8452", "Writing": "#55A868"}
PASS_COLOR = "#55A868"
FAIL_COLOR = "#C44E52"
TEXT_COLOR = "#333333"

# Consistent, clean look for all charts
sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["figure.facecolor"] = "white"
plt.rcParams["axes.facecolor"] = "white"
plt.rcParams["savefig.facecolor"] = "white"


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------
def _finalise_axes(ax, title: str, xlabel: str, ylabel: str) -> None:
    """Apply the shared title / axis-label / tick styling to an Axes object."""
    ax.set_title(title, fontsize=13, fontweight="bold", pad=12, color=TEXT_COLOR)
    ax.set_xlabel(xlabel, fontsize=11, color=TEXT_COLOR)
    ax.set_ylabel(ylabel, fontsize=11, color=TEXT_COLOR)
    ax.tick_params(labelsize=10, colors=TEXT_COLOR)
    sns.despine(ax=ax)


# ---------------------------------------------------------------------------
# Charts 1-3: score histograms
# ---------------------------------------------------------------------------
def _score_histogram(df: pd.DataFrame, subject: str, color: str, figsize=(8, 5)):
    """Shared implementation for the three subject-score histograms."""
    label = SUBJECT_LABELS[subject]
    scores = df[subject]
    mean_value = float(scores.mean())

    fig, ax = plt.subplots(figsize=figsize)
    sns.histplot(
        data=df,
        x=subject,
        bins=range(0, 105, 5),  # 5-point score bins from 0 to 100
        color=color,
        edgecolor="white",
        alpha=0.85,
        kde=scores.nunique() > 1,  # a KDE needs at least two different values
        line_kws={"linewidth": 2},
        ax=ax,
    )

    # Reference lines: mean score and pass mark
    ax.axvline(mean_value, color=TEXT_COLOR, linestyle="--", linewidth=1.4,
               label=f"Mean = {mean_value:.2f}")
    ax.axvline(PASS_MARK, color=FAIL_COLOR, linestyle=":", linewidth=1.6,
               label=f"Pass mark = {PASS_MARK}")
    ax.legend(loc="upper left", frameon=True, fontsize=9)

    ax.set_xlim(0, 100)
    ax.set_xticks(range(0, 101, 10))
    _finalise_axes(ax, f"Distribution of {label} Scores", f"{label} Score", "Number of Students")
    fig.tight_layout()
    return fig


def plot_math_score_histogram(df: pd.DataFrame, figsize=(8, 5)):
    """Chart 1: Mathematics score histogram."""
    return _score_histogram(df, "math_score", SUBJECT_COLORS["Math"], figsize=figsize)


def plot_reading_score_histogram(df: pd.DataFrame, figsize=(8, 5)):
    """Chart 2: Reading score histogram."""
    return _score_histogram(df, "reading_score", SUBJECT_COLORS["Reading"], figsize=figsize)


def plot_writing_score_histogram(df: pd.DataFrame, figsize=(8, 5)):
    """Chart 3: Writing score histogram."""
    return _score_histogram(df, "writing_score", SUBJECT_COLORS["Writing"], figsize=figsize)


# ---------------------------------------------------------------------------
# Charts 4-7: group comparisons
# ---------------------------------------------------------------------------
def _grouped_subject_bars(
    summary: pd.DataFrame,
    category_col: str,
    order: list[str],
    xlabel: str,
    title: str,
    figsize=(9, 5.5),
):
    """Grouped bar chart: Math / Reading / Writing averages for each category."""
    # Wide table -> long table, which is the format Seaborn expects for grouped bars
    long = summary.melt(
        id_vars=category_col,
        value_vars=list(SCORE_COLUMNS),
        var_name="subject",
        value_name="mean_score",
    )
    long["subject"] = long["subject"].map(SUBJECT_LABELS)
    long[category_col] = pd.Categorical(long[category_col], categories=order, ordered=True)

    counts = summary.set_index(category_col)["students"].to_dict()

    fig, ax = plt.subplots(figsize=figsize)
    sns.barplot(
        data=long,
        x=category_col,
        y="mean_score",
        hue="subject",
        order=order,
        hue_order=list(SUBJECT_COLORS),
        palette=SUBJECT_COLORS,
        errorbar=None,  # bars already show the group averages
        width=0.72,
        ax=ax,
    )

    # Write each average on top of its bar
    for container in ax.containers:
        ax.bar_label(container, fmt="%.1f", padding=2, fontsize=9, color=TEXT_COLOR)

    # Show the number of students in each category under the tick label
    ax.set_xticks(range(len(order)), labels=[f"{value}\n(n={int(counts[value])})" for value in order])
    ax.set_ylim(0, 100)
    ax.legend(title="Subject", loc="upper right", fontsize=9, title_fontsize=10, frameon=True)
    _finalise_axes(ax, title, xlabel, "Average Score")
    fig.tight_layout()
    return fig


def plot_gender_score_comparison(df: pd.DataFrame, figsize=(9, 5.5)):
    """Chart 4: Gender-wise average score comparison."""
    summary = gender_performance(df)
    order = ordered_categories(summary["gender"], CATEGORY_ORDERS["gender"])
    return _grouped_subject_bars(
        summary, "gender", order, "Gender", "Gender-wise Score Comparison", figsize=figsize
    )


def plot_lunch_type_performance(df: pd.DataFrame, figsize=(9, 5.5)):
    """Chart 5: Lunch-type performance comparison."""
    summary = lunch_performance(df)
    order = ordered_categories(summary["lunch"], CATEGORY_ORDERS["lunch"])
    return _grouped_subject_bars(
        summary, "lunch", order, "Lunch Type", "Lunch-type Performance Comparison", figsize=figsize
    )


def plot_test_preparation_comparison(df: pd.DataFrame, figsize=(9, 5.5)):
    """Chart 6: Test preparation course performance comparison."""
    summary = test_preparation_performance(df)
    order = ordered_categories(summary["test_preparation_course"], CATEGORY_ORDERS["test_preparation_course"])
    return _grouped_subject_bars(
        summary,
        "test_preparation_course",
        order,
        "Test Preparation Course",
        "Test Preparation Course Comparison",
        figsize=figsize,
    )


def plot_parental_education_vs_average(df: pd.DataFrame, figsize=(9, 5.5)):
    """Chart 7: Parental level of education vs average score (lowest to highest level)."""
    column = "parental_level_of_education"
    summary = parental_education_performance(df)
    order = ordered_categories(summary[column], CATEGORY_ORDERS[column])
    counts = summary.set_index(column)["students"].to_dict()

    # Tick labels show the sample size of each education level
    labels = {category: f"{category} (n={int(counts[category])})" for category in order}
    label_order = [labels[category] for category in order]
    plot_df = summary.assign(label=summary[column].map(labels))

    # Darker shade for higher average scores (ordered from lowest to highest education)
    shades = plt.get_cmap("Blues")(np.linspace(0.50, 0.88, len(label_order)))
    palette = {label: colour for label, colour in zip(label_order, shades)}

    fig, ax = plt.subplots(figsize=figsize)
    sns.barplot(
        data=plot_df,
        x="average_score",
        y="label",
        order=label_order,
        hue="label",
        palette=palette,
        legend=False,
        errorbar=None,
        width=0.7,
        ax=ax,
    )
    for container in ax.containers:
        ax.bar_label(container, fmt="%.2f", padding=4, fontsize=9.5, color=TEXT_COLOR)
    # Small margin after 100 so the label of a full-score bar (100.00) stays inside the plot
    ax.set_xlim(0, 112)
    ax.set_xticks(range(0, 101, 20))
    _finalise_axes(ax, "Parental Education vs Average Score", "Average Score", "Parental Level of Education")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Charts 8-10: correlation, top students, pass/fail
# ---------------------------------------------------------------------------
def plot_subject_correlation_heatmap(df: pd.DataFrame, figsize=(7, 5.5)):
    """Chart 8: Correlation heatmap of Math, Reading and Writing scores."""
    correlation = correlation_matrix(df).rename(index=SUBJECT_LABELS, columns=SUBJECT_LABELS)

    fig, ax = plt.subplots(figsize=figsize)
    sns.heatmap(
        correlation,
        annot=True,
        fmt=".3f",
        cmap="Blues",
        vmin=0,
        vmax=1,
        square=True,
        linewidths=1,
        linecolor="white",
        cbar_kws={"label": "Correlation", "shrink": 0.85},
        annot_kws={"fontsize": 12, "fontweight": "bold"},
        ax=ax,
    )
    # White numbers on dark cells, dark numbers on light cells (easier to read)
    for text in ax.texts:
        text.set_color("white" if float(text.get_text()) > 0.8 else "#1a1a1a")
    ax.set_title("Correlation Between Subject Scores", fontsize=13, fontweight="bold", pad=12, color=TEXT_COLOR)
    ax.set_xlabel("Subject", fontsize=11, color=TEXT_COLOR)
    ax.set_ylabel("Subject", fontsize=11, color=TEXT_COLOR)
    ax.tick_params(labelsize=10, colors=TEXT_COLOR)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0)
    fig.tight_layout()
    return fig


def plot_top_10_students(df: pd.DataFrame, figsize=(9, 6), n: int = 10):
    """Chart 9: Top 10 students by total score (highest at the top)."""
    top = top_students(df, n=n).iloc[::-1].reset_index(drop=True)

    labels = [f"#{int(row.rank)}  Student {int(row.student_id)}" for row in top.itertuples(index=False)]
    value_labels = [
        f"{int(row.total_score)} / 300  (avg {row.average_score:.2f})" for row in top.itertuples(index=False)
    ]

    fig, ax = plt.subplots(figsize=figsize)
    bars = ax.barh(labels, top["total_score"], color="#4C72B0", height=0.68)
    # White background behind each label keeps it readable over the gridlines
    ax.bar_label(
        bars,
        labels=value_labels,
        padding=4,
        fontsize=9,
        color=TEXT_COLOR,
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5},
    )
    ax.set_xlim(0, 300 * 1.34)  # room for the value labels
    ax.set_xticks(range(0, 301, 50))
    count = len(top)
    title = f"Top {count} Student{'s' if count != 1 else ''} by Total Score"
    _finalise_axes(ax, title, "Total Score (out of 300)", "Student")
    fig.tight_layout()
    return fig


def plot_pass_fail_distribution(df: pd.DataFrame, figsize=(7, 5)):
    """Chart 10: Pass vs Fail distribution (average score >= pass mark)."""
    distribution = pass_fail_distribution(df)
    colors = [PASS_COLOR if result == "Pass" else FAIL_COLOR for result in distribution["result"]]
    labels = [
        f"{int(count)} students\n({percentage:.1f}%)"
        for count, percentage in zip(distribution["students"], distribution["percentage"])
    ]

    fig, ax = plt.subplots(figsize=figsize)
    bars = ax.bar(distribution["result"], distribution["students"], color=colors, width=0.55)
    ax.bar_label(bars, labels=labels, padding=6, fontsize=10, fontweight="bold", color=TEXT_COLOR)
    highest = max(int(distribution["students"].max()), 1)
    ax.set_ylim(0, highest * 1.22)
    _finalise_axes(
        ax,
        f"Pass vs Fail Distribution (average score \u2265 {PASS_MARK})",
        "Result",
        "Number of Students",
    )
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Chart registry, generation and console entry point
# ---------------------------------------------------------------------------
# (file name, description, plotting function)
CHART_SPECS = [
    ("01_math_score_histogram.png", "Mathematics score histogram", plot_math_score_histogram),
    ("02_reading_score_histogram.png", "Reading score histogram", plot_reading_score_histogram),
    ("03_writing_score_histogram.png", "Writing score histogram", plot_writing_score_histogram),
    ("04_gender_score_comparison.png", "Gender-wise score comparison", plot_gender_score_comparison),
    ("05_lunch_type_performance.png", "Lunch-type performance comparison", plot_lunch_type_performance),
    ("06_test_preparation_comparison.png", "Test preparation comparison", plot_test_preparation_comparison),
    ("07_parental_education_vs_average_score.png", "Parental education vs average score", plot_parental_education_vs_average),
    ("08_subject_correlation_heatmap.png", "Subject correlation heatmap", plot_subject_correlation_heatmap),
    ("09_top_10_students.png", "Top 10 students bar chart", plot_top_10_students),
    ("10_pass_fail_distribution.png", "Pass vs fail distribution", plot_pass_fail_distribution),
]


def save_chart(fig, filename: str, charts_dir: str | Path = CHARTS_DIR) -> Path:
    """Save a figure as a PNG file inside ``charts_dir`` and return the path."""
    charts_path = Path(charts_dir)
    charts_path.mkdir(parents=True, exist_ok=True)
    output_path = charts_path / filename
    fig.savefig(output_path, dpi=CHART_DPI, bbox_inches="tight", facecolor="white")
    return output_path


def generate_all_charts(df: pd.DataFrame, charts_dir: str | Path = CHARTS_DIR) -> list[Path]:
    """Create all 10 charts, save them as PNG files and return the saved paths."""
    if df is None or df.empty:
        raise ValueError("No data available to plot.")

    saved_paths: list[Path] = []
    for filename, _description, plot_function in CHART_SPECS:
        fig = plot_function(df)
        saved_paths.append(save_chart(fig, filename, charts_dir))
        plt.close(fig)  # free memory
    return saved_paths


def main() -> None:
    """Load the data and save all 10 charts into ``outputs/charts/``."""
    plt.switch_backend("Agg")  # no display window needed when only saving files

    df = prepare_data()
    print(f"Generating charts for {len(df)} students ...")
    saved_paths = generate_all_charts(df)

    print(f"\nSaved {len(saved_paths)} charts to: {CHARTS_DIR}\n")
    descriptions = {filename: description for filename, description, _ in CHART_SPECS}
    for path in saved_paths:
        size_kb = path.stat().st_size / 1024
        print(f"  [OK] {path.name:<45} {descriptions[path.name]:<40} ({size_kb:.0f} KB)")


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, ValueError) as error:
        print(f"ERROR: {error}")
        sys.exit(1)
