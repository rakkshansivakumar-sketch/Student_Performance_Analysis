# 🎓 Student Performance Analysis Using Python

A beginner-friendly **data analytics project** that analyses student examination results and explores how **gender, parental level of education, lunch type and test preparation course** are related to **mathematics, reading and writing** scores.

The project includes a reusable Python pipeline (`src/`), a step-by-step Jupyter notebook, **10 saved charts**, and an **interactive Streamlit dashboard**.

---

## 📌 Project Introduction

The dataset contains the exam scores of **1,000 students** in three subjects — Mathematics, Reading and Writing — along with background information about each student.

Using **Pandas** for data preparation, **Matplotlib and Seaborn** for charts, and **Streamlit** for an interactive dashboard, this project answers questions such as:

- Which subject has the highest and lowest average score?
- How do female and male students compare across the three subjects?
- Do students with standard lunch score differently from students with free/reduced lunch?
- How is parental education related to average scores?
- Are students who completed the test preparation course scoring higher?
- Which students are the top performers?

Every number in the charts, tables, notebook and this README is **calculated from the dataset at run time** — nothing is hardcoded.

---

## ❓ Problem Statement

Exam performance is influenced by many factors. Schools and educators want to understand **which student groups tend to score lower or higher**, so that support can be targeted where it is needed.

This project analyses the *Students Performance in Exams* dataset to find patterns in exam scores across gender, parental education, lunch type and test preparation course, and to present these patterns clearly through statistics, charts and an interactive dashboard.

> ⚠️ The dataset is **observational**. The analysis identifies **associations, not causes**. For example, a score difference between students who completed the test preparation course and those who did not does **not** prove that the course caused the difference.

---

## 🎯 Objectives

1. Load the CSV dataset and inspect its structure (rows, columns, data types).
2. Check for missing values, duplicates and inconsistent data, and clean the data with a documented, repeatable pipeline.
3. Create derived features: `total_score`, `average_score` and `result` (Pass/Fail), and calculate pass percentages per subject and overall.
4. Perform exploratory data analysis (EDA) for overall, subject-wise, gender-wise, lunch-type, parental-education and test-preparation comparisons, plus the top 10 students and subject correlations.
5. Create and save **10 charts** (histograms, bar charts, heatmap) using Matplotlib and Seaborn.
6. Build an **interactive Streamlit dashboard** with KPI cards, filters, charts and a Top 10 table.
7. Draw careful, data-based conclusions without claiming causation.

---

## 📂 Dataset Details

| | |
|---|---|
| **Name** | Students Performance in Exams |
| **Source** | Kaggle — <https://www.kaggle.com/datasets/spscientist/students-performance-in-exams> |
| **File used** | `data/StudentsPerformance.csv` |
| **Rows × Columns** | 1,000 × 8 |
| **Missing values** | 0 |
| **Duplicate rows** | 0 |

### Columns

| Original column | Description | Values / Range |
|---|---|---|
| `gender` | Student's gender | `female`, `male` |
| `race/ethnicity` | Anonymised student group | `group A` … `group E` |
| `parental level of education` | Highest education level of the student's parents | `some high school`, `high school`, `some college`, `associate's degree`, `bachelor's degree`, `master's degree` |
| `lunch` | Type of lunch the student receives | `standard`, `free/reduced` |
| `test preparation course` | Whether the student completed the test preparation course | `none`, `completed` |
| `math score` | Mathematics exam score | 0–100 |
| `reading score` | Reading exam score | 0–100 |
| `writing score` | Writing exam score | 0–100 |

### Derived features (created in `src/data_cleaning.py`)

| Feature | Formula |
|---|---|
| `student_id` | 1-based row number in the original CSV |
| `total_score` | `math_score + reading_score + writing_score` (max 300) |
| `average_score` | `total_score / 3` (rounded to 2 decimals) |
| `result` | `Pass` if `average_score >= 40`, otherwise `Fail` |

**Pass mark used in this project: 40** (for the average score and for each subject individually). This is a project definition for analysis, not an official grading standard of the dataset.

Column names are standardised to `snake_case` inside the code (e.g. `math score` → `math_score`, `race/ethnicity` → `race_ethnicity`).

---

## 🛠️ Technologies Used

| Technology | Version tested | Purpose |
|---|---|---|
| Python | 3.11.9 | Programming language (project targets Python 3.10+) |
| Pandas | 3.1.2 | Data loading, cleaning, grouping and summarising |
| NumPy | 2.4.6 | Numerical operations |
| Matplotlib | 3.11.2 | Base plotting library (also used through Pandas/Seaborn) |
| Seaborn | 0.13.2 | Statistical charts (histograms, grouped bars, heatmap) |
| Streamlit | 1.69.0 | Interactive dashboard |
| Jupyter Notebook / ipykernel | 7.7.0 / 7.4.0 | Running `notebooks/analysis.ipynb` |

> The versions pinned in `requirements.txt` were tested together on Python 3.11.9. If you use Python 3.10, install the latest versions of these libraries that support your Python version.

---

## 📁 Project Folder Structure

```
Student_Performance_Analysis/
│
├── data/
│   └── StudentsPerformance.csv     # Kaggle dataset (1,000 students)
│
├── notebooks/
│   └── analysis.ipynb              # Step-by-step analysis walkthrough (with outputs)
│
├── outputs/
│   └── charts/                     # 10 charts saved as PNG files
│       ├── 01_math_score_histogram.png
│       ├── 02_reading_score_histogram.png
│       ├── 03_writing_score_histogram.png
│       ├── 04_gender_score_comparison.png
│       ├── 05_lunch_type_performance.png
│       ├── 06_test_preparation_comparison.png
│       ├── 07_parental_education_vs_average_score.png
│       ├── 08_subject_correlation_heatmap.png
│       ├── 09_top_10_students.png
│       └── 10_pass_fail_distribution.png
│
├── src/
│   ├── __init__.py
│   ├── data_cleaning.py            # Steps 1–3: load, clean, feature engineering
│   ├── analysis.py                 # Step 4: EDA summaries
│   └── visualization.py            # Step 5: 10 charts
│
├── .venv/                          # Virtual environment (created during setup, not part of the source)
├── app.py                          # Step 6: Streamlit dashboard
├── requirements.txt                # Required libraries
└── README.md                       # This file
```

---

## ⚙️ Installation Instructions

### Prerequisites

- **Python 3.11+** installed (tested with 3.11.9)
- **VS Code** (recommended) with the **Python** extension
- The dataset file `data/StudentsPerformance.csv` (already included in this project)

### Step 1 — Open the project folder in VS Code

Open **File → Open Folder…** and select `Student_Performance_Analysis`, then open the integrated terminal (**Terminal → New Terminal**, or `` Ctrl+` ``).

### Step 2 — Create a virtual environment

```powershell
python -m venv .venv
```

### Step 3 — Activate the virtual environment

**Windows PowerShell:**

```powershell
.\.venv\Scripts\Activate.ps1
```

**Windows Command Prompt (CMD):**

```bat
.venv\Scripts\activate.bat
```

**macOS / Linux:**

```bash
source .venv/bin/activate
```

You should now see `(.venv)` at the start of the terminal prompt.

> **If PowerShell blocks the activation script** with an "execution policy" error, run this once in the same terminal and then activate again:
>
> ```powershell
> Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
> ```

### Step 4 — Install the dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Step 5 — Dataset setup

The CSV is already placed at `data/StudentsPerformance.csv`. If you ever need to replace it:

1. Go to the Kaggle page: <https://www.kaggle.com/datasets/spscientist/students-performance-in-exams>
2. Download `StudentsPerformance.csv` (sign-in required on Kaggle).
3. Save it into the `data/` folder with the **same file name**: `data/StudentsPerformance.csv`.

The original Kaggle column names (`math score`, `race/ethnicity`, `parental level of education`, …) work as-is — the code renames them automatically.

---

## ▶️ How to Execute the Project

Make sure the virtual environment is activated (Step 3) and the terminal is in the project folder.

### 1. Data loading, cleaning and feature engineering

```powershell
python src\data_cleaning.py
```

Prints the first five records, dataset shape, columns, data types, missing values, duplicates, verification checks and the new features.

### 2. Exploratory data analysis

```powershell
python src\analysis.py
```

Prints all EDA results: overall averages, highest/lowest scores, subject-wise, gender-wise, lunch-type, parental-education and test-preparation summaries, pass percentages, top 10 students, correlation matrix and pass/fail distribution.

### 3. Generate the 10 charts

```powershell
python src\visualization.py
```

Creates/overwrites all charts inside `outputs\charts\`.

### 4. Open the notebook (optional)

```powershell
code notebooks\analysis.ipynb
```

In VS Code, click **Select Kernel** (top right) → **Python Environments** → choose `.venv`, then click **Run All**. The notebook is already executed and saved with all outputs, so you can also read it directly.

### 5. Launch the Streamlit dashboard

```powershell
streamlit run app.py
```

Streamlit opens the dashboard in your browser (usually <http://localhost:8501>). To stop the server, press `Ctrl + C` in the terminal.

> **First run only:** Streamlit may ask for an email address in the terminal ("Welcome to Streamlit!"). Just press **Enter** to skip it.
>
> **Port already in use?** Run `streamlit run app.py --server.port 8502`.
>
> **Dashboard not finding the modules?** Always start it from the project folder (`Student_Performance_Analysis`) using `streamlit run app.py`.

---

## 🖥️ Dashboard Features (`app.py`)

| Section | Content |
|---|---|
| **Sidebar filters** | Gender, lunch type and test preparation course (multi-select; every chart, KPI and table updates instantly) |
| **Download** | Button to download the currently shown students as a CSV file |
| **KPI cards** | Total students · Overall average score · Math average · Reading average · Writing average · Pass percentage |
| **Tab 1 — 📊 Subject Performance** | Math, Reading and Writing histograms; correlation heatmap; Pass vs Fail chart; subject-wise summary table; per-subject pass rates including "all three subjects" |
| **Tab 2 — 👥 Student Performance Comparison** | Switch between Gender, Lunch type, Test preparation course and Parental education; matching chart + summary table |
| **Tab 3 — 🏆 Top 10 Students** | Top 10 bar chart and Top 10 interactive table (rank, student ID, demographics, scores, total, average) |
| **Safety features** | Friendly error message if the CSV is missing; friendly warning if no students match the filters |

---

## 📊 Charts Created (`src/visualization.py`)

| # | Chart | File |
|---|---|---|
| 1 | Mathematics score histogram | `outputs/charts/01_math_score_histogram.png` |
| 2 | Reading score histogram | `outputs/charts/02_reading_score_histogram.png` |
| 3 | Writing score histogram | `outputs/charts/03_writing_score_histogram.png` |
| 4 | Gender-wise score comparison | `outputs/charts/04_gender_score_comparison.png` |
| 5 | Lunch-type performance comparison | `outputs/charts/05_lunch_type_performance.png` |
| 6 | Test preparation comparison | `outputs/charts/06_test_preparation_comparison.png` |
| 7 | Parental education vs average score | `outputs/charts/07_parental_education_vs_average_score.png` |
| 8 | Subject correlation heatmap | `outputs/charts/08_subject_correlation_heatmap.png` |
| 9 | Top 10 students bar chart | `outputs/charts/09_top_10_students.png` |
| 10 | Pass vs fail distribution | `outputs/charts/10_pass_fail_distribution.png` |

---

## 📸 Screenshots

### Saved analysis charts

**1. Mathematics score histogram** — scores cluster between 50 and 90; the mean (66.09) is well above the pass mark (40).

![Mathematics score histogram](outputs/charts/01_math_score_histogram.png)

**2. Reading score histogram** — the highest-scoring subject on average (mean 69.17).

![Reading score histogram](outputs/charts/02_reading_score_histogram.png)

**3. Writing score histogram** — mean 68.05, slightly below Reading.

![Writing score histogram](outputs/charts/03_writing_score_histogram.png)

**4. Gender-wise score comparison** — female students lead in Reading and Writing; male students lead in Mathematics.

![Gender-wise score comparison](outputs/charts/04_gender_score_comparison.png)

**5. Lunch-type performance comparison** — standard lunch is higher in every subject.

![Lunch-type performance comparison](outputs/charts/05_lunch_type_performance.png)

**6. Test preparation comparison** — students who completed the course score higher in every subject.

![Test preparation comparison](outputs/charts/06_test_preparation_comparison.png)

**7. Parental education vs average score** — averages generally rise with parental education (n = number of students in each group).

![Parental education vs average score](outputs/charts/07_parental_education_vs_average_score.png)

**8. Subject correlation heatmap** — Reading–Writing 0.955; Math–Reading 0.818; Math–Writing 0.803.

![Subject correlation heatmap](outputs/charts/08_subject_correlation_heatmap.png)

**9. Top 10 students by total score** — three students share a perfect 300.

![Top 10 students](outputs/charts/09_top_10_students.png)

**10. Pass vs fail distribution** — 970 Pass (97.0%) vs 30 Fail (3.0%).

![Pass vs fail distribution](outputs/charts/10_pass_fail_distribution.png)

### Dashboard screenshots

The dashboard runs locally via `streamlit run app.py`. To add your own screenshots:

1. Launch the dashboard and open <http://localhost:8501> in your browser.
2. Take a screenshot of the **default view**, a **filtered view** (for example, choose only "Female" + "Standard"), and the **Top 10 Students** tab.
3. Save them as `outputs/dashboard_overview.png`, `outputs/dashboard_filtered.png` and `outputs/dashboard_top10.png`.
4. Display them here, for example:

```markdown
![Dashboard overview](outputs/dashboard_overview.png)
![Dashboard with filters](outputs/dashboard_filtered.png)
![Dashboard Top 10 tab](outputs/dashboard_top10.png)
```

---

## 🔍 Key Findings

All numbers below were produced by running the analysis on `data/StudentsPerformance.csv` (1,000 students).

### Overall and subject-wise performance

- **Overall average score:** **67.77** (mean of each student's average score).
- **Subject averages:** Reading **69.17**, Writing **68.05**, Mathematics **66.09** → Reading is the strongest subject on average, Mathematics the weakest.
- **Score ranges:** Math 0–100, Reading 17–100, Writing 10–100.
- **Pass percentages (score ≥ 40 per subject):** Math **96.00%**, Reading **97.40%**, Writing **96.80%**.
- **94.90%** of students passed **all three subjects individually**; **97.00%** passed overall (970 Pass, 30 Fail).

### Gender

| Group | Students | Math | Reading | Writing | Overall average | Pass % |
|---|---|---|---|---|---|---|
| Female | 518 | 63.63 | 72.61 | 72.47 | 69.57 | 96.91 |
| Male | 482 | 68.73 | 65.47 | 63.31 | 65.84 | 97.10 |

- Female students average **+7.14 higher in Reading** and **+9.16 higher in Writing**.
- Male students average **+5.10 higher in Mathematics**.
- Overall pass percentages are almost identical.

### Lunch type

| Group | Students | Math | Reading | Writing | Overall average | Pass % |
|---|---|---|---|---|---|---|
| Free/Reduced | 355 | 58.92 | 64.65 | 63.02 | 62.20 | 93.24 |
| Standard | 645 | 70.03 | 71.65 | 70.82 | 70.84 | 99.07 |

- Standard-lunch students average **8.64 points higher overall**, with the largest gap in Mathematics (+11.11).

### Parental level of education

| Parental education | Students | Math | Reading | Writing | Overall average | Pass % |
|---|---|---|---|---|---|---|
| Some High School | 179 | 63.50 | 66.94 | 64.89 | 65.11 | 94.41 |
| High School | 196 | 62.14 | 64.70 | 62.45 | 63.10 | 94.90 |
| Some College | 226 | 67.13 | 69.46 | 68.84 | 68.48 | 97.35 |
| Associate's Degree | 222 | 67.88 | 70.93 | 69.90 | 69.57 | 99.10 |
| Bachelor's Degree | 118 | 69.39 | 73.00 | 73.38 | 71.92 | 98.31 |
| Master's Degree | 59 | 69.75 | 75.37 | 75.68 | 73.60 | 100.00 |

- Average scores are **generally higher at higher levels of parental education** (63.10 at High School → 73.60 at Master's Degree), but the pattern is **not perfectly linear**: "Some High School" (65.11) is slightly above "High School" (63.10), and group sizes differ a lot (Master's: only 59 students).

### Test preparation course

| Group | Students | Math | Reading | Writing | Overall average | Pass % |
|---|---|---|---|---|---|---|
| None | 642 | 64.08 | 66.53 | 64.50 | 65.04 | 95.79 |
| Completed | 358 | 69.70 | 73.89 | 74.42 | 72.67 | 99.16 |

- Students who completed the course average **7.63 points higher overall**: Writing +9.92, Reading +7.36, Math +5.62.

### Subject correlations (Pearson)

| Pair | Correlation |
|---|---|
| Reading – Writing | **0.955** |
| Math – Reading | **0.818** |
| Math – Writing | **0.803** |

- All subject pairs are strongly positively correlated: students who do well in one subject tend to do well in the others.

### Top 10 students

- **3 students scored a perfect 300/300**: student IDs **459, 917 and 963**.
- The 10th-ranked student scored **293**; every student in the top 10 averages **97.67 or higher**.
- Top-10 composition: 7 female / 3 male; 9 standard lunch / 1 free-reduced; 7 completed test preparation / 3 did not.

---

## 🧠 Conclusion

The analysis shows clear **patterns** in this dataset:

1. **Reading and Writing averages are higher than Mathematics**, and Mathematics has both the lowest average (66.09) and the lowest pass rate (96.00%).
2. **Performance differences exist across groups.** Female students tend to score higher in Reading and Writing, while male students tend to score higher in Math. Students with standard lunch, students with more educated parents, and students who completed the test preparation course have higher average scores in this dataset.
3. **The three subjects move closely together** — especially Reading and Writing (correlation 0.955) — suggesting a generally consistent academic performance across subjects.
4. **These are associations, not causal effects.** The data is observational: students were not randomly assigned to lunch types, parental education levels or test preparation courses. Factors such as motivation, school resources, study time and family income are not in the dataset but may influence both group membership and scores. Group sizes are also unequal, and the dataset covers only 1,000 students.
5. **Therefore:** the results are useful for **identifying groups that may need extra support** (for example, students with free/reduced lunch or lower parental education, whose averages are lower here), but they cannot prove that changing any one factor would change a student's score. Any real intervention should be tested properly.

---

## 📌 Limitations and Future Scope

**Limitations**

- Observational data → associations only, no causation.
- Unequal group sizes; small groups (e.g. 59 Master's-degree students) give less stable averages.
- Important factors are missing (study time, attendance, school type, income, motivation).
- The pass mark of 40 is a project definition, not an official grading standard.

**Possible improvements**

- Add statistical tests / regression to examine several factors together.
- Build a simple Pass/Fail prediction model with a train/test split.
- Add more dashboard filters (race/ethnicity, parental education) and export options.
- Deploy the Streamlit dashboard online (e.g. Streamlit Community Cloud).

---

## 🧰 Troubleshooting

| Problem | Solution |
|---|---|
| `python` is not recognised | Install Python 3.11+ and enable **"Add Python to PATH"** during installation, then reopen the terminal. |
| PowerShell cannot run `Activate.ps1` | Run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` in the same terminal, then activate again. |
| `streamlit` is not recognised | Activate the virtual environment first, or run `python -m streamlit run app.py`. |
| Streamlit asks for an email | Press **Enter** to skip (first run only). |
| Port 8501 is already in use | `streamlit run app.py --server.port 8502`. |
| Notebook cannot import `src` or shows "No module named 'pandas'" | Select the `.venv` kernel in VS Code: **Select Kernel → Python Environments → .venv**. |
| `Dataset not found` error | Make sure the file is at `data/StudentsPerformance.csv` (exact name, inside `data/`). |
| Charts folder is empty | Run `python src\visualization.py` — the folder is created automatically. |

---

## 📄 Requirements

All required libraries are listed in [`requirements.txt`](requirements.txt):

```
pandas==3.1.2
numpy==2.4.6
matplotlib==3.11.2
seaborn==0.13.2
streamlit==1.69.0
notebook==7.7.0
ipykernel==7.4.0
nbformat==5.11.1
nbclient==0.11.0
```

---

## 🙏 Acknowledgements

- Dataset: **Students Performance in Exams** from [Kaggle](https://www.kaggle.com/datasets/spscientist/students-performance-in-exams).
- Built for learning data analytics with Python, Pandas, Matplotlib, Seaborn and Streamlit.
