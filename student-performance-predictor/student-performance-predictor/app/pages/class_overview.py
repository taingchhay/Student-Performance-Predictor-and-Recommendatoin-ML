"""Page 2 · Class overview (W2).

A teacher uploads a class list and sees who needs help first.
W5 (Sophal): uploaded classes are ranked with the saved models (T19 rank_class).
Until the models are trained (Parts 3-4), the page shows example numbers.

Run the whole app with:  streamlit run app/app.py
"""

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

# Streamlit runs this file directly, so make `import src...` work (two folders up).
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
# ...and `import components...` (the app folder; not `app.components`, because
# app/app.py has the same name as the folder)
APP_DIR = ROOT / "app"
if str(APP_DIR) not in sys.path:
    sys.path.insert(1, str(APP_DIR))

from components.smart_boxes import ranking_table  # noqa: E402
from src.config import EARLY_GRADES, feature_columns, model_paths  # noqa: E402
from src.data.split import load_processed  # noqa: E402
from src.features.common import typical_values  # noqa: E402
from src.features.ranking import rank_class  # noqa: E402
from src.predict import load_models  # noqa: E402

st.set_page_config(page_title="Class overview", layout="wide")

AT_RISK = 0.5  # chance of failing that counts as "at risk" (same rule as T19)

# Help text for teachers filling in the class list (display only)
HOW_TO_FILL = """
**Needed:** `subject` — write `math` or `portuguese`.
**Recommended:** `name` (or `id`), so you know who is who. Without it, students are shown as "Row 1", "Row 2", …

**Useful columns** (all others are optional; a missing answer uses a typical student's answer):

| Column | What to write |
|---|---|
| `failures` | Past class failures, 0-3 |
| `absences` | Number of absences |
| `studytime` | Weekly study time: 1 = less than 2 h, 2 = 2-5 h, 3 = 5-10 h, 4 = more than 10 h |
| `goout` | Going out with friends: 1 (very low) to 5 (very high) |
| `higher` | Plans to go to university: `yes` or `no` |
| `G1`, `G2` | 1st and 2nd period grades, 0-20 (mid-term only: then the more accurate models are used) |

The template has every column the model can use; delete the ones you don't know.
Columns can be separated by `;` or `,`.
"""


def risk_label(p_fail):
    """T19 labels: high >= 50%, medium 25-50%, low < 25%."""
    if p_fail >= 0.5:
        return "high"
    if p_fail >= 0.25:
        return "medium"
    return "low"


@st.cache_data
def template_csv():
    """A fill-in CSV with the model input columns (no answers, no ids)."""
    df = load_processed()
    columns = [c for c in df.columns if c not in feature_columns(with_grades=False)]
    return df[columns].head(2).to_csv(index=False).encode("utf-8")


def read_upload(uploaded):
    """Read an uploaded CSV, accepting both ';' (dataset style) and ',' separators."""
    df = pd.read_csv(uploaded, sep=None, engine="python")
    if "subject" not in df.columns:
        raise ValueError("The CSV needs a 'subject' column (portuguese or math).")
    return df


def example_students():
    """Six made-up students so the screen is usable before W5 connects the models."""
    rows = [
        ("S01", "math", 12, 2, 7.8, 0.82),
        ("S02", "math", 4, 1, 9.4, 0.61),
        ("S03", "portuguese", 6, 0, 12.1, 0.27),
        ("S04", "math", 2, 0, 11.6, 0.41),
        ("S05", "portuguese", 0, 0, 15.2, 0.08),
        ("S06", "portuguese", 1, 0, 14.0, 0.09),
    ]
    df = pd.DataFrame(
        rows,
        columns=["student", "subject", "absences", "failures", "grade", "p_fail"],
    )
    df["risk"] = df["p_fail"].map(risk_label)
    return df.sort_values("p_fail", ascending=False, ignore_index=True)


def models_ready(with_grades=False):
    """True when both saved models for this version exist (Parts 3-4)."""
    return all(path.exists() for path in model_paths(with_grades))


def uses_grades(students):
    """Use the mid-term models when the CSV has G1 and G2 and those models exist."""
    return set(EARLY_GRADES) <= set(students.columns) and models_ready(True)


@st.cache_data
def typical_answers():
    """Typical answer per column, used for answers the CSV does not have."""
    return typical_values(load_processed())


def rank_students(students):
    """Turn a class table into a ranked table with grade, chance of failing and risk.

    No upload: example rows. Upload but no saved models yet: the rows unchanged.
    Upload with saved models (W5): rank_class (T19), highest risk first.
    """
    if students is None:
        return example_students()
    with_grades = uses_grades(students)
    if not models_ready(with_grades):
        return students.reset_index(drop=True)
    grade_model, passfail_model = load_models(with_grades)
    return rank_class(students, passfail_model, typical_answers(), grade_model)


def summary_cards(table):
    """Three cards: number of students, number at risk (high), number at medium risk."""
    c1, c2, c3 = st.columns(3)
    c1.metric("Students", len(table))

    if "p_fail" in table.columns:
        at_risk = int((table["p_fail"] >= AT_RISK).sum())
        share = f"{at_risk / len(table):.0%} of the class" if len(table) else None
        c2.metric(
            "At risk", at_risk, delta=share, delta_color="off",
            help="Chance of failing 50% or more. Talk with these students first.",
        )
        medium = int((table["risk"] == "medium").sum()) if "risk" in table.columns else 0
        c3.metric("Medium risk", medium, help="Chance of failing 25-50%. Keep an eye on them.")
    else:
        c2.metric("At risk", "—", help="Shown once the models can score the class.")
        c3.metric("Medium risk", "—", help="Shown once the models can score the class.")


def main():
    st.title("Class overview")
    st.caption(
        "Upload a class list to see who needs help first. "
        "A prediction is a signal for the teacher, never a decision about a student."
    )

    upload_col, template_col = st.columns([3, 1])
    with upload_col:
        uploaded = st.file_uploader("Class list (CSV)", type="csv")
    with template_col:
        st.write("")
        st.download_button(
            "Download template",
            data=template_csv(),
            file_name="class_template.csv",
            mime="text/csv",
            width="stretch",
        )
    with st.expander("How to fill in the class list"):
        st.markdown(HOW_TO_FILL)

    students = None
    if uploaded is not None:
        try:
            students = read_upload(uploaded)
        except (ValueError, pd.errors.ParserError) as exc:
            st.error(f"Could not read the CSV: {exc}")
            st.stop()

    table = rank_students(students)
    summary_cards(table)

    st.subheader("Ranked students")
    if students is None:
        st.info("These are example students. Upload your class list to see your own students.")
    elif "p_fail" not in table.columns:
        st.info(
            "Your CSV was read successfully. Predictions appear here once the "
            "models are trained (Parts 3-4); for now the uploaded rows are shown unchanged."
        )
        st.dataframe(table, width="stretch", hide_index=True)
        return
    else:
        version = "mid-term (with G1, G2)" if uses_grades(students) else "early in term"
        st.caption(
            f"Highest risk first, {version} models. 🔴 High = 50% or more, "
            "🟠 medium = 25-50%, 🟢 low = under 25%. "
            "Answers missing from the CSV use a typical student's answer."
        )

    ranking_table(table)


main()
