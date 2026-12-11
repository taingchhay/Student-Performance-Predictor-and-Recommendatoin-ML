"""Page 1 · Check one student (W3 form, W4 result cards).

Run with:  streamlit run app/app.py

The screen only asks the questions a teacher can answer quickly. Everything else
is filled with typical values inside src/predict.py, so the models still get all
the columns they were trained on.
"""

import sys
from pathlib import Path

import streamlit as st

# Streamlit runs this file directly, so make `import src...` work.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.predict import predict_student  # noqa: E402

SUBJECTS = {"Portuguese": "portuguese", "Math": "math"}
SCHOOLS = {"GP (Gabriel Pereira)": "GP", "MS (Mousinho da Silveira)": "MS"}
YES_NO = {"No": "no", "Yes": "yes"}


def yes_no(label, help_text=None):
    """Checkbox that becomes the 'yes' / 'no' text the dataset uses."""
    return YES_NO["Yes" if st.checkbox(label, help=help_text) else "No"]


def check_student_form():
    """W3: the form. Returns the details dict and whether mid-term models are used."""
    st.subheader("Student details")

    mid_term = (
        st.radio(
            "When in the term?",
            ["Early in term (no G1, G2)", "Mid-term (with G1, G2)"],
            horizontal=True,
            help=(
                "Early in term uses only background information. "
                "Mid-term also uses the first two grades."
            ),
        )
        == "Mid-term (with G1, G2)"
    )
    subject = st.selectbox("Subject", list(SUBJECTS))

    c1, c2, c3 = st.columns(3)
    with c1:
        school = st.selectbox("School", list(SCHOOLS))
        age = st.number_input("Age", min_value=15, max_value=22, value=17)
        studytime = st.select_slider(
            "Weekly study time",
            options=[1, 2, 3, 4],
            value=2,
            help="1 = <2 h, 2 = 2-5 h, 3 = 5-10 h, 4 = >10 h",
        )
        failures = st.number_input(
            "Past class failures", min_value=0, max_value=4, value=0
        )
    with c2:
        absences = st.number_input(
            "Absences this year", min_value=0, max_value=93, value=4
        )
        goout = st.select_slider(
            "Goes out with friends",
            options=[1, 2, 3, 4, 5],
            value=3,
            help="1 = very low, 5 = very high",
        )
        medu = st.select_slider(
            "Mother's education", options=[0, 1, 2, 3, 4], value=2
        )
        fedu = st.select_slider(
            "Father's education", options=[0, 1, 2, 3, 4], value=2
        )
    with c3:
        higher = yes_no("Plans to go to university (higher)")
        internet = yes_no("Internet at home")
        paid = yes_no("Takes paid classes (paid)")
        schoolsup = yes_no("Extra school support (schoolsup)")

    details = {
        "school": SCHOOLS[school],
        "subject": SUBJECTS[subject],
        "age": age,
        "studytime": studytime,
        "failures": failures,
        "absences": absences,
        "goout": goout,
        "Medu": medu,
        "Fedu": fedu,
        "higher": higher,
        "internet": internet,
        "paid": paid,
        "schoolsup": schoolsup,
    }

    if mid_term:
        g1, g2 = st.columns(2)
        details["G1"] = g1.slider("G1 (first grade)", 0, 20, 11)
        details["G2"] = g2.slider("G2 (second grade)", 0, 20, 11)

    return details, mid_term


def result_cards(result):
    """W4: three metric cards plus the at-risk warning."""
    c1, c2, c3 = st.columns(3)
    c1.metric("Predicted final grade", f"{result['grade']} / 20")
    c2.metric("Result", "Fail" if result["fail"] else "Pass")
    c3.metric("Chance of failing", f"{result['p_fail']:.0%}")

    if result["p_fail"] >= 0.5:
        st.warning("At risk: talk with this student this week.")


def main():
    st.title("Student Performance Predictor")
    st.caption(
        "A prediction is a signal for the teacher, never a decision about a student."
    )

    details, mid_term = check_student_form()

    if st.button("Predict", type="primary"):
        try:
            result = predict_student(details, with_grades=mid_term)
        except FileNotFoundError as exc:
            st.error(str(exc))
            st.stop()
        result_cards(result)


main()
