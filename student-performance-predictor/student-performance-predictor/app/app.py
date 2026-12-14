"""Page 1 · Check one student (W3 form, W4 result cards, W6 smart boxes).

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
# ...and `import components...` (this folder; not `app.components`, because this
# file has the same name as the folder)
APP_DIR = ROOT / "app"
if str(APP_DIR) not in sys.path:
    sys.path.insert(1, str(APP_DIR))

from components.smart_boxes import show_smart_boxes  # noqa: E402
from src.data.split import load_processed  # noqa: E402
from src.features.common import typical_values  # noqa: E402
from src.predict import PredictionModelError, load_models, predict_student  # noqa: E402

SUBJECTS = {"Portuguese": "portuguese", "Math": "math"}
SCHOOLS = {"GP (Gabriel Pereira)": "GP", "MS (Mousinho da Silveira)": "MS"}
YES_NO = {"No": "no", "Yes": "yes"}

# Teacher-facing text. The raw errors mention model file paths and library
# internals, which are not useful (or safe to expose) on this screen.
MODELS_UNAVAILABLE = (
    "Predictions are unavailable right now: the model files or their prepared "
    "data are missing. Ask the project team to finish setting them up, then "
    "try again."
)
MODEL_ERROR = (
    "The saved model could not score this student. "
    "The model files may not match this app: ask the project team to retrain them."
)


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
            "Past class failures", min_value=0, max_value=3, value=0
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
    """W4: three metric cards plus the at-risk warning.

    The grade estimate and the pass/fail decision come from two different
    models, so each card says which model it comes from and they are allowed to
    disagree (e.g. a passing grade estimate with a "Fail" verdict).
    """
    c1, c2, c3 = st.columns(3)
    c1.metric(
        "Estimated final grade",
        f"{result['grade']} / 20",
        help=(
            "From the grade model: the final grade (G3) it expects, out of 20. "
            "An estimate only, and it can disagree with the pass/fail model."
        ),
    )
    c2.metric(
        "Predicted pass/fail",
        "Fail" if result["fail"] else "Pass",
        help=(
            "From the pass/fail model: it predicts 'Fail' when the chance of "
            "failing is 50% or more. This is a separate prediction from the "
            "grade estimate, and not a decision about the student."
        ),
    )
    p_fail = result["p_fail"]
    chance = f"{p_fail:.0%}"
    # 0.499 rounds to "50%", which would read as at-risk while p_fail < 0.5.
    if p_fail < 0.5 and chance == "50%":
        chance = "<50%"
    c3.metric(
        "Chance of failing",
        chance,
        help=(
            "From the pass/fail model: how likely it thinks this student is to "
            "fail. 50% or more gives the 'Fail' decision and the at-risk warning."
        ),
    )

    if p_fail >= 0.5:
        st.warning("At risk: talk with this student this week.")


@st.cache_data
def reference_data():
    """Processed data and the typical answer per column, read once (W6)."""
    reference = load_processed()
    return reference, typical_values(reference)


def smart_boxes(details, mid_term):
    """W6 (Sophal): main risk factors, recommendations, similar students who passed.

    Extra help under the result cards. Shown only when the saved pass/fail model
    can be loaded; otherwise the result cards (and their error message) stay alone.
    """
    try:
        _, passfail_model = load_models(mid_term)
    except (FileNotFoundError, PredictionModelError):
        return
    reference, typical = reference_data()
    st.divider()
    show_smart_boxes(details, passfail_model, reference, typical)


def main():
    st.title("Student Performance Predictor")
    st.caption(
        "A prediction is a signal for the teacher, never a decision about a student."
    )

    details, mid_term = check_student_form()

    if st.button("Predict", type="primary"):
        try:
            result = predict_student(details, with_grades=mid_term)
        except FileNotFoundError:
            st.error(MODELS_UNAVAILABLE)
        except PredictionModelError:
            st.error(MODEL_ERROR)
        else:
            result_cards(result)
            smart_boxes(details, mid_term)


main()
