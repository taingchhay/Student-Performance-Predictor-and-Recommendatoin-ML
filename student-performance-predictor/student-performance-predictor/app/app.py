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
from src.features.common import VALUE_WORDS, typical_values  # noqa: E402
from src.predict import PredictionModelError, load_models, predict_student  # noqa: E402

SUBJECTS = {"Portuguese": "portuguese", "Math": "math"}
SCHOOLS = {"GP (Gabriel Pereira)": "GP", "MS (Mousinho da Silveira)": "MS"}
YES_NO = {"No": "no", "Yes": "yes"}

# Plain words shown on the form. Display only: the values sent to the model
# stay the same (e.g. study time is still 1-4).
TERM_WORDS = {
    "Early in term (no G1, G2)": "Start of term (no grades yet)",
    "Mid-term (with G1, G2)": "Mid-term (I have the 1st and 2nd period grades)",
}
GOOUT_WORDS = {1: "1 · very low", 2: "2 · low", 3: "3 · medium", 4: "4 · high", 5: "5 · very high"}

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
    mid_term = (
        st.radio(
            "When are you checking?",
            ["Early in term (no G1, G2)", "Mid-term (with G1, G2)"],
            format_func=TERM_WORDS.get,
            horizontal=True,
            help=(
                "Early in term uses only background information. "
                "Mid-term also uses the first two grades."
            ),
        )
        == "Mid-term (with G1, G2)"
    )

    with st.container(border=True):
        st.markdown("**About the student**")
        c1, c2, c3 = st.columns(3)
        subject = c1.selectbox("Subject", list(SUBJECTS))
        school = c2.selectbox("School", list(SCHOOLS))
        age = c3.number_input("Age", min_value=15, max_value=22, value=17)

    with st.container(border=True):
        st.markdown("**School record and habits**")
        c1, c2 = st.columns(2)
        with c1:
            failures = st.number_input(
                "Past class failures", min_value=0, max_value=3, value=0
            )
            studytime = st.select_slider(
                "Weekly study time",
                options=[1, 2, 3, 4],
                value=2,
                format_func=VALUE_WORDS["studytime"].get,
            )
        with c2:
            absences = st.number_input(
                "Absences this year", min_value=0, max_value=93, value=4
            )
            goout = st.select_slider(
                "Goes out with friends",
                options=[1, 2, 3, 4, 5],
                value=3,
                format_func=GOOUT_WORDS.get,
            )

    with st.container(border=True):
        st.markdown("**Family and support**")
        c1, c2 = st.columns(2)
        with c1:
            medu = st.select_slider(
                "Mother's education",
                options=[0, 1, 2, 3, 4],
                value=2,
                format_func=VALUE_WORDS["Medu"].get,
            )
            fedu = st.select_slider(
                "Father's education",
                options=[0, 1, 2, 3, 4],
                value=2,
                format_func=VALUE_WORDS["Fedu"].get,
            )
        with c2:
            higher = yes_no("Plans to go to university")
            internet = yes_no("Internet at home")
            paid = yes_no("Takes paid extra classes")
            schoolsup = yes_no("Gets extra school support")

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
        with st.container(border=True):
            st.markdown("**Grades so far (0-20)**")
            g1, g2 = st.columns(2)
            details["G1"] = g1.slider("1st period grade (G1)", 0, 20, 11)
            details["G2"] = g2.slider("2nd period grade (G2)", 0, 20, 11)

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
    show_smart_boxes(details, passfail_model, reference, typical)


def main():
    st.title("Check one student")
    st.caption(
        "A prediction is a signal for the teacher, never a decision about a student."
    )
    st.write(
        "Fill in what you know about the student and press **Predict**. "
        "Questions not on this form use a typical student's answer."
    )

    details, mid_term = check_student_form()

    if st.button("Predict", type="primary", width="stretch"):
        try:
            result = predict_student(details, with_grades=mid_term)
        except FileNotFoundError:
            st.error(MODELS_UNAVAILABLE)
        except PredictionModelError:
            st.error(MODEL_ERROR)
        else:
            st.subheader("Result")
            result_cards(result)
            smart_boxes(details, mid_term)


# Sidebar navigation with clear page names (W1 structure: the same two pages)
navigation = st.navigation(
    [
        st.Page(main, title="Check one student", icon="🎓", default=True),
        st.Page("pages/class_overview.py", title="Class overview", icon="📋"),
    ]
)
st.sidebar.caption("Student Performance Predictor · early warning for teachers")
navigation.run()
