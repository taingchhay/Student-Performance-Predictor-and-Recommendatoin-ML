"""Streamlit AppTest coverage for the W3 form and W4 result cards.

AppTest.from_file re-executes app/app.py, so predict_student is stubbed on
src.predict (where app.py imports it from) rather than on app.app. The models
are not needed: the stub never touches joblib or the saved models.
"""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from src.predict import PredictionModelError

ROOT = Path(__file__).resolve().parents[1]


def start_app(monkeypatch, result=None, error=None):
    """Run the app with a stubbed src.predict.predict_student.

    result: dict the stub returns (defaults to a passing early-term prediction).
    error: exception instance the stub raises instead of returning.
    """
    calls = {}
    prediction = {"grade": 14.0, "fail": False, "p_fail": 0.2}
    if result is not None:
        prediction = result

    def stub_predict_student(details, with_grades=False):
        calls["details"] = dict(details)
        calls["with_grades"] = with_grades
        if error is not None:
            raise error
        return dict(prediction)

    monkeypatch.setattr("src.predict.predict_student", stub_predict_student)
    at = AppTest.from_file(str(ROOT / "app" / "app.py"), default_timeout=30)
    at.run()
    return at, calls


def click_predict(at):
    at.button[0].click().run()
    return at


def card_values(at):
    return {metric.label: metric.value for metric in at.metric}


def card_help(at):
    return {metric.label: metric.help for metric in at.metric}


def test_early_mode_predicts_without_grades(monkeypatch):
    at, calls = start_app(monkeypatch)
    at.radio[0].set_value("Early in term (no G1, G2)").run()
    click_predict(at)

    assert calls["with_grades"] is False
    assert "G1" not in calls["details"] and "G2" not in calls["details"]
    assert calls["details"]["subject"] == "portuguese"
    assert calls["details"]["school"] == "GP"


def test_midterm_mode_sends_g1_g2_and_flag(monkeypatch):
    at, calls = start_app(monkeypatch)
    at.radio[0].set_value("Mid-term (with G1, G2)").run()
    click_predict(at)

    assert calls["with_grades"] is True
    assert calls["details"]["G1"] == 11 and calls["details"]["G2"] == 11


def test_form_round_trip_sends_every_answer(monkeypatch):
    """Every widget reaches predict_student with the value the teacher set."""
    at, calls = start_app(monkeypatch)

    at.radio[0].set_value("Mid-term (with G1, G2)")
    at.selectbox[0].set_value("Math")
    at.selectbox[1].set_value("MS (Mousinho da Silveira)")
    at.number_input[0].set_value(19)  # age
    at.number_input[1].set_value(3)  # past class failures, the documented maximum
    at.number_input[2].set_value(17)  # absences
    at.select_slider[0].set_value(4)  # weekly study time
    at.select_slider[1].set_value(2)  # goes out with friends
    at.select_slider[2].set_value(4)  # mother's education
    at.select_slider[3].set_value(1)  # father's education
    at.checkbox[0].set_value(True)  # higher: yes
    at.checkbox[1].set_value(False)  # internet: no
    at.checkbox[2].set_value(True)  # paid: yes
    at.checkbox[3].set_value(False)  # schoolsup: no
    at.run()
    at.slider[0].set_value(7)  # G1
    at.slider[1].set_value(15)  # G2
    at.run()
    click_predict(at)

    assert calls["with_grades"] is True
    assert calls["details"] == {
        "school": "MS",
        "subject": "math",
        "age": 19,
        "studytime": 4,
        "failures": 3,
        "absences": 17,
        "goout": 2,
        "Medu": 4,
        "Fedu": 1,
        "higher": "yes",
        "internet": "no",
        "paid": "yes",
        "schoolsup": "no",
        "G1": 7,
        "G2": 15,
    }


def test_past_failures_stop_at_the_documented_maximum_of_three(monkeypatch):
    at, _ = start_app(monkeypatch)
    failures = at.number_input[1]
    assert failures.label == "Past class failures"
    assert failures.max == 3
    assert failures.min == 0


def test_result_cards_show_three_metrics(monkeypatch):
    at, _ = start_app(
        monkeypatch, result={"grade": 14.0, "fail": False, "p_fail": 0.2}
    )
    click_predict(at)

    values = card_values(at)
    assert values["Estimated final grade"] == "14.0 / 20"
    assert values["Predicted pass/fail"] == "Pass"
    assert values["Chance of failing"] == "20%"
    assert not at.warning


def test_grade_estimate_and_pass_fail_decision_are_labelled_apart(monkeypatch):
    result = {"grade": 13.2, "fail": False, "p_fail": 0.3}
    at, _ = start_app(monkeypatch, result=result)
    click_predict(at)

    help_text = card_help(at)
    assert set(help_text) == {
        "Estimated final grade",
        "Predicted pass/fail",
        "Chance of failing",
    }
    assert "grade model" in help_text["Estimated final grade"].lower()
    assert "pass/fail model" in help_text["Predicted pass/fail"].lower()
    assert "50%" in help_text["Predicted pass/fail"]
    assert "pass/fail model" in help_text["Chance of failing"].lower()


@pytest.mark.parametrize(
    ("result", "expected_verdict", "expected_warning"),
    [
        # The two models disagree in both directions; both cards stay honest.
        ({"grade": 14.5, "fail": True, "p_fail": 0.62}, "Fail", True),
        ({"grade": 6.5, "fail": False, "p_fail": 0.42}, "Pass", False),
    ],
)
def test_pass_fail_card_shows_the_classifier_verdict(
    monkeypatch, result, expected_verdict, expected_warning
):
    at, _ = start_app(monkeypatch, result=result)
    click_predict(at)

    values = card_values(at)
    assert values["Estimated final grade"] == f"{result['grade']} / 20"
    assert values["Predicted pass/fail"] == expected_verdict
    assert bool(at.warning) is expected_warning
    if expected_warning:
        assert "At risk" in at.warning[0].value


def test_at_risk_warning_at_boundary(monkeypatch):
    at, _ = start_app(
        monkeypatch, result={"grade": 7.5, "fail": True, "p_fail": 0.5}
    )
    click_predict(at)

    assert at.warning
    assert "At risk" in at.warning[0].value
    values = card_values(at)
    assert values["Predicted pass/fail"] == "Fail"
    assert values["Chance of failing"] == "50%"


def test_no_warning_just_below_boundary(monkeypatch):
    # 0.499 rounds to 50% when displayed, so the card must not read "50%".
    at, _ = start_app(
        monkeypatch, result={"grade": 10.1, "fail": False, "p_fail": 0.499}
    )
    click_predict(at)

    assert not at.warning
    assert card_values(at)["Chance of failing"] == "<50%"


def test_missing_model_files_show_a_path_free_error(monkeypatch):
    path = str(ROOT / "models" / "grade_early.joblib")
    at, _ = start_app(
        monkeypatch, error=FileNotFoundError(f"Missing model file(s): {path}")
    )
    click_predict(at)

    assert at.error
    message = at.error[0].value
    assert "unavailable" in message.lower()
    assert "missing" in message
    assert path not in message and "joblib" not in message and ".json" not in message
    assert not at.metric
    assert not at.warning


def test_prediction_model_error_is_explained_without_result_cards(monkeypatch):
    at, _ = start_app(
        monkeypatch,
        error=PredictionModelError(
            "Feature names seen at fit time ['school', 'age'] do not match the input"
        ),
    )
    click_predict(at)

    assert at.error
    message = at.error[0].value
    assert "could not score this student" in message.lower()
    assert "feature names" not in message.lower()
    assert "runtimeerror" not in message.lower()
    assert not at.metric
    assert not at.warning


def test_unexpected_errors_are_not_swallowed(monkeypatch):
    at, _ = start_app(monkeypatch, error=ValueError("a bug the app must not hide"))
    at.button[0].click().run()

    assert at.exception
    assert not at.metric
