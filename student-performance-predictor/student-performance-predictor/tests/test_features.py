"""Tests for the Part 5 smart features. Run from the project root: pytest tests/test_features.py

The data is the real processed table. TEMPORARY: the models are the practice
models. When the saved models exist, change the `setup` fixture to use load_models().
"""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

import pandas as pd
import pytest

from src.features.common import answer_text, make_rows, risk_label, typical_values
from src.features.explain import top_factors
from src.features.ranking import class_summary, rank_class
from src.features.recommend import what_if
from src.features.similar import describe, similar_passed

AT_RISK = {"subject": "math", "school": "MS", "studytime": 1, "failures": 2,
           "absences": 14, "higher": "no", "goout": 5, "Walc": 4}


@pytest.fixture(scope="module")
def setup():
    from src.data.split import load_processed
    from src.features.practice import practice_models
    reference = load_processed()
    grade_model, passfail_model = practice_models(False)
    return {"reference": reference, "typical": typical_values(reference),
            "grade_model": grade_model, "passfail_model": passfail_model}


# ---------- common ----------

def test_risk_labels_use_the_right_limits():
    assert list(risk_label([0.0, 0.249, 0.25, 0.499, 0.5, 1.0])) == \
        ["low", "low", "medium", "medium", "high", "high"]


def test_make_rows_fills_missing_and_bad_values(setup):
    typical = setup["typical"]
    rows = make_rows({"higher": " Yes ", "absences": "not a number"},
                     ["higher", "absences", "school"], typical)
    assert rows.iloc[0].tolist() == ["yes", typical["absences"], typical["school"]]


# ---------- T19 ranking ----------

def test_ranking_is_sorted_and_labelled(setup):
    students = setup["reference"].sample(40, random_state=1).drop(columns=["G3", "fail"])
    ranked = rank_class(students, setup["passfail_model"], setup["typical"], setup["grade_model"])
    assert len(ranked) == 40
    assert ranked["p_fail"].is_monotonic_decreasing
    assert list(ranked["risk"]) == list(risk_label(ranked["p_fail"]))
    assert ranked["grade"].between(0, 20).all()


def test_ranking_works_with_only_a_few_columns(setup):
    students = pd.DataFrame({"Name": ["Dara", "Bopha", "Vichea"],
                             "failures": [3, 0, 1], "absences": [25, 0, 6]})
    ranked = rank_class(students, setup["passfail_model"], setup["typical"], subject="math")
    assert set(ranked["student"]) == {"Dara", "Bopha", "Vichea"}
    # Who-is-who is kept: each name stays with its own answers
    dara = ranked[ranked["student"] == "Dara"].iloc[0]
    assert dara["failures"] == 3 and dara["absences"] == 25
    assert ranked.iloc[0]["student"] == "Dara"
    assert class_summary(ranked)["students"] == 3


def test_ranking_uses_row_numbers_without_a_name_column(setup):
    students = pd.DataFrame({"failures": [0, 3]})
    ranked = rank_class(students, setup["passfail_model"], setup["typical"])
    assert list(ranked["student"]) == ["Row 2", "Row 1"]


# ---------- T20 risk factors ----------

def test_risk_factors_show_the_students_own_answer(setup):
    factors = top_factors(AT_RISK, setup["passfail_model"], setup["reference"], setup["typical"])
    assert 1 <= len(factors) <= 4
    assert (factors["push"] > 0).all()
    assert factors["column"].is_unique          # one-hot columns are added back together
    answers = dict(zip(factors["column"], factors["answer"]))
    assert answers["higher"] == "Plans to go to university: no"
    assert answers["failures"] == "Past failed classes: 2"


def test_answer_text_uses_plain_words():
    assert answer_text("studytime", 1) == "Weekly study time: less than 2 hours"
    assert answer_text("Mjob", "at_home") == "Mother's job: at home"


# ---------- T21 what-if ----------

@pytest.mark.parametrize("student", [AT_RISK, {"subject": "portuguese", "studytime": 2, "absences": 4}])
def test_what_if_only_lowers_risk(setup, student):
    changes = what_if(student, setup["passfail_model"], setup["typical"])
    assert len(changes) <= 3
    assert (changes["risk_after"] < changes["risk_before"]).all()
    assert changes["risk_after"].is_monotonic_increasing


def test_what_if_suggests_nothing_for_a_student_with_good_habits(setup):
    good = {"studytime": 4, "absences": 0, "goout": 1, "Dalc": 1, "Walc": 1,
            "schoolsup": "yes", "paid": "yes", "activities": "yes", "higher": "yes"}
    assert what_if(good, setup["passfail_model"], setup["typical"]).empty


# ---------- T22 similar students ----------

@pytest.mark.parametrize("subject", ["math", "portuguese"])
def test_similar_students_all_passed_in_the_same_subject(setup, subject):
    student = {**AT_RISK, "subject": subject}
    neighbours = similar_passed(student, setup["reference"], setup["typical"])
    assert len(neighbours) == 5
    assert (neighbours["fail"] == 0).all()
    assert (neighbours["subject"] == subject).all()
    assert neighbours["distance"].is_monotonic_increasing


def test_describe_gives_up_to_three_sentences(setup):
    neighbours = similar_passed(AT_RISK, setup["reference"], setup["typical"])
    sentences = describe(neighbours, AT_RISK)
    assert 1 <= len(sentences) <= 3
    assert all(isinstance(s, str) and s for s in sentences)


# ---------- W5 class overview screen ----------

CLASS_CSV = "name;subject;failures;absences;higher\nDara;math;3;20;no\nBopha;portuguese;0;0;yes\n"


def _class_overview_page():
    """Load app/pages/class_overview.py as a module (Streamlit runs in bare mode)."""
    import importlib.util
    path = Path(__file__).resolve().parents[1] / "app" / "pages" / "class_overview.py"
    spec = importlib.util.spec_from_file_location("class_overview", path)
    page = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(page)
    return page


def test_class_overview_without_models_shows_the_upload_unchanged(tmp_path, monkeypatch):
    import io
    from src import config
    monkeypatch.setattr(config, "MODELS_DIR", tmp_path)   # an empty models folder
    page = _class_overview_page()
    table = page.rank_students(page.read_upload(io.StringIO(CLASS_CSV)))
    assert "p_fail" not in table.columns and len(table) == 2


def test_class_overview_ranks_an_upload_with_models(tmp_path, monkeypatch):
    import io
    import joblib
    from src import config
    from src.features.practice import practice_models
    monkeypatch.setattr(config, "MODELS_DIR", tmp_path)   # never touch the real models/
    grade_model, passfail_model = practice_models(False)
    grade_path, passfail_path = config.model_paths(False)
    joblib.dump(grade_model, grade_path)
    joblib.dump(passfail_model, passfail_path)

    page = _class_overview_page()
    page.load_models.clear()          # forget models cached by other tests
    ranked = page.rank_students(page.read_upload(io.StringIO(CLASS_CSV)))
    assert list(ranked["student"]) == ["Dara", "Bopha"]
    assert ranked["p_fail"].is_monotonic_decreasing
    assert {"risk", "grade"} <= set(ranked.columns)


# ---------- W6 Check one student screen ----------

BOX_TITLES = ["Why: main risk factors", "Recommendations", "Similar students who passed usually"]


def _check_one_student(monkeypatch, models_dir, save_models):
    """Run app/app.py, click Predict, and return the page text."""
    import joblib
    from streamlit.testing.v1 import AppTest
    from src import config
    from src.predict import load_models
    from src.features.practice import practice_models

    monkeypatch.setattr(config, "MODELS_DIR", models_dir)   # never touch the real models/
    if save_models:
        grade_model, passfail_model = practice_models(False)
        grade_path, passfail_path = config.model_paths(False)
        joblib.dump(grade_model, grade_path)
        joblib.dump(passfail_model, passfail_path)
    load_models.clear()               # forget models cached by other tests
    monkeypatch.setattr("src.predict.predict_student",
                        lambda details, with_grades=False: {"grade": 8.0, "fail": True, "p_fail": 0.7})

    app_file = Path(__file__).resolve().parents[1] / "app" / "app.py"
    at = AppTest.from_file(str(app_file), default_timeout=60).run()
    at.button[0].click().run()
    assert not at.exception
    return " ".join(m.value for m in at.markdown) + " ".join(c.value for c in at.caption)


def test_check_one_student_hides_smart_boxes_without_models(tmp_path, monkeypatch):
    text = _check_one_student(monkeypatch, tmp_path, save_models=False)
    assert not any(title in text for title in BOX_TITLES)


def test_check_one_student_shows_three_smart_boxes_with_models(tmp_path, monkeypatch):
    text = _check_one_student(monkeypatch, tmp_path, save_models=True)
    assert all(title in text for title in BOX_TITLES)
    assert "These are links in the data, not promises." in text
