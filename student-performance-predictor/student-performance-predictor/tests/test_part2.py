"""Checks for Part 2: split ratio, column counts, predict() output.

Run:  pytest -q

The tests that need the cleaned table skip with a clear message until Part 1 has
made data/processed/students_clean.csv (T05). The tests that need saved models
skip until Parts 3 and 4 have saved them (T14, T18).
"""

import pickle

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import make_pipeline

from src.config import PROCESSED_DATA, model_paths
from src.data.preprocess import feature_names, make_preprocessor
from src.data.split import cv_splits, get_split, load_processed

needs_data = pytest.mark.skipif(
    not PROCESSED_DATA.exists(),
    reason=f"{PROCESSED_DATA} missing (Part 1, T05)",
)
needs_models = pytest.mark.skipif(
    not all(p.exists() for p in model_paths(False)),
    reason="saved models missing (T14, T18)",
)


@needs_data
def test_split_is_by_student():
    X_train, X_test, grade_train, _, fail_train, fail_test, groups_train = get_split(
        with_grades=True
    )
    assert len(X_train) == 835 and len(X_test) == 209
    assert len(groups_train) == len(X_train)

    test_students = set(load_processed().loc[X_test.index, "student_id"])
    assert set(groups_train).isdisjoint(test_students)  # no student on both sides
    assert len(grade_train) == len(X_train) and len(fail_test) == len(X_test)


@needs_data
def test_fail_rate_is_similar_in_both_parts():
    *_, fail_train, fail_test, _ = get_split(with_grades=True)
    assert abs(float(fail_train.mean()) - float(fail_test.mean())) < 0.02
    assert 0.20 <= float(fail_train.mean()) <= 0.24


@needs_data
@pytest.mark.parametrize(("with_grades", "expected_columns"), [(False, 44), (True, 46)])
def test_preprocessing_column_count(with_grades, expected_columns):
    X_train, *_ = get_split(with_grades=with_grades)
    assert ("G1" in X_train.columns) is with_grades
    preprocessor = make_preprocessor(X_train).fit(X_train)
    assert len(feature_names(preprocessor)) == expected_columns


@needs_data
def test_cv_folds_are_grouped():
    X_train, _, _, _, fail_train, _, groups_train = get_split(with_grades=True)
    folds = cv_splits(X_train, fail_train, groups_train)
    assert len(folds) == 5
    for train_idx, valid_idx in folds:
        train_students = set(groups_train.iloc[train_idx])
        valid_students = set(groups_train.iloc[valid_idx])
        assert train_students.isdisjoint(valid_students)


@needs_models
def test_predict_output_shape():
    from src.predict import predict_student

    details = {
        "school": "GP",
        "subject": "math",
        "age": 18,
        "studytime": 2,
        "failures": 0,
    }
    result = predict_student(details)
    assert set(result) == {"grade", "fail", "p_fail"}
    assert 0 <= result["grade"] <= 20
    assert 0.0 <= result["p_fail"] <= 1.0
    assert result["fail"] is (result["p_fail"] >= 0.5)
    assert np.isfinite(result["grade"])


# ---------------------------------------------------------------------------
# predict() contract, with controlled models instead of the saved T14/T18 files
# ---------------------------------------------------------------------------

FEATURE_COLUMNS = ["school", "sex", "age", "studytime", "subject", "G1", "G2"]
EARLY_COLUMNS = ["school", "sex", "age", "studytime", "subject"]
TYPICAL_FOR_TESTS = {
    "school": "GP",
    "sex": "F",
    "age": 17.0,
    "studytime": 2.0,
    "subject": "portuguese",
    "G1": 11.0,
    "G2": 11.0,
}


class _FakeGradeModel:
    """predict() returns a fixed grade and records the rows it received."""

    def __init__(self, columns, grade):
        self.feature_names_in_ = np.array(columns)
        self._grade = grade
        self.rows = None

    def predict(self, X):
        self.rows = X
        return np.array([self._grade], dtype=float)


class _FakePassFailModel:
    """predict_proba() returns a fixed chance of failing and records the rows."""

    def __init__(self, columns, p_fail):
        self.feature_names_in_ = np.array(columns)
        self._p_fail = p_fail
        self.rows = None

    def predict_proba(self, X):
        self.rows = X
        return np.array([[1.0 - self._p_fail, self._p_fail]])


@pytest.fixture
def fake_models(monkeypatch):
    """Build `predict()` with controlled model doubles, no saved models needed."""
    from src import predict as predict_module

    def build(
        p_fail=0.2,
        grade=12.3,
        columns=FEATURE_COLUMNS,
        grade_columns=None,
        passfail_columns=None,
    ):
        grade_model = _FakeGradeModel(
            columns if grade_columns is None else grade_columns, grade
        )
        passfail_model = _FakePassFailModel(
            columns if passfail_columns is None else passfail_columns, p_fail
        )
        calls = {}

        def fake_load_models(with_grades=False):
            calls["with_grades"] = with_grades
            return grade_model, passfail_model

        monkeypatch.setattr(predict_module, "load_models", fake_load_models)
        monkeypatch.setattr(
            predict_module, "typical_values", lambda: dict(TYPICAL_FOR_TESTS)
        )
        return predict_module, grade_model, passfail_model, calls

    return build


def test_predict_contract_without_saved_models(fake_models):
    predict_module, grade_model, passfail_model, _ = fake_models(grade=25.7)
    result = predict_module.predict_student({"age": 16})

    assert set(result) == {"grade", "fail", "p_fail"}
    assert isinstance(result["fail"], bool)
    assert isinstance(result["p_fail"], float)
    assert isinstance(result["grade"], float)
    assert result["grade"] == 20.0  # clipped to 0-20, one decimal
    assert 0.0 <= result["p_fail"] <= 1.0
    assert np.isfinite(result["grade"])


def test_predict_clips_a_negative_grade(fake_models):
    predict_module, _, _, _ = fake_models(grade=-4.0)
    assert predict_module.predict_student({})["grade"] == 0.0


@pytest.mark.parametrize("with_grades", [False, True])
def test_predict_asks_for_the_requested_model_version(fake_models, with_grades):
    columns = FEATURE_COLUMNS if with_grades else EARLY_COLUMNS
    predict_module, _, passfail_model, calls = fake_models(
        p_fail=0.3, columns=columns
    )

    predict_module.predict_student({"G1": 7, "G2": 8}, with_grades=with_grades)

    assert calls["with_grades"] is with_grades
    assert list(passfail_model.rows.columns) == columns


def test_predict_fills_missing_answers_with_typical_values(fake_models):
    predict_module, _, passfail_model, _ = fake_models(p_fail=0.3)
    predict_module.predict_student({"age": 19})

    row = passfail_model.rows
    assert len(row) == 1
    assert list(row.columns) == FEATURE_COLUMNS
    assert row.iloc[0]["age"] == 19
    assert row.iloc[0]["school"] == TYPICAL_FOR_TESTS["school"]
    assert row.iloc[0]["G1"] == TYPICAL_FOR_TESTS["G1"]


def test_early_mode_ignores_grades_the_model_does_not_use(fake_models):
    predict_module, _, passfail_model, _ = fake_models(
        p_fail=0.3, columns=EARLY_COLUMNS
    )
    predict_module.predict_student({"G1": 5, "G2": 6}, with_grades=False)

    assert "G1" not in passfail_model.rows.columns
    assert "G2" not in passfail_model.rows.columns


def test_midterm_mode_keeps_the_students_grades(fake_models):
    predict_module, _, passfail_model, _ = fake_models(p_fail=0.3)
    predict_module.predict_student({"G1": 7, "G2": 8}, with_grades=True)

    row = passfail_model.rows.iloc[0]
    assert (row["G1"], row["G2"]) == (7, 8)


def test_both_models_receive_the_same_row_when_their_schemas_match(fake_models):
    predict_module, grade_model, passfail_model, _ = fake_models()
    predict_module.predict_student({"age": 15})

    pd.testing.assert_frame_equal(grade_model.rows, passfail_model.rows)


# ---------------------------------------------------------------------------
# Each model gets a row built from its own metadata (T10 audit fix)
# ---------------------------------------------------------------------------


class _RejectingModel:
    """Raises the same ValueError a real sklearn pipeline raises for wrong columns."""

    def __init__(self, columns):
        self.feature_names_in_ = np.array(columns)

    def predict(self, X):
        raise ValueError("columns are missing: {'G1', 'G2'}")


class _WrongShapePassFailModel:
    """predict_proba() returns only one class probability, like a broken artifact."""

    def __init__(self, columns):
        self.feature_names_in_ = np.array(columns)

    def predict_proba(self, X):
        return np.array([[0.4]])


def test_predict_builds_each_row_from_its_own_models_columns(fake_models):
    predict_module, grade_model, passfail_model, _ = fake_models(
        columns=EARLY_COLUMNS, grade_columns=FEATURE_COLUMNS
    )
    predict_module.predict_student({"G1": 6, "G2": 7})

    assert list(grade_model.rows.columns) == FEATURE_COLUMNS
    assert list(passfail_model.rows.columns) == EARLY_COLUMNS
    # The student's grades reach the grade model, which asks for them.
    assert (grade_model.rows.iloc[0]["G1"], grade_model.rows.iloc[0]["G2"]) == (6, 7)


def test_real_estimators_with_different_columns_and_order_are_both_scored(monkeypatch):
    """Real sklearn estimators: unequal column sets and different orders both work."""
    from src import predict as predict_module

    grade_columns = ["G2", "age", "G1"]
    passfail_columns = ["studytime", "age"]
    rng = np.random.default_rng(11)
    rows = 40
    grade_frame = pd.DataFrame(
        {
            "G2": rng.integers(0, 21, rows).astype(float),
            "age": rng.integers(15, 22, rows).astype(float),
            "G1": rng.integers(0, 21, rows).astype(float),
        }
    )
    passfail_frame = pd.DataFrame(
        {
            "studytime": rng.integers(1, 5, rows).astype(float),
            "age": rng.integers(15, 22, rows).astype(float),
        }
    )
    grade_target = 0.5 * grade_frame["G1"] + 0.5 * grade_frame["G2"]
    fail_target = (passfail_frame["studytime"] < 3).astype(int)

    grade_model = LinearRegression().fit(grade_frame, grade_target)
    passfail_model = LogisticRegression(max_iter=1000).fit(
        passfail_frame, fail_target
    )
    assert list(grade_model.feature_names_in_) == grade_columns
    assert list(passfail_model.feature_names_in_) == passfail_columns

    monkeypatch.setattr(
        predict_module,
        "load_models",
        lambda with_grades=False: (grade_model, passfail_model),
    )
    monkeypatch.setattr(
        predict_module, "typical_values", lambda: dict(TYPICAL_FOR_TESTS)
    )

    result = predict_module.predict_student(
        {"G1": 5, "G2": 6, "age": 18}, with_grades=True
    )

    assert set(result) == {"grade", "fail", "p_fail"}
    assert 0.0 <= result["grade"] <= 20.0
    assert 0.0 <= result["p_fail"] <= 1.0


# ---------------------------------------------------------------------------
# PredictionModelError: the app catches it, so check the contract
# ---------------------------------------------------------------------------


def test_prediction_model_error_is_a_runtime_error():
    from src.predict import PredictionModelError

    assert issubclass(PredictionModelError, RuntimeError)


def test_model_without_column_metadata_raises_prediction_model_error(
    fake_models, monkeypatch
):
    predict_module, _, passfail_model, _ = fake_models(columns=EARLY_COLUMNS)

    class _NoSchemaGradeModel:
        def predict(self, X):
            return np.array([10.0], dtype=float)

    monkeypatch.setattr(
        predict_module,
        "load_models",
        lambda with_grades=False: (_NoSchemaGradeModel(), passfail_model),
    )

    with pytest.raises(predict_module.PredictionModelError):
        predict_module.predict_student({})


def test_model_rejecting_its_own_row_raises_prediction_model_error(
    fake_models, monkeypatch
):
    predict_module, _, passfail_model, _ = fake_models(columns=EARLY_COLUMNS)
    monkeypatch.setattr(
        predict_module,
        "load_models",
        lambda with_grades=False: (_RejectingModel(EARLY_COLUMNS), passfail_model),
    )

    with pytest.raises(predict_module.PredictionModelError) as excinfo:
        predict_module.predict_student({})

    assert isinstance(excinfo.value.__cause__, ValueError)


def test_probabilities_without_both_classes_raise_prediction_model_error(
    fake_models, monkeypatch
):
    predict_module, _, _, _ = fake_models(columns=EARLY_COLUMNS)
    grade_model = _FakeGradeModel(EARLY_COLUMNS, grade=12.0)
    monkeypatch.setattr(
        predict_module,
        "load_models",
        lambda with_grades=False: (
            grade_model,
            _WrongShapePassFailModel(EARLY_COLUMNS),
        ),
    )

    with pytest.raises(predict_module.PredictionModelError):
        predict_module.predict_student({})


def test_grade_model_saved_in_the_passfail_slot_raises_prediction_model_error(
    fake_models, monkeypatch
):
    """A valid artifact that cannot predict_proba must not surface AttributeError."""
    predict_module, grade_model, _, _ = fake_models(columns=EARLY_COLUMNS)
    assert not hasattr(grade_model, "predict_proba")
    monkeypatch.setattr(
        predict_module,
        "load_models",
        lambda with_grades=False: (grade_model, grade_model),
    )

    with pytest.raises(predict_module.PredictionModelError):
        predict_module.predict_student({})


def test_passfail_model_saved_in_the_grade_slot_raises_prediction_model_error(
    fake_models, monkeypatch
):
    predict_module, _, passfail_model, _ = fake_models(columns=EARLY_COLUMNS)
    assert not hasattr(passfail_model, "predict")
    monkeypatch.setattr(
        predict_module,
        "load_models",
        lambda with_grades=False: (passfail_model, passfail_model),
    )

    with pytest.raises(predict_module.PredictionModelError):
        predict_module.predict_student({})


@pytest.fixture
def uncached_load_models():
    """`load_models` with no @st.cache_resource result in front of it.

    Once T14/T18 save real models, another test's successful load stays in the
    streamlit cache, which would hide the model_paths/joblib.load monkeypatches
    here. Clear before and after, and test the undecorated function.
    """
    from src import predict as predict_module

    load_models = predict_module.load_models
    clear = getattr(load_models, "clear", None)
    if clear is not None:
        clear()
    yield getattr(load_models, "__wrapped__", load_models)
    if clear is not None:
        clear()


def test_missing_model_files_still_raise_file_not_found(
    monkeypatch, tmp_path, uncached_load_models
):
    from src import predict as predict_module

    monkeypatch.setattr(
        predict_module,
        "model_paths",
        lambda with_grades=False: (
            tmp_path / "grade.joblib",
            tmp_path / "passfail.joblib",
        ),
    )

    with pytest.raises(FileNotFoundError):
        uncached_load_models(False)


def test_unreadable_model_file_raises_prediction_model_error(
    monkeypatch, tmp_path, uncached_load_models
):
    from src import predict as predict_module

    grade_path = tmp_path / "grade.joblib"
    passfail_path = tmp_path / "passfail.joblib"
    grade_path.write_bytes(b"not a model")
    passfail_path.write_bytes(b"not a model")
    monkeypatch.setattr(
        predict_module,
        "model_paths",
        lambda with_grades=False: (grade_path, passfail_path),
    )

    def broken_load(path):
        raise pickle.UnpicklingError(f"cannot load {path.name}")

    monkeypatch.setattr(predict_module.joblib, "load", broken_load)

    with pytest.raises(predict_module.PredictionModelError):
        uncached_load_models(False)


@pytest.mark.parametrize(
    "stale_error",
    [
        ModuleNotFoundError("No module named 'sklearn.preprocessing._encoders'"),
        AttributeError("module 'numpy' has no attribute 'float'"),
    ],
)
def test_stale_dependency_while_loading_raises_prediction_model_error(
    monkeypatch, tmp_path, stale_error, uncached_load_models
):
    from src import predict as predict_module

    grade_path = tmp_path / "grade.joblib"
    passfail_path = tmp_path / "passfail.joblib"
    grade_path.write_bytes(b"x")
    passfail_path.write_bytes(b"x")
    monkeypatch.setattr(
        predict_module,
        "model_paths",
        lambda with_grades=False: (grade_path, passfail_path),
    )

    def stale_load(path):
        raise stale_error

    monkeypatch.setattr(predict_module.joblib, "load", stale_load)

    with pytest.raises(predict_module.PredictionModelError) as excinfo:
        uncached_load_models(False)

    assert excinfo.value.__cause__ is stale_error


@pytest.mark.parametrize(
    ("p_fail", "expected_fail", "expected_published"),
    [
        (0.0, False, 0.0),
        (0.2, False, 0.2),
        (0.2349, False, 0.235),  # normal 3-decimal rounding away from the boundary
        (0.2499, False, 0.25),
        (0.4994, False, 0.499),
        (0.4999, False, 0.499),  # rounds to 0.5 but the exact chance is below 50%
        (0.4999999999999, False, 0.499),
        (0.5, True, 0.5),
        (0.5004, True, 0.5),
        (0.5059, True, 0.506),
        (1.0, True, 1.0),
    ],
)
def test_published_probability_agrees_with_the_50_percent_policy(
    fake_models, p_fail, expected_fail, expected_published
):
    predict_module, _, _, _ = fake_models(p_fail=p_fail)
    result = predict_module.predict_student({})

    assert result["fail"] is expected_fail
    assert result["p_fail"] == expected_published
    # Every consumer that compares the published number with 50% agrees.
    assert (result["p_fail"] >= 0.5) is result["fail"]
    assert predict_module.passes(result["p_fail"]) is not result["fail"]
