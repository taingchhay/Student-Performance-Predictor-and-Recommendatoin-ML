"""Checks for Part 2: split ratio, column counts, predict() output.

Run:  pytest -q

The tests that need the cleaned table skip with a clear message until Part 1 has
made data/processed/students_clean.csv (T05). The tests that need saved models
skip until Parts 3 and 4 have saved them (T14, T18).
"""

import numpy as np
import pytest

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
