"""Student details -> grade, pass/fail and chance of failing (T10).

The models are trained and saved by Parts 3 and 4 (T14, T18). Nothing is learned
here: this module only fills in the answers the web form does not ask, sends the
row through the same pipeline the model was trained with, and clips the result.
"""

import pickle
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from src.config import PASS_MARK, TARGET_FAIL, TARGET_GRADE, model_paths
from src.data.split import load_processed

# Chance of failing that counts as "fail"/at risk (the rule in the task sheet).
FAIL_THRESHOLD = 0.5


class PredictionModelError(RuntimeError):
    """The saved models cannot produce a prediction.

    Covers a saved artifact that cannot be read and metadata that does not
    match the model (no column names, or probabilities for only one class),
    so the app can show one clear message instead of a raw sklearn error.
    A missing model file is still reported as FileNotFoundError.
    """


@lru_cache(maxsize=1)
def typical_values():
    """Most common answer (text) or median (numbers) for every feature column."""
    df = load_processed()
    typical = {}
    for column in df.columns:
        if column in (TARGET_GRADE, TARGET_FAIL, "student_id"):
            continue
        series = df[column]
        if pd.api.types.is_numeric_dtype(series):
            typical[column] = float(series.median())
        else:
            typical[column] = series.mode()[0]
    return typical


@st.cache_resource
def load_models(with_grades=False):
    """Load the saved grade and pass/fail models for one version (W1).

    Cached with @st.cache_resource so both app pages load each model only once,
    instead of re-reading the .joblib files on every rerun.

    with_grades=True -> the mid-term models, trained with G1 and G2.
    with_grades=False -> the early-warning models, trained without them.
    """
    grade_path, passfail_path = model_paths(with_grades)
    missing = [str(p) for p in (grade_path, passfail_path) if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing model file(s): "
            + ", ".join(missing)
            + ". Train and save them first (src/models/train_grade.py, "
            "src/models/train_passfail.py)."
        )
    try:
        return joblib.load(grade_path), joblib.load(passfail_path)
    except FileNotFoundError:
        raise  # deleted after the check above: still "missing", not "corrupt"
    except (
        OSError,
        EOFError,
        KeyError,
        ValueError,
        pickle.UnpicklingError,
        ImportError,
        AttributeError,
    ) as exc:
        # ImportError/AttributeError: an artifact pickled by an unavailable or
        # mismatched sklearn/numpy version, which is still a "train again" case.
        raise PredictionModelError(
            "The saved model files could not be read. "
            "Train and save them again (src/models/train_grade.py, "
            "src/models/train_passfail.py)."
        ) from exc


def to_row(details, columns):
    """Turn a short dict of answers into a one-row DataFrame with every model column.

    details may give only a few answers; anything missing uses the typical value.
    """
    typical = typical_values()
    row = {}
    for column in columns:
        value = details.get(column)
        row[column] = typical.get(column, 0) if value is None else value
    return pd.DataFrame([row], columns=list(columns))


def _model_columns(model, name):
    """Feature columns a saved model expects, in order."""
    if not hasattr(model, "feature_names_in_"):
        raise PredictionModelError(
            f"The saved {name} model does not record its column names, so the "
            "student row cannot be built. Retrain it on a DataFrame and save "
            "it again."
        )
    return list(model.feature_names_in_)


def _require_method(model, method, name):
    """Check the artifact really is the model this slot needs before calling it."""
    if not callable(getattr(model, method, None)):
        raise PredictionModelError(
            f"The saved {name} model has no {method}(); the wrong model file "
            "may have been saved for this slot. Retrain and save the models "
            "again (src/models/train_grade.py, src/models/train_passfail.py)."
        )


def _published_p_fail(p_fail):
    """Round the chance of failing to 3 decimals without crossing 50%.

    round() alone turns 0.4999 into 0.5, so the result would say "Pass" while
    every ``p_fail >= 0.5`` check (at-risk warning, ranking) says the opposite.
    Only that crossing case is changed: a raw chance below the threshold that
    would round up to it is published as 0.499. Everything else keeps normal
    3-decimal rounding, and a chance at or above the threshold stays a failure.
    """
    rounded = round(float(p_fail), 3)
    if p_fail < FAIL_THRESHOLD <= rounded:
        return round(FAIL_THRESHOLD - 0.001, 3)
    return rounded


def predict_student(details, with_grades=False):
    """Predict one student.

    details: dict with any subset of the model columns (school, age, studytime, ...).
    with_grades: True -> use the models that were trained with G1 and G2.

    Returns {"grade": 0-20 rounded to 1 decimal,
             "fail": True when the chance of failing is 50% or more,
             "p_fail": chance of failing, rounded to 3 decimals}.

    The published p_fail always agrees with the 50% rule: a chance just below
    the threshold (e.g. 0.4999) is shown as 0.499 instead of rounding up to
    0.5, so the card and every p_fail >= 0.5 check tell the same story.

    Raises FileNotFoundError when a model file is missing and
    PredictionModelError when a saved model cannot be read or does not fit the
    row built for it.
    """
    grade_model, passfail_model = load_models(with_grades)
    _require_method(grade_model, "predict", "grade")
    _require_method(passfail_model, "predict_proba", "pass/fail")
    grade_columns = _model_columns(grade_model, "grade")
    passfail_columns = _model_columns(passfail_model, "pass/fail")

    # Each model gets a row in the columns and order it was trained on; the two
    # models may legitimately disagree (e.g. mid-term grade model and an early
    # pass/fail model). Build one row when the schemas are the same.
    if grade_columns == passfail_columns:
        grade_row = passfail_row = to_row(details, passfail_columns)
    else:
        grade_row = to_row(details, grade_columns)
        passfail_row = to_row(details, passfail_columns)

    try:
        grade = float(grade_model.predict(grade_row)[0])
    except (ValueError, TypeError, IndexError) as exc:
        raise PredictionModelError(
            "The saved grade model could not score this student. "
            "Retrain and save the models again."
        ) from exc

    try:
        probabilities = passfail_model.predict_proba(passfail_row)
    except (ValueError, TypeError, IndexError) as exc:
        raise PredictionModelError(
            "The saved pass/fail model could not score this student. "
            "Retrain and save the models again."
        ) from exc

    probabilities = np.asarray(probabilities, dtype=float)
    if probabilities.shape != (1, 2):
        raise PredictionModelError(
            "The saved pass/fail model did not return one probability for each "
            f"class (got shape {probabilities.shape}). Retrain and save it again."
        )
    p_fail = float(probabilities[0, 1])

    return {
        "grade": round(float(np.clip(grade, 0, 20)), 1),
        "fail": bool(p_fail >= FAIL_THRESHOLD),
        "p_fail": _published_p_fail(p_fail),
    }


def passes(p_fail, threshold=FAIL_THRESHOLD):
    """Helper for the app and the ranking page: is this student predicted to pass?"""
    return float(p_fail) < threshold


def grade_is_pass(grade):
    """True when a predicted grade is PASS_MARK or better."""
    return float(grade) >= PASS_MARK
