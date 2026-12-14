"""Student details -> grade, pass/fail and chance of failing (T10).

The models are trained and saved by Parts 3 and 4 (T14, T18). Nothing is learned
here: this module only fills in the answers the web form does not ask, sends the
row through the same pipeline the model was trained with, and clips the result.
"""

from functools import lru_cache

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from src.config import PASS_MARK, TARGET_FAIL, TARGET_GRADE, model_paths
from src.data.split import load_processed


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
    return joblib.load(grade_path), joblib.load(passfail_path)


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


def _model_columns(model):
    """Feature columns a saved model expects, in order."""
    if not hasattr(model, "feature_names_in_"):
        raise ValueError(
            "The saved model was not trained on a DataFrame; "
            "cannot read its column names."
        )
    return list(model.feature_names_in_)


def predict_student(details, with_grades=False):
    """Predict one student.

    details: dict with any subset of the model columns (school, age, studytime, ...).
    with_grades: True -> use the models that were trained with G1 and G2.

    Returns {"grade": 0-20 rounded to 1 decimal,
             "fail": True when the chance of failing is 50% or more,
             "p_fail": chance of failing, rounded to 3 decimals}.
    """
    grade_model, passfail_model = load_models(with_grades)
    X = to_row(details, _model_columns(passfail_model))

    grade = float(grade_model.predict(X)[0])
    p_fail = float(passfail_model.predict_proba(X)[0, 1])

    return {
        "grade": round(float(np.clip(grade, 0, 20)), 1),
        "fail": bool(p_fail >= 0.5),
        "p_fail": round(p_fail, 3),
    }


def passes(p_fail, threshold=0.5):
    """Helper for the app and the ranking page: is this student predicted to pass?"""
    return float(p_fail) < threshold


def grade_is_pass(grade):
    """True when a predicted grade is PASS_MARK or better."""
    return float(grade) >= PASS_MARK
