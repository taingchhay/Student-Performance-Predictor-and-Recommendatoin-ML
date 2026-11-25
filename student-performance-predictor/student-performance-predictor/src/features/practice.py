"""TEMPORARY practice stand-in. Delete this file when the real parts are merged.

It copies the SHAPE of what the team will make, so the smart features can be
built and tested before that:
- practice_data()   stands in for data/processed/students_clean.csv (Samnang, T05)
- practice_models() stands in for load_models() in src/predict.py (Rayu, T10)
  and the saved models (Rathana T14, RithyReach T18)

It reads the raw files directly, does NO cleaning, and trains on ALL rows with
no train/test split. NEVER use its numbers in the report.
"""
from functools import lru_cache
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Own paths, because src/config.py does not exist yet
_ROOT = Path(__file__).resolve().parents[2]
_RAW_PORTUGUESE = _ROOT / "data" / "raw" / "student-por.csv"
_RAW_MATH = _ROOT / "data" / "raw" / "student-mat.csv"

# The 13 columns that identify the same student in both files (from data/README.md)
_STUDENT_KEYS = ["school", "sex", "age", "address", "famsize", "Pstatus", "Medu", "Fedu",
                 "Mjob", "Fjob", "reason", "nursery", "internet"]


@lru_cache(maxsize=1)
def _data():
    por = pd.read_csv(_RAW_PORTUGUESE, sep=";").assign(subject="portuguese")
    mat = pd.read_csv(_RAW_MATH, sep=";").assign(subject="math")
    data = pd.concat([por, mat], ignore_index=True)
    data["student_id"] = data.groupby(_STUDENT_KEYS, sort=True).ngroup()
    data["fail"] = (data["G3"] < 10).astype(int)
    return data


def practice_data():
    """Both subjects: 1,044 rows, 33 columns + subject, student_id, fail."""
    return _data().copy()


def _preprocessor(X):
    text_cols = X.select_dtypes(exclude="number").columns
    num_cols = X.select_dtypes(include="number").columns
    return ColumnTransformer([
        ("num", StandardScaler(), num_cols),
        ("text", OneHotEncoder(drop="if_binary", handle_unknown="ignore"), text_cols),
    ])


@lru_cache(maxsize=2)
def practice_models(with_grades=False):
    """Returns (grade_model, passfail_model), like load_models(with_grades) will."""
    data = _data()
    drop = ["G3", "fail", "student_id"] + ([] if with_grades else ["G1", "G2"])
    X = data.drop(columns=drop)
    passfail_model = make_pipeline(
        _preprocessor(X), LogisticRegression(max_iter=2000, class_weight="balanced"))
    passfail_model.fit(X, data["fail"])
    grade_model = make_pipeline(_preprocessor(X), LinearRegression())
    grade_model.fit(X, data["G3"])
    return grade_model, passfail_model
