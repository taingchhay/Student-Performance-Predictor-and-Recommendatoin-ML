"""TEMPORARY practice models. Delete this file when the saved models exist.

It copies the SHAPE of what the team will make, so the smart features can be
built and tested before that:
- practice_models() stands in for load_models() in src/predict.py (Rayu, T10)
  and the saved models (Rathana T14, RithyReach T18).

It uses the real processed data and preprocessing, but trains on ALL rows with
no train/test split. NEVER use its numbers in the report.
"""
from functools import lru_cache

from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import make_pipeline

from src.config import TARGET_FAIL, TARGET_GRADE, feature_columns
from src.data.preprocess import make_preprocessor
from src.data.split import load_processed


@lru_cache(maxsize=2)
def practice_models(with_grades=False):
    """Returns (grade_model, passfail_model), like load_models(with_grades) will."""
    data = load_processed()
    # feature_columns() lists the columns to leave out for this version
    X = data.drop(columns=feature_columns(with_grades))
    passfail_model = make_pipeline(
        make_preprocessor(X), LogisticRegression(max_iter=2000, class_weight="balanced"))
    passfail_model.fit(X, data[TARGET_FAIL])
    grade_model = make_pipeline(make_preprocessor(X), LinearRegression())
    grade_model.fit(X, data[TARGET_GRADE])
    return grade_model, passfail_model
