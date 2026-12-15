"""Train and save the final pass/fail classification models (T18).

Both saved models are Logistic Regression with class_weight="balanced":

  * Balanced, because only ~22% of students fail and we care most about recall
    for fail (T15: recall 0.37 -> 0.70 for the early-warning version).
  * Logistic Regression (not the tree from T16), because Part 5's risk factors
    (src/features/explain.py) read the model's coef_, and predict() needs
    predict_proba for the chance of failing.

Each model is a Pipeline fitted on the training DataFrame, so it keeps
feature_names_in_: first step = preprocessing, last step = LogisticRegression.

Run it from the project folder:  python -m src.models.train_passfail
"""

import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from src.config import MODELS_DIR, model_paths
from src.data.preprocess import make_preprocessor
from src.data.split import get_split


def train_passfail_model(with_grades=True):
    """Fit a balanced Logistic Regression pipeline for one pass/fail version."""
    X_train, _, _, _, fail_train, _, _ = get_split(with_grades=with_grades)
    model = make_pipeline(
        make_preprocessor(X_train),
        LogisticRegression(max_iter=2000, class_weight="balanced"),
    )
    model.fit(X_train, fail_train)
    return model


def train_and_save():
    """Train both final pass/fail models and save them under models/."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    paths = []
    for with_grades in (True, False):
        # model_paths() returns (grade_path, passfail_path); the names match
        # what predict() and the app load.
        path = model_paths(with_grades)[1]
        joblib.dump(train_passfail_model(with_grades), path)
        paths.append(path)

    return tuple(paths)


if __name__ == "__main__":
    with_path, no_grades_path = train_and_save()
    print(f"saved: {with_path}")
    print(f"saved: {no_grades_path}")
