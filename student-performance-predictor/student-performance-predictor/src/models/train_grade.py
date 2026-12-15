"""Train and save the final grade regression models (T14)."""

import joblib
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline

from src.config import MODELS_DIR
from src.data.preprocess import make_preprocessor
from src.data.split import get_split


def train_grade_model(with_grades=True):
    """Fit a Linear Regression pipeline for one grade-model version."""
    X_train, _, y_train, _, _, _, _ = get_split(with_grades=with_grades)
    model = make_pipeline(make_preprocessor(X_train), LinearRegression())
    model.fit(X_train, y_train)
    return model


def train_and_save():
    """Train both final grade models and save them under models/."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    for with_grades, name in (
        (True, "grade_with_grades"),
        (False, "grade_no_grades"),
    ):
        model = train_grade_model(with_grades)
        joblib.dump(model, MODELS_DIR / f"{name}.joblib")

    return (
        MODELS_DIR / "grade_with_grades.joblib",
        MODELS_DIR / "grade_no_grades.joblib",
    )


if __name__ == "__main__":
    with_path, no_grades_path = train_and_save()
    print(f"saved: {with_path}")
    print(f"saved: {no_grades_path}")
