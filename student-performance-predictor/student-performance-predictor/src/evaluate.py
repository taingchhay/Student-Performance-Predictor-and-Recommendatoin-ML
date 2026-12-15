"""E1 · Evaluate every model the same way: baselines, 5-fold CV, results table.

Everyone's numbers must be comparable, so this module is the one place that
chooses the metrics and the splits:

  * Split by student from src/data/split.py (get_split / cv_splits), seed 42.
  * Choose settings with 5-fold CV on the training rows only.
  * Score the test set once, for the final number.
  * Always compare against a dumb baseline, so a model must beat "always pass"
    (or "predict the median grade") to mean anything.

Pass/fail is judged mainly by recall for fail: catching students who fail
matters more than being right about the ones who pass.

Run it with:  python -m src.evaluate
It writes reports/results/results_table.csv. Model rows appear once Parts 3-4
have saved models/*.joblib; until then the table holds the baselines only.
"""

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.metrics import make_scorer
from sklearn.model_selection import cross_validate

from src.config import REPORTS_RESULTS, model_paths
from src.data.split import cv_splits, get_split

# zero_division=0: a baseline that never predicts "fail" scores 0, not a warning.
PASSFAIL_SCORERS = {
    "accuracy": "accuracy",
    "precision_fail": make_scorer(precision_score, zero_division=0),
    "recall_fail": make_scorer(recall_score, zero_division=0),
    "f1_fail": make_scorer(f1_score, zero_division=0),
    "roc_auc": "roc_auc",
}
GRADE_SCORERS = {
    "mae": "neg_mean_absolute_error",
    "rmse": "neg_root_mean_squared_error",
    "r2": "r2",
}
NEGATED = {"mae", "rmse"}  # sklearn returns these negative ("higher is better")


def _round(values):
    return {key: round(float(value), 3) for key, value in values.items()}


def _cross_val(model, X, y, folds, scorers):
    """5-fold CV on the training rows; returns the mean of each metric."""
    scores = cross_validate(model, X, y, cv=folds, scoring=scorers, n_jobs=None)
    means = {}
    for metric in scorers:
        value = float(scores[f"test_{metric}"].mean())
        means[metric] = -value if metric in NEGATED else value
    return _round(means)


def _test_scores_passfail(model, X_train, y_train, X_test, y_test):
    model.fit(X_train, y_train)
    predicted = model.predict(X_test)
    probability = None
    if hasattr(model, "predict_proba"):
        probability = model.predict_proba(X_test)[:, 1]
    return _round(
        {
            "accuracy": accuracy_score(y_test, predicted),
            "precision_fail": precision_score(y_test, predicted, zero_division=0),
            "recall_fail": recall_score(y_test, predicted, zero_division=0),
            "f1_fail": f1_score(y_test, predicted, zero_division=0),
            "roc_auc": (
                roc_auc_score(y_test, probability)
                if probability is not None
                else float("nan")
            ),
        }
    )


def _test_scores_grade(model, X_train, y_train, X_test, y_test):
    model.fit(X_train, y_train)
    predicted = model.predict(X_test)
    return _round(
        {
            "mae": mean_absolute_error(y_test, predicted),
            "rmse": mean_squared_error(y_test, predicted) ** 0.5,
            "r2": r2_score(y_test, predicted),
        }
    )


def _saved_model(with_grades, index):
    """The saved model at `index` (0 = grade, 1 = pass/fail), or None if missing.

    Each task is checked on its own file, so the grade rows still appear while
    the pass/fail models are not trained yet (and the other way round).
    """
    path = model_paths(with_grades)[index]
    if not path.exists():
        return None
    import joblib

    return joblib.load(path)


def _rows(task, setting, candidates, X_train, X_test, y_train, y_test, folds, scorers):
    rows = []
    for name, model in candidates.items():
        cv = _cross_val(model, X_train, y_train, folds, scorers)
        if task == "pass/fail":
            test = _test_scores_passfail(model, X_train, y_train, X_test, y_test)
        else:
            test = _test_scores_grade(model, X_train, y_train, X_test, y_test)
        rows.append({"task": task, "setting": setting, "model": name, **cv, **test})
    return rows


def evaluate_passfail(with_grades=True):
    """Baseline + saved pass/fail model, CV on train and one final test score."""
    X_train, X_test, _, _, fail_train, fail_test, groups = get_split(with_grades)
    folds = cv_splits(X_train, fail_train, groups)

    candidates = {
        "baseline: always pass": DummyClassifier(strategy="most_frequent"),
        "baseline: coin flip (prior)": DummyClassifier(strategy="stratified"),
    }
    saved = _saved_model(with_grades, index=1)
    if saved is not None:
        candidates["saved pass/fail model"] = saved

    return _rows(
        "pass/fail",
        "with G1/G2" if with_grades else "early (no G1/G2)",
        candidates,
        X_train,
        X_test,
        fail_train,
        fail_test,
        folds,
        PASSFAIL_SCORERS,
    )


def evaluate_grade(with_grades=True):
    """Baseline + saved grade model, the same way as pass/fail."""
    X_train, X_test, grade_train, grade_test, fail_train, _, groups = get_split(
        with_grades
    )
    # Stratify the folds by pass/fail, not by grade value (a grade can have 1 student).
    folds = cv_splits(X_train, fail_train, groups)

    candidates = {"baseline: median grade": DummyRegressor(strategy="median")}
    saved = _saved_model(with_grades, index=0)
    if saved is not None:
        candidates["saved grade model"] = saved

    return _rows(
        "grade",
        "with G1/G2" if with_grades else "early (no G1/G2)",
        candidates,
        X_train,
        X_test,
        grade_train,
        grade_test,
        folds,
        GRADE_SCORERS,
    )


def results_table():
    """Every row for both tasks and both settings, plus columns in a fixed order."""
    rows = []
    for with_grades in (False, True):
        rows += evaluate_passfail(with_grades)
        rows += evaluate_grade(with_grades)
    table = pd.DataFrame(rows)
    first = ["task", "setting", "model"]
    metric_columns = [c for c in table.columns if c not in first]
    return table[first + metric_columns]


def save_results_table(path=REPORTS_RESULTS / "results_table.csv"):
    """Write the table to reports/results/ and return it."""
    table = results_table()
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False)
    return table


if __name__ == "__main__":
    table = save_results_table()
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 30)
    print(table.to_string(index=False))
    missing = [
        p.name
        for with_grades in (False, True)
        for p in model_paths(with_grades)
        if not p.exists()
    ]
    if missing:
        print(
            "\nNote: these saved models are missing, so those rows show baselines "
            "only: " + ", ".join(missing)
        )
    print(f"\nwrote {REPORTS_RESULTS / 'results_table.csv'}")
