"""Train/test split and cross-validation folds, always split BY STUDENT (T08).

382 students are in both the Math and the Portuguese file. If one of their rows
is in training and the other in test, the model has already seen that student and
the score looks better than it is. StratifiedGroupKFold with student_id as the
group keeps all rows of a student on the same side, while keeping the pass/fail
ratio in both parts.
"""

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from src.config import (
    N_FOLDS,
    PROCESSED_DATA,
    SEED,
    TARGET_FAIL,
    TARGET_GRADE,
    TEST_FOLD,
    feature_columns,
)


def load_processed():
    """Read the cleaned table made by Part 1 (src/data/clean.py)."""
    if not PROCESSED_DATA.exists():
        raise FileNotFoundError(
            f"{PROCESSED_DATA} does not exist yet. "
            "Run the cleaning step (src/data/clean.py, T05) first."
        )
    return pd.read_csv(PROCESSED_DATA)


def get_split(with_grades=True, df=None):
    """Split by student into the 7 parts the models need.

    Returns X_train, X_test, grade_train, grade_test, fail_train, fail_test,
    groups_train. The last one is the training students' IDs, used by cv_splits().

    with_grades=True  -> mid-term version, X keeps G1 and G2.
    with_grades=False -> early-warning version, X has no G1 and no G2.
    """
    if df is None:
        df = load_processed()

    drop = [c for c in feature_columns(with_grades) if c in df.columns]
    X = df.drop(columns=drop)
    groups = df["student_id"]

    cv = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    train, test = list(cv.split(X, df[TARGET_FAIL], groups))[TEST_FOLD]

    return (
        X.iloc[train],
        X.iloc[test],
        df[TARGET_GRADE].iloc[train],
        df[TARGET_GRADE].iloc[test],
        df[TARGET_FAIL].iloc[train],
        df[TARGET_FAIL].iloc[test],
        groups.iloc[train],
    )


def cv_splits(X_train, fail_train, groups_train):
    """5 folds for cross validation inside the training set, also split by student.

    Use as:
        cv = cv_splits(X_train, fail_train, groups_train)
        cross_val_score(model, X_train, y, cv=cv)
    """
    cv = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    return list(cv.split(X_train, fail_train, groups_train))


def describe_split(X_train, X_test, fail_train, fail_test):
    """Small table of the checks from the task sheet (rows, fail rate)."""
    return pd.DataFrame(
        [
            {
                "part": part,
                "rows": len(X),
                "fail_rate": round(float(fail.mean()), 3),
            }
            for part, X, fail in (
                ("train", X_train, fail_train),
                ("test", X_test, fail_test),
            )
        ]
    )
