"""Preprocessing: scale numbers, one-hot encode text (T09).

The transformer is never fitted on the test set. Put it inside a Pipeline
together with the model and scikit-learn fits it on the training fold only, so
no information from the test set leaks into training.
"""

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def make_preprocessor(X):
    """Build an unfitted ColumnTransformer for the columns of X.

    Numbers -> StandardScaler, so absences (0-32) don't overpower studytime (1-4).
    Text    -> OneHotEncoder; yes/no columns become one 0/1 column
               (drop="if_binary"). Unknown values at prediction time become all
               zeros (handle_unknown="ignore").
    """
    num_cols = X.select_dtypes(include="number").columns
    text_cols = X.select_dtypes(exclude="number").columns
    return ColumnTransformer(
        [
            ("num", StandardScaler(), num_cols),
            (
                "text",
                OneHotEncoder(drop="if_binary", handle_unknown="ignore"),
                text_cols,
            ),
        ]
    )


def feature_names(preprocessor):
    """Column names after preprocessing, in order."""
    return list(preprocessor.get_feature_names_out())
