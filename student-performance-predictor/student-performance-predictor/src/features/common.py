"""Shared helpers for the smart features (Part 5).

Every feature receives the things it needs as arguments:
- passfail_model / grade_model: a fitted sklearn Pipeline (first step = preprocessing,
  last step = the model), trained on a pandas DataFrame.
- reference: the processed data table (one row per student per subject).
- typical: the typical value for every column (see typical_values), used to fill
  answers the teacher did not give.
"""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Columns that are never model inputs
NOT_INPUTS = ["G3", "fail", "student_id"]

# Risk groups for the chance of failing
HIGH_RISK = 0.50
MEDIUM_RISK = 0.25

# Short plain-language name for every column
LABELS = {
    "school": "School",
    "sex": "Sex",
    "age": "Age",
    "address": "Home area",
    "famsize": "Family size",
    "Pstatus": "Parents live together",
    "Medu": "Mother's education",
    "Fedu": "Father's education",
    "Mjob": "Mother's job",
    "Fjob": "Father's job",
    "reason": "Reason for choosing the school",
    "guardian": "Guardian",
    "traveltime": "Travel time to school",
    "studytime": "Weekly study time",
    "failures": "Past failed classes",
    "schoolsup": "Extra school support",
    "famsup": "Family help with study",
    "paid": "Paid extra classes",
    "activities": "After-school activities",
    "nursery": "Went to nursery school",
    "higher": "Plans to go to university",
    "internet": "Internet at home",
    "romantic": "In a relationship",
    "famrel": "Family relationship (1-5)",
    "freetime": "Free time after school (1-5)",
    "goout": "Going out with friends (1-5)",
    "Dalc": "Alcohol on school days (1-5)",
    "Walc": "Alcohol at weekends (1-5)",
    "health": "Health (1-5)",
    "absences": "Absences",
    "G1": "First period grade",
    "G2": "Second period grade",
    "subject": "Subject",
}

# Plain words for coded answers. Columns not listed here are shown as they are.
_EDUCATION = {0: "none", 1: "primary school (up to 4th grade)", 2: "5th to 9th grade",
              3: "secondary school", 4: "higher education"}
VALUE_WORDS = {
    "school": {"GP": "Gabriel Pereira", "MS": "Mousinho da Silveira"},
    "sex": {"F": "female", "M": "male"},
    "address": {"U": "city", "R": "countryside"},
    "famsize": {"LE3": "3 or fewer", "GT3": "more than 3"},
    "Pstatus": {"T": "yes", "A": "no"},
    "Medu": _EDUCATION,
    "Fedu": _EDUCATION,
    "Mjob": {"at_home": "at home", "health": "health care", "other": "other",
             "services": "civil services", "teacher": "teacher"},
    "Fjob": {"at_home": "at home", "health": "health care", "other": "other",
             "services": "civil services", "teacher": "teacher"},
    "reason": {"home": "close to home", "reputation": "school reputation",
               "course": "course choice", "other": "other"},
    "traveltime": {1: "less than 15 minutes", 2: "15 to 30 minutes",
                   3: "30 minutes to 1 hour", 4: "more than 1 hour"},
    "studytime": {1: "less than 2 hours", 2: "2 to 5 hours",
                  3: "5 to 10 hours", 4: "more than 10 hours"},
    "subject": {"math": "Math", "portuguese": "Portuguese"},
}

# Allowed values for every text column, so "Yes" or " yes " still works
TEXT_VALUES = {
    "school": ["GP", "MS"], "sex": ["F", "M"], "address": ["R", "U"],
    "famsize": ["GT3", "LE3"], "Pstatus": ["A", "T"],
    "Mjob": ["at_home", "health", "other", "services", "teacher"],
    "Fjob": ["at_home", "health", "other", "services", "teacher"],
    "reason": ["course", "home", "other", "reputation"],
    "guardian": ["father", "mother", "other"],
    "schoolsup": ["no", "yes"], "famsup": ["no", "yes"], "paid": ["no", "yes"],
    "activities": ["no", "yes"], "nursery": ["no", "yes"], "higher": ["no", "yes"],
    "internet": ["no", "yes"], "romantic": ["no", "yes"],
    "subject": ["math", "portuguese"],
}


def typical_values(reference):
    """Typical value per column: median for numbers, most common value for text."""
    typical = {}
    for col in reference.columns:
        if col in NOT_INPUTS:
            continue
        if pd.api.types.is_numeric_dtype(reference[col]):
            typical[col] = float(reference[col].median())
        else:
            typical[col] = reference[col].mode()[0]
    return typical


def _clean_text(value, col, default):
    """Match a text answer to an allowed value, ignoring case and spaces."""
    allowed = TEXT_VALUES.get(col)
    text = str(value).strip().strip('"').strip("'")
    if allowed is None:
        return text
    for option in allowed:
        if text.lower() == option.lower():
            return option
    return default


def make_rows(students, columns, typical):
    """Build model input rows with exactly `columns`.

    `students` can be one dict, a list of dicts or a DataFrame. Missing columns,
    empty cells and values we cannot read are filled with the typical value.
    """
    if isinstance(students, dict):
        students = [students]
    table = pd.DataFrame(students).reset_index(drop=True)
    rows = pd.DataFrame(index=table.index)
    for col in columns:
        default = typical[col]
        if col not in table.columns:
            rows[col] = default
        elif isinstance(default, str):
            rows[col] = [default if pd.isna(v) else _clean_text(v, col, default)
                         for v in table[col]]
        else:
            rows[col] = pd.to_numeric(table[col], errors="coerce").fillna(default)
    return rows


def model_steps(pipeline):
    """The preprocessing step (first) and the model (last) of a Pipeline."""
    return pipeline.steps[0][1], pipeline.steps[-1][1]


def original_column(feature_name, columns):
    """Map a preprocessed name like 'text__Mjob_teacher' back to 'Mjob'."""
    name = feature_name.split("__", 1)[-1]
    matches = [c for c in columns if name == c or name.startswith(c + "_")]
    return max(matches, key=len) if matches else name


def risk_label(p_fail):
    """high (>= 50%), medium (25-50%) or low (< 25%)."""
    p_fail = np.asarray(p_fail, dtype=float)
    return np.where(p_fail >= HIGH_RISK, "high",
                    np.where(p_fail >= MEDIUM_RISK, "medium", "low"))


def value_words(col, value):
    """A student's answer in plain words, e.g. studytime 1 -> 'less than 2 hours'."""
    if isinstance(value, (float, np.floating)) and float(value).is_integer():
        value = int(value)
    words = VALUE_WORDS.get(col, {})
    return str(words.get(value, value))


def answer_text(col, value):
    """Question and answer in one line, e.g. 'Plans to go to university: no'."""
    return f"{LABELS.get(col, col)}: {value_words(col, value)}"


def make_preprocessor(X):
    """Scale number columns and one-hot encode text columns.

    Same recipe as Rayu's src/data/preprocess.py (T09). Only used for the
    similar-students search, which needs its own preprocessing fitted on the
    students who passed in one subject.
    """
    text_cols = X.select_dtypes(exclude="number").columns
    num_cols = X.select_dtypes(include="number").columns
    return ColumnTransformer([
        ("num", StandardScaler(), num_cols),
        ("text", OneHotEncoder(drop="if_binary", handle_unknown="ignore"), text_cols),
    ])
