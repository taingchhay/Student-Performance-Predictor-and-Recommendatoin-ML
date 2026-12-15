"""T21 · What-if recommendations.

Change ONE thing the student can change, ask the model again, and keep the
changes that lower the chance of failing the most. These are links in the data,
not promises: a lower risk here does not mean the change will make them pass.
"""
import pandas as pd

from src.features.common import LABELS, make_rows, value_words

# Things a student can change: (better value, direction).
# "up" = only try when the current value is lower than the better value,
# "down" = only try when it is higher, "yes" = only try when the answer is "no".
CHANGES = {
    "studytime": (3, "up"),
    "absences": (2, "down"),
    "goout": (2, "down"),
    "Dalc": (1, "down"),
    "Walc": (1, "down"),
    "schoolsup": ("yes", "yes"),
    "paid": ("yes", "yes"),
    "activities": ("yes", "yes"),
    "higher": ("yes", "yes"),
}


def _better_value(col, current):
    """The value to try for one column, or None if it is already good."""
    better, direction = CHANGES[col]
    if direction == "up":
        if current < better:
            return better
        return current + 1 if current < 4 else None   # e.g. studytime 3 -> 4
    if direction == "down":
        return better if current > better else None
    return "yes" if current == "no" else None


def what_if(details, passfail_model, typical, n=3):
    """The top n single changes that lower this student's chance of failing most.

    Returns a table with: column, label, now, change_to (both in plain words),
    risk_before, risk_after and drop. Only changes that lower the risk are kept,
    so the table can have fewer than n rows (or none).
    """
    columns = list(passfail_model.feature_names_in_)
    base_row = make_rows(details, columns, typical)
    risk_before = float(passfail_model.predict_proba(base_row)[0, 1])

    results = []
    for col in CHANGES:
        if col not in columns:
            continue
        current = base_row.at[0, col]
        better = _better_value(col, current)
        if better is None:
            continue
        changed = base_row.copy()
        changed.at[0, col] = better
        risk_after = float(passfail_model.predict_proba(changed)[0, 1])
        if risk_after < risk_before:
            results.append({
                "column": col,
                "label": LABELS.get(col, col),
                "now": value_words(col, current),
                "change_to": value_words(col, better),
                "risk_before": round(risk_before, 3),
                "risk_after": round(risk_after, 3),
                "drop": round(risk_before - risk_after, 3),
            })

    table = pd.DataFrame(results, columns=["column", "label", "now", "change_to",
                                           "risk_before", "risk_after", "drop"])
    return table.sort_values("risk_after", kind="stable").head(n).reset_index(drop=True)
