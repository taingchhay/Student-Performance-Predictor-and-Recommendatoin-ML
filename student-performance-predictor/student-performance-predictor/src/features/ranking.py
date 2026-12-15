"""T19 · Class risk ranking: who should the teacher help first?"""
import pandas as pd

from src.features.common import make_rows, risk_label

# Column names we treat as "who is this student" (checked without case)
ID_COLUMNS = ["name", "student_name", "full_name", "student", "id", "student_id", "studentid"]


def find_id_column(students):
    """The name/ID column of an uploaded table, or None if there is none."""
    by_lower = {str(c).strip().lower(): c for c in students.columns}
    for name in ID_COLUMNS:
        if name in by_lower:
            return by_lower[name]
    return None


def rank_class(students, passfail_model, typical, grade_model=None, subject=None):
    """Chance of failing for every student in a class table, highest risk first.

    students: the uploaded table. It can have only a few columns; missing
      answers are filled with the typical value.
    subject: "math" or "portuguese". If given, it is used for every row that
      has no subject of its own.

    Returns the table with these columns first:
      student (name/ID, or "Row N" = row number in the file), p_fail,
      risk (high / medium / low), grade (only if grade_model is given),
    followed by the original columns.
    """
    table = students.reset_index(drop=True)
    details = table.copy()
    if subject is not None:
        if "subject" in details.columns:
            details["subject"] = details["subject"].fillna(subject)
        else:
            details["subject"] = subject

    rows = make_rows(details, passfail_model.feature_names_in_, typical)
    id_col = find_id_column(table)

    out = pd.DataFrame(index=table.index)
    if id_col is None:
        out["student"] = [f"Row {i + 1}" for i in table.index]
    else:
        out["student"] = table[id_col].astype(str)
    out["p_fail"] = passfail_model.predict_proba(rows)[:, 1]
    out["risk"] = risk_label(out["p_fail"])
    if grade_model is not None:
        grade_rows = make_rows(details, grade_model.feature_names_in_, typical)
        out["grade"] = grade_model.predict(grade_rows).clip(0, 20).round(1)

    extra = table.drop(columns=[c for c in table.columns if c in out.columns or c == id_col])
    out = pd.concat([out, extra], axis=1)
    # Stable sort, so students with the same risk keep the file order
    return out.sort_values("p_fail", ascending=False, kind="stable").reset_index(drop=True)


def class_summary(ranked):
    """Numbers for the summary cards: students, and how many in each risk group."""
    counts = ranked["risk"].value_counts()
    return {
        "students": int(len(ranked)),
        "high": int(counts.get("high", 0)),
        "medium": int(counts.get("medium", 0)),
        "low": int(counts.get("low", 0)),
        "average_p_fail": float(ranked["p_fail"].mean()) if len(ranked) else 0.0,
    }
