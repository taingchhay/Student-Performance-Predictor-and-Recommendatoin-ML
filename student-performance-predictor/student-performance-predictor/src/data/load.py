"""Load both subject files into one table (T02).

The two raw files share the same 33 columns. We add a `subject` column, stack
them (1,044 rows), then add `student_id` and `fail`. Only this module reads the
raw files; everything else uses the cleaned table from `clean.py` (T05).
"""

import pandas as pd

from src.config import PASS_MARK, RAW_MATH, RAW_PORTUGUESE, STUDENT_KEYS


def load_raw():
    """Both subjects in one table: one row per student per subject.

    Returns the 33 original columns plus:
      subject     "portuguese" or "math" (which file the row came from)
      student_id  same id for the same person in both files
      fail        1 when G3 < PASS_MARK, else 0
    """
    portuguese = pd.read_csv(RAW_PORTUGUESE, sep=";").assign(subject="portuguese")
    math = pd.read_csv(RAW_MATH, sep=";").assign(subject="math")
    df = pd.concat([portuguese, math], ignore_index=True)

    # Same student in both files -> same student_id (used to split by student).
    df["student_id"] = (
        df[STUDENT_KEYS].astype(str).agg("|".join, axis=1).factorize()[0]
    )
    df["fail"] = (df["G3"] < PASS_MARK).astype(int)  # 1 = fail

    return df


if __name__ == "__main__":
    data = load_raw()
    print(f"rows: {len(data)}")
    print(f"students: {data['student_id'].nunique()}")
    print(f"fail: {int(data['fail'].sum())}")
