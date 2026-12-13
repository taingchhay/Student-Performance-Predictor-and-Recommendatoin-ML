"""Cleaning: check the raw table and save a safe copy for the models (T05).

Never edit data/raw. This reads the loaded table from Part 1 (load.py) and writes
data/processed/students_clean.csv, which Part 2 (src/data/split.py) reads.

Rules, in order:
  1. Drop exact duplicate rows (the raw files have none, but the check stays).
  2. Stop if any value is missing.
  3. Stop if any grade is outside 0-20 or absences is negative.
  4. Keep G3 = 0 rows. TEAM DECISION (T05): a final grade of 0 means the student
     left school, not that they earned zero. They still count as a fail
     (G3 < PASS_MARK), so we keep them for the pass/fail model. Removing them
     would also change the shared split (1,044 rows / 662 students) that Part 2
     and its tests expect.
"""

from src.config import PROCESSED_DATA
from src.data.load import load_raw

GRADE_COLUMNS = ("G1", "G2", "G3")


def clean(df):
    """Apply the cleaning rules and return the cleaned table."""
    df = df.drop_duplicates().copy()

    if df.isna().any().any():
        missing = df.columns[df.isna().any()].tolist()
        raise ValueError(f"Missing values in: {missing}")

    for column in GRADE_COLUMNS:
        bad = ~df[column].between(0, 20)
        if bad.any():
            rows = df.index[bad].tolist()
            raise ValueError(f"{column} outside 0-20 on rows: {rows}")

    if (df["absences"] < 0).any():
        raise ValueError("Negative absences found")

    # G3 = 0 rows are kept on purpose (they count as a fail). See module docstring.
    return df.reset_index(drop=True)


def make_processed():
    """Clean the raw data and save data/processed/students_clean.csv (T05)."""
    df = clean(load_raw())
    PROCESSED_DATA.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(PROCESSED_DATA, index=False)
    return df


if __name__ == "__main__":
    data = make_processed()
    print(f"saved: {PROCESSED_DATA}")
    print(f"rows: {len(data)}  students: {data['student_id'].nunique()}  "
          f"fail: {int(data['fail'].sum())}")
    print(f"G3 = 0 rows kept: {int((data['G3'] == 0).sum())}")

