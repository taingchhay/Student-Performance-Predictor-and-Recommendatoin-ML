"""Shared settings for the whole project (T07).

Everyone imports paths, the random seed and the column lists from here, so a
change (for example a new pass mark) happens in exactly one place.
"""

from pathlib import Path

# ---------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parents[1]  # the student-performance-predictor folder
RAW_PORTUGUESE = ROOT / "data" / "raw" / "student-por.csv"
RAW_MATH = ROOT / "data" / "raw" / "student-mat.csv"
PROCESSED_DATA = ROOT / "data" / "processed" / "students_clean.csv"
MODELS_DIR = ROOT / "models"
REPORTS_FIGURES = ROOT / "reports" / "figures"
REPORTS_RESULTS = ROOT / "reports" / "results"

# ---------------------------------------------------------------- settings
SEED = 42
PASS_MARK = 10  # pass = G3 >= 10
N_FOLDS = 5  # 1 fold (about 20%) is the test set; 5-fold CV inside training
TEST_FOLD = 0  # which StratifiedGroupKFold fold becomes the test set

# ---------------------------------------------------------------- columns
# The 13 columns that identify the same student in both files.
STUDENT_KEYS = [
    "school",
    "sex",
    "age",
    "address",
    "famsize",
    "Pstatus",
    "Medu",
    "Fedu",
    "Mjob",
    "Fjob",
    "reason",
    "nursery",
    "internet",
]

# Grades. G1/G2 are optional features (early in term vs mid-term); G3 is the answer.
EARLY_GRADES = ["G1", "G2"]
TARGET_GRADE = "G3"
TARGET_FAIL = "fail"

# Built by src/data/load.py, never used as a model feature.
ID_COLUMN = "student_id"

# Everything the models must not see, given the version we are training.
DROP_ALWAYS = [TARGET_GRADE, TARGET_FAIL, ID_COLUMN]


def feature_columns(with_grades=True):
    """Columns the models may use. Without G1/G2 this is the early-warning version."""
    return DROP_ALWAYS + ([] if with_grades else EARLY_GRADES)


def model_paths(with_grades=False):
    """Paths of the saved grade and pass/fail models for one version."""
    tag = "with_grades" if with_grades else "no_grades"
    return MODELS_DIR / f"grade_{tag}.joblib", MODELS_DIR / f"passfail_{tag}.joblib"
