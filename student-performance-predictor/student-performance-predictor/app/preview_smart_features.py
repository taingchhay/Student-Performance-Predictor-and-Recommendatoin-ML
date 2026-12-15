"""TEMPORARY preview of the Part 5 boxes. Delete when W5/W6 are done.

Run from the project root:  streamlit run app/preview_smart_features.py
Uses the practice model (src/features/practice.py), so the numbers are NOT real.
"""
import sys
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(APP_DIR.parent))   # for `import src...`
sys.path.insert(1, str(APP_DIR))          # for `import components...`

import streamlit as st

from components.smart_boxes import ranking_summary_cards, ranking_table, show_smart_boxes
from src.data.split import load_processed
from src.features.common import typical_values
from src.features.practice import practice_models
from src.features.ranking import rank_class

st.set_page_config(page_title="Smart features preview", layout="wide")
st.warning("TEMPORARY preview with the practice model. Numbers are not real.")

reference = load_processed()
typical = typical_values(reference)
grade_model, passfail_model = practice_models(False)

tab_one, tab_class = st.tabs(["Check one student", "Class overview"])

with tab_one:
    c1, c2, c3, c4 = st.columns(4)
    subject = c1.selectbox("Subject", ["math", "portuguese"])
    studytime = c2.select_slider("Study time (1-4)", [1, 2, 3, 4], value=1)
    failures = c3.number_input("Past failed classes", 0, 4, 1)
    absences = c4.number_input("Absences", 0, 93, 10)
    c5, c6, c7, c8 = st.columns(4)
    goout = c5.select_slider("Going out (1-5)", [1, 2, 3, 4, 5], value=4)
    walc = c6.select_slider("Weekend alcohol (1-5)", [1, 2, 3, 4, 5], value=3)
    higher = c7.checkbox("Plans to go to university", value=False)
    paid = c8.checkbox("Paid extra classes", value=False)
    details = {"subject": subject, "studytime": studytime, "failures": failures,
               "absences": absences, "goout": goout, "Walc": walc,
               "higher": "yes" if higher else "no", "paid": "yes" if paid else "no"}
    st.write("")
    show_smart_boxes(details, passfail_model, reference, typical)

with tab_class:
    sample = reference[reference["subject"] == "math"].sample(25, random_state=42)
    sample = sample[["studytime", "failures", "absences", "goout", "higher"]]
    sample.insert(0, "name", [f"Student {i + 1}" for i in range(len(sample))])
    ranked = rank_class(sample, passfail_model, typical, grade_model, subject="math")
    ranking_summary_cards(ranked)
    ranking_table(ranked)
