# Part 5 · Smart features: status

**Owner:** Sophal Taingchhay · **Reviewer:** Samnang · **Last update:** 15 Dec 2026

**Part 5 is complete.** All features run on the team's real data and the real saved models, and both screens show them.

## Progress

| Task | File | Status |
|---|---|---|
| T19 Class risk ranking | `src/features/ranking.py` | ✅ Done (PR #8) |
| T20 Main risk factors | `src/features/explain.py` | ✅ Done (PR #8) |
| T21 What-if recommendations | `src/features/recommend.py` | ✅ Done (PR #8) |
| T22 Similar students who passed | `src/features/similar.py` | ✅ Done (PR #8) |
| Screen boxes for W5 + W6 | `app/components/smart_boxes.py` | ✅ Done (PR #8) |
| W5 Ranking on Class overview | `app/pages/class_overview.py` | ✅ Done (PR #12) |
| W6 Boxes on Check one student | `app/app.py` | ✅ Done (PR #12) |
| Use the team's real data and code | `src/features/`, tests, notebook | ✅ Done (PR #12) |
| Switch to the real saved models | tests, notebook | ✅ Done (branch `sophal/part5-real-models`) |
| Delete the temporary files | `practice.py`, preview page | ✅ Done (branch `sophal/part5-real-models`) |
| E2 Test the app together, check wording | — | ⏳ Together with the team |
| E3 Report and presentation | — | ⏳ Together with the team |

**Checks:** `pytest tests` gives 70 passed (all team tests, nothing skipped). The notebook `notebooks/05_smart_features/01_smart_features.ipynb` runs top to bottom on the real models.

### What changed on 15 Dec (branch `sophal/part5-real-models`)

- **Checked the real models** (T14, T18): both pass/fail models are a `Pipeline` with preprocessing first and a balanced `LogisticRegression` last, and they keep `subject` as an input. This is exactly what Part 5 needs. A new test checks it, so a future model change can't silently break the risk factors.
- **Tests** use `load_models()`. The W6 screen tests now run the real app end to end, with the real models, for both Early-in-term and Mid-term.
- **Notebook** renamed from `01_smart_features_practice.ipynb` to `01_smart_features.ipynb`, and it uses `load_models()`.
- **Deleted** `src/features/practice.py` and `app/preview_smart_features.py`. Nothing imports them any more.

### UI clean-up (15 Dec, branch `sophal/part5-real-models`)

Display only: every model, `predict()` and the ranking give the same answers as before, and all 70 tests pass.

- **Theme:** `.streamlit/config.toml` (calm blue, clean font, simpler menu).
- **Navigation:** the sidebar shows "Check one student" and "Class overview" (was "app" / "class overview").
- **Check one student (Rayu's screen):** the form is grouped into 3 sections, the data codes are gone from the labels ("Takes paid classes (paid)" → "Takes paid extra classes"), and study time, going out and parents' education are shown in words. The values sent to `predict_student` are unchanged.
- **Class overview (Samnang's screen):** a "How to fill in the class list" guide, and a "Medium risk" card instead of "Model used". Example data is clearly marked.
- **Part 5 boxes:** stacked under "What may help this student"; risk factors only from answers the teacher gave (no "Subject: Math"); changes that lower the risk by less than 3 points are hidden; similar students don't repeat a recommendation; the ranking table shows only #, student, subject, risk, chance and grade.

**Left for the owners to decide (behaviour, not display):** the "Plans to go to university" default (Rayu), and the 0.4 vs 0.5 threshold (team).

## How the features work

None of the features loads anything. Each one **receives** what it needs:

```python
rank_class(students, passfail_model, typical, grade_model=None, subject=None)
top_factors(details, passfail_model, reference, typical, n=4)
what_if(details, passfail_model, typical, n=3)
similar_passed(details, reference, typical, k=5)
describe(neighbours, details)
```

- `reference` = the processed data table. `typical = typical_values(reference)` (median for numbers, most common value for text) fills answers the teacher didn't give.
- **Ranking:** high ≥ 50%, medium 25–50%, low < 25%. Highest risk comes first. Who-is-who is kept with a `name`/`id`/`student_id` column, or as "Row N" when the file has none. Works when the CSV has only a few columns. Cells we can't read get the typical value.
- **Risk factors:** push = LR weight × (student's value − average student's value) after preprocessing. One-hot columns are added back to their question, which is shown with the student's own answer ("Plans to go to university: no"). A push ≥ 0.5 (odds × 1.6 or more) is labelled "strong", anything smaller "medium".
- **What-if:** changes one of studytime, absences, goout, Dalc, Walc, schoolsup, paid, activities, higher at a time, and only to a better value. It keeps only changes that lower the risk and returns the top 3.
- **Similar students:** `NearestNeighbors` on students who passed in the **same subject** only, using the team's `make_preprocessor` fitted on those students. It gives up to 3 sentences about habits where they did better.
- Wording: every recommendation box says **"These are links in the data, not promises."**

### Where it shows in the app (`streamlit run app/app.py`)

- **Check one student:** after Predict, 3 boxes under Rayu's result cards: "Why: main risk factors", "Recommendations" and "Similar students who passed usually…". They use the same Early/Mid-term choice as the cards.
- **Class overview:** an uploaded class is ranked, highest risk first. If the CSV has `G1` and `G2`, the mid-term models are used. Otherwise the early-in-term models are used.
- **Import note:** the app imports the boxes as `from components.smart_boxes import ...`, with the `app/` folder on `sys.path`. Don't use `app.components...`, because `app/app.py` has the same name as the `app/` folder.

## What I used from teammates

| Used | From | Task |
|---|---|---|
| Processed data `data/processed/students_clean.csv` | Samnang | T05 |
| `src/config.py`, `src/data/preprocess.py` | Rayu | T07, T09 |
| `load_models()` in `src/predict.py`, Check one student screen | Rayu | T10, W3, W4 |
| Class overview screen | Samnang | W2 |
| Saved grade models | Rathana | T14 |
| Saved pass/fail models (Logistic Regression) | RithyReach | T18 |

**Please keep the pass/fail model as Logistic Regression** (`top_factors` reads its `coef_`). The test `test_saved_passfail_model_fits_the_smart_features` fails if it changes.

## Notes for the team

- **scikit-learn version:** the saved models were made with scikit-learn **1.10.0**. On a computer with an older version (e.g. 1.9.1), loading them prints an `InconsistentVersionWarning`. Everything still works and all tests pass, but the team should agree on one version (e.g. pin it in `requirements.txt`) or re-save the models with it.
- **Form default (for E2):** on the Check one student form, "Plans to go to university" starts unticked, which means "no". Most students answer "yes", so the default student looks riskier than usual. Worth checking together in E2 (Rayu's screen).

## Notes for the report

- The features show **links in the data, not causes**. Examples from the real models:
  - **Extra school support:** in the early-in-term model, `schoolsup = yes` goes with *higher* risk (+0.50), probably because weaker students are the ones who get support. So the what-if feature never suggests it there. In the mid-term model the link is slightly the other way (−0.11), so it can be suggested.
  - **Weekend alcohol (`Walc`):** has a *negative* weight in both models (more alcohol goes with lower risk), which is clearly not a cause. The what-if feature only keeps changes that lower the risk, so it never suggests "drink more". This is why every box says "links in the data, not promises".
  - **Study time:** lowers the risk in the early-in-term model (−0.21), but has almost no effect (and a slightly wrong sign, +0.07) in the mid-term model, where G1 and G2 already carry most of the information.
- In the mid-term models, **G1 and G2 are by far the strongest risk factors**, which matches the grade models.
- For students already near 100% risk, single changes move the risk very little (e.g. 99% → 98%). When rounding would show the same number on both sides, the box shows one decimal place.
