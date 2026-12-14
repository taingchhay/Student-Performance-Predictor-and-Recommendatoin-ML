# Part 5 · Smart features: status

**Owner:** Sophal Taingchhay · **Reviewer:** Samnang · **Last update:** 14 Dec 2026

## Progress at a glance

| Task | File | Status |
|---|---|---|
| T19 Class risk ranking | `src/features/ranking.py` | ✅ Done (merged, PR #8) |
| T20 Main risk factors | `src/features/explain.py` | ✅ Done (merged, PR #8) |
| T21 What-if recommendations | `src/features/recommend.py` | ✅ Done (merged, PR #8) |
| T22 Similar students who passed | `src/features/similar.py` | ✅ Done (merged, PR #8) |
| Screen boxes for W5 + W6 | `app/components/smart_boxes.py` | ✅ Done (merged, PR #8) |
| Switch to the team's real data and code | `src/features/`, tests, notebook | ✅ Done (branch `sophal/w5-class-overview`) |
| W5 Ranking on Class overview | `app/pages/class_overview.py` | ✅ Connected (branch `sophal/w5-class-overview`). Shows real numbers as soon as the saved models exist. |
| W6 Boxes on Check one student | `app/app.py` | ✅ Connected (branch `sophal/w5-class-overview`). The 3 boxes show under the result cards as soon as the saved models exist. |
| Switch from practice models to saved models | tests, notebook, preview | ⏳ **Waiting** for the saved models: T14 (Rathana) and T18 (RithyReach) |
| Delete the temporary files | `practice.py`, preview page | ⏳ **Waiting** for the same saved models |

**Checks:** `pytest tests` gives 66 passed, 1 skipped (all team tests). The skipped test is Rayu's, which waits for the saved models. The notebook runs top to bottom.

### What changed on 14 Dec (branch `sophal/w5-class-overview`)

- **W6:** after Rayu's branch was merged, `app/app.py` got a `smart_boxes()` step under `result_cards(result)`. It shows "Why: main risk factors", "Recommendations" and "Similar students who passed usually…" for the same student and the same Early/Mid-term choice.
  - The boxes only appear when the saved pass/fail model can be loaded. Without models, the screen is exactly as before (Rayu's result cards and error message).
  - Tested both ways in `tests/test_features.py` with temporary models in a temporary folder. Rayu's app tests still pass.

- **W5:** `rank_students()` on the Class overview screen now calls `rank_class` with the saved models:
  - No upload: Samnang's example rows (as before).
  - Upload, but no saved models yet: the rows are shown unchanged, with a note.
  - Upload with saved models: ranked with the real models, highest risk first, shown with the ranking table from `smart_boxes.py`. If the CSV has `G1` and `G2` (and the mid-term models exist), the mid-term models are used. Otherwise the early-in-term models are used.
  - Tested with temporary models in a temporary folder (`tests/test_features.py`), so the real `models/` folder is never touched.
- **Real data and code:** the features, tests, notebook and preview now use `data/processed/students_clean.csv` (T05), `src/config.py` (T07) and `make_preprocessor` from `src/data/preprocess.py` (T09). My own copies are gone. Only the **models** are still practice models.
- **Import note for the app:** import the boxes as `from components.smart_boxes import ...`, with the `app/` folder on `sys.path`. Don't use `app.components...`, because `app/app.py` has the same name as the `app/` folder and Python can pick the file instead.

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

## What is still temporary

| File | Why it is temporary |
|---|---|
| `src/features/practice.py` | Practice models that stand in for the saved models. Real processed data and preprocessing, but trained on all rows with no split. **Never use its numbers in the report.** |
| `app/preview_smart_features.py` | Preview page for the boxes: `streamlit run app/preview_smart_features.py` |
| `setup` fixture in `tests/test_features.py` | Uses the practice models (the data is already real) |
| Notebook setup cell | Uses the practice models (the data is already real) |

## What I need from teammates

| I need | From | Task | Status |
|---|---|---|---|
| Processed data `data/processed/students_clean.csv` (33 columns + `subject`, `student_id`, `fail`) | Samnang | T05 | ✅ Merged |
| `src/config.py` (paths, seed 42, `STUDENT_KEYS`) | Rayu | T07 | ✅ Merged |
| `src/data/preprocess.py` (`make_preprocessor`) | Rayu | T09 | ✅ Merged |
| `load_models(with_grades)` → `(grade_model, passfail_model)` in `src/predict.py` | Rayu | T10 | ✅ Merged |
| Check one student screen `app/app.py` | Rayu | W3 | ✅ Merged |
| Class overview screen `app/pages/class_overview.py` | Samnang | W2 | ✅ Merged |
| **Saved pass/fail models** `models/passfail_no_grades.joblib`, `models/passfail_with_grades.joblib` | **RithyReach** | **T18** | ⏳ Not yet (T15 merged, T16 on branch `reach`, T17 and T18 not started) |
| **Saved grade models** `models/grade_no_grades.joblib`, `models/grade_with_grades.joblib` | **Rathana** | **T14** | ⏳ Not yet (no work pushed on `AsInike`) |

**Exact requirement for the saved pass/fail model (T18):** an sklearn `Pipeline` fitted on a pandas DataFrame (so it has `feature_names_in_`). The **first step = preprocessing** (has `get_feature_names_out`), and the **last step = `LogisticRegression`** (risk factors read its `coef_`). It must have `predict_proba`.
**Grade model (T14):** an sklearn `Pipeline` fitted on a pandas DataFrame.
**Please keep:** text columns as text (e.g. `"yes"/"no"`, `"math"/"portuguese"`), and the `subject` column as a model input.
If the final pass/fail model is **not** Logistic Regression, `top_factors` will not work. Please tell me first.

## Steps left after the saved models are merged

The screens need **no code change**: W5 and W6 switch to the real models by themselves once the `.joblib` files are in `models/`.

1. **Check the screens:** run `streamlit run app/app.py`, try a few students on both pages, and check the wording.
2. **Tests:** in the `setup` fixture of `tests/test_features.py`, replace `practice_models(False)` with `load_models(False)` (from `src.predict`). The W5/W6 screen tests can keep using practice models in a temporary folder.
3. **Notebook:** in the setup cell, replace `practice_models` with `load_models`, then *Restart & Run All*.
4. **Delete** `src/features/practice.py` and `app/preview_smart_features.py`. Update the W5/W6 screen tests so they save the real models (or a small model) instead, then check that nothing imports them: `grep -r practice src app tests notebooks`.
5. **Together (E2):** test both screens with example students and check the wording.

## Notes for the report

- Practice numbers in the notebook are not results. Re-run with the real models before using any output.
- The features show links in the data, not causes. For example, `schoolsup = yes` is linked with *higher* risk (weaker students get extra support), so the what-if feature never suggests it with this data.
- For students already near 100% risk, single changes move the risk very little. The box then shows one decimal place (e.g. 99.6% → 99.1%).
