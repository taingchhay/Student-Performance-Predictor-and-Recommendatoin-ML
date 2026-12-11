# Part 5 · Smart features: status

**Owner:** Sophal Taingchhay · **Branch:** `sophal/part5-smart-features` · **Reviewer:** Samnang

## What is done

| Task | File | Status |
|---|---|---|
| T19 Class risk ranking | `src/features/ranking.py` | Done (tested on the practice model) |
| T20 Main risk factors | `src/features/explain.py` | Done (tested on the practice model) |
| T21 What-if recommendations | `src/features/recommend.py` | Done (tested on the practice model) |
| T22 Similar students who passed | `src/features/similar.py` | Done (tested on the practice model) |
| Shared helpers | `src/features/common.py` | Done |
| Screen boxes for W5 + W6 | `app/components/smart_boxes.py` | Done, ready to call |
| W5 Ranking on Class overview | `app/pages/class_overview.py` | **Waiting** for W2 (Samnang) + T10 (Rayu) |
| W6 Boxes on Check one student | `app/app.py` | **Waiting** for W3 (Rayu) + T10 (Rayu) + T18 (RithyReach) |
| Practice notebook | `notebooks/05_smart_features/01_smart_features_practice.ipynb` | Runs top to bottom |
| Tests | `tests/test_features.py` | 13 tests pass: `pytest tests/test_features.py` |

### How the features work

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
- **Similar students:** `NearestNeighbors` on students who passed in the **same subject** only. It uses its own scaling + one-hot fitted on those students (the same recipe as T09) and gives up to 3 sentences about habits where they did better.
- Wording: every recommendation box says **"These are links in the data, not promises."**

## What is temporary (delete or change later)

| File | Why it is temporary |
|---|---|
| `src/features/practice.py` | Stand-in for the processed data and the saved models. Reads the raw CSVs directly, does no cleaning, trains on all rows with no split. **Never use its numbers in the report.** |
| `app/preview_smart_features.py` | Preview page for the boxes: `streamlit run app/preview_smart_features.py` |
| `setup` fixture in `tests/test_features.py` | Uses the practice model |
| Notebook setup cell | Uses the practice model |
| `make_preprocessor` in `src/features/common.py` | Copy of the T09 recipe, used by `similar.py`. Can import from `src/data/preprocess.py` once it is merged. |

## What I need from teammates (exact requirements)

| I need | From | Task | Exact requirement |
|---|---|---|---|
| Processed data | Samnang | T05 | `data/processed/students_clean.csv`: the 33 original columns + `subject`, `student_id`, `fail` (1 when G3 < 10) |
| Shared settings | Rayu | T07 | `src/config.py` with paths (`PROCESSED_DATA`, `MODELS_DIR`), seed 42, `STUDENT_KEYS` |
| Preprocessing | Rayu | T09 | `src/data/preprocess.py` (`make_preprocessor(X)`) |
| Saved pass/fail model | RithyReach | T18 | sklearn `Pipeline` fitted on a pandas DataFrame (so it has `feature_names_in_`). **First step = preprocessing** (has `get_feature_names_out`), **last step = `LogisticRegression`** (I read its `coef_`), has `predict_proba`. Files: `models/passfail_no_grades.joblib`, `models/passfail_with_grades.joblib` |
| Saved grade model | Rathana | T14 | sklearn `Pipeline` fitted on a pandas DataFrame. Files: `models/grade_no_grades.joblib`, `models/grade_with_grades.joblib` |
| Load models | Rayu | T10 | `load_models(with_grades)` → `(grade_model, passfail_model)` in `src/predict.py` |
| Check one student screen | Rayu | W3 | `app/app.py` with the form + result cards |
| Class overview screen | Samnang | W2 | `app/pages/class_overview.py` with upload + table |

**Please keep:** text columns as text (e.g. `"yes"/"no"`, `"math"/"portuguese"`), and the `subject` column as a model input.
If the final pass/fail model is **not** Logistic Regression, `top_factors` will not work (it needs `coef_`). Please tell me first.

## How to switch to the real models (after T05, T10, T14, T18, W2, W3 are merged)

1. **Load the real things** instead of the practice ones:
   ```python
   import pandas as pd
   from src.config import PROCESSED_DATA
   from src.predict import load_models
   from src.features.common import typical_values

   reference = pd.read_csv(PROCESSED_DATA)
   typical = typical_values(reference)
   grade_model, passfail_model = load_models(with_grades)
   ```
   In Streamlit, wrap this in `@st.cache_resource` / `@st.cache_data` so it loads once.
2. **W6, `app/app.py`**, under Rayu's result cards:
   ```python
   from app.components.smart_boxes import show_smart_boxes
   show_smart_boxes(details, passfail_model, reference, typical)
   ```
   `details` = the form answers as a dict, including `"subject"`. Use the model that matches the Early/Mid-term switch.
3. **W5, `app/pages/class_overview.py`**, replace the example numbers:
   ```python
   from app.components.smart_boxes import ranking_summary_cards, ranking_table
   from src.features.ranking import rank_class
   ranked = rank_class(uploaded_df, passfail_model, typical, grade_model, subject=subject)
   ranking_summary_cards(ranked)
   ranking_table(ranked)
   ```
   (If the app runs with only `app/` on the path, add the project root to `sys.path`, the same way the preview page does.)
4. **Tests:** in `tests/test_features.py`, change the `setup` fixture to the code in step 1 (with `with_grades=False`). Run `pytest tests/test_features.py`.
5. **Notebook:** change the setup cell to step 1, then *Restart & Run All*.
6. **Optional:** in `src/features/similar.py`, import `make_preprocessor` from `src/data/preprocess.py` and delete the copy in `common.py`.
7. **Delete** `src/features/practice.py` and `app/preview_smart_features.py`, and check that nothing imports them: `grep -r practice src app tests notebooks`.

## Notes for the report

- Practice numbers in the notebook are not results. Re-run with the real models before using any output.
- The features show links in the data, not causes. For example, `schoolsup = yes` is linked with *higher* risk (weaker students get extra support), so the what-if feature correctly never suggests it with this data.
- For students already near 100% risk, single changes move the risk very little. The box then shows one decimal place (e.g. 99.6% → 99.1%).
