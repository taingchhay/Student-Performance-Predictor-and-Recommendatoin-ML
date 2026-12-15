# Student Performance Predictor

**An early-warning tool that predicts which students are likely to fail and recommends what could help, so teachers can act while there is still time.**

*Fundamentals of Machine Learning · Software Engineering, Generation 10 · CADT Institute of Digital Technology*

---

## The problem

- **Failure is found too late.** Teachers usually learn a student is struggling from the final exam, when the grade can no longer change.
- **Struggling students are easy to miss.** In big classes, quiet students who fall behind often go unnoticed.
- **Decisions rely on gut feeling.** Without clear signals, choosing who gets extra help is inconsistent and can be unfair.
- **Useful data is wasted.** Schools already record attendance, study time and past grades, but rarely use them to look ahead.
- **Support time is limited.** Tutoring and counselling are scarce, so they should go to the students who need them most.

## Our solution

A web app that turns existing school data into an early warning **and** recommendations.

### 1. Prediction: who is at risk?

| Feature                      | What the teacher gets                                            |
| ---------------------------- | ---------------------------------------------------------------- |
| **Grade prediction**   | Predicted final grade (0–20) with Linear Regression             |
| **Pass/fail + risk**   | Pass or fail and the chance of failing, with Logistic Regression |
| **Early warning mode** | Works early in the term, without the 1st and 2nd period grades   |

### 2. Recommendation: what can help?

| Feature                               | What the teacher gets                                                            |
| ------------------------------------- | -------------------------------------------------------------------------------- |
| **Who to help first**           | Upload a class list; students are ranked from highest to lowest risk             |
| **Why at risk**                 | The main risk factors for one student, for example "past failed classes: 1"      |
| **What-if recommendations**     | Changes linked with lower risk, for example "study time 1 → 3: risk 68% → 49%" |
| **Similar students who passed** | What similar students in the same subject did differently (KNN)                  |

> A prediction is a reason to talk with a student, not a final decision. Recommendations show links in the data, not promises.

## Data

[UCI Student Performance](https://archive.ics.uci.edu/dataset/320/student+performance): Portuguese (649 rows) and Math (395 rows) combined, **1,044 records from 662 students**, 33 columns each. Pass means final grade G3 ≥ 10; 230 records fail (22%).

382 students appear in both subjects, so we **split by student**: no one is in both the training and the test set. Details: [`data/README.md`](data/README.md).

## How it works

```
Study the data → Clean → Split by student → Preprocess (one-hot + scaling)
→ Train grade + pass/fail models → Evaluate (recall, F1, 5-fold CV) → Smart features → Web app
```

Because only 22% of records fail, we judge the pass/fail model mainly by **recall for fail** (how many failing students we catch), not by accuracy alone.

## Getting started

```bash
git clone <repo-url>
cd student-performance-predictor
pip install -r requirements.txt
streamlit run app/app.py
```

## Project structure

```
data/        raw and cleaned data
notebooks/   experiments, one folder per part (01–05)
src/         data, models, smart features, predict.py
models/      saved trained models
app/         Streamlit web app (Check one student, Class overview)
tests/       checks
docs/        team plan, task map, guides
```

Full map: [`docs/PROJECT_STRUCTURE.md`](docs/PROJECT_STRUCTURE.md) · Tasks: [`docs/TASKS.md`](docs/TASKS.md)

## Team

| Part                  | Member            |
| --------------------- | ----------------- |
| 1 · Study the data   | Tep Samnang       |
| 2 · Prepare the data | Choeng Rayu       |
| 3 · Grade model      | Rathana Asinike   |
| 4 · Pass/fail model  | Ly RithyReach     |
| 5 · Smart features   | Sophal Taingchhay |

## Limitations

The data comes from two Portuguese schools (2005–2006), so results may differ for students elsewhere. The dataset is small, and the model shows correlation, not cause.
