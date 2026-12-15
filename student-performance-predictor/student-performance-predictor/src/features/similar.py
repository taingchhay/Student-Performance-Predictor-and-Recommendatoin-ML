"""T22 · Similar students who passed (KNN).

After preprocessing, every student is a point. The closest points to a student,
among students who passed in the SAME subject, are the most similar students
who passed. Comparing their habits with the student's gives short hints.
These are links in the data, not promises.
"""
import pandas as pd
from sklearn.neighbors import NearestNeighbors

from src.data.preprocess import make_preprocessor
from src.features.common import NOT_INPUTS, make_rows, value_words

# Columns NOT used to measure how similar two students are
_SKIP = NOT_INPUTS + ["G1", "G2", "subject"]

# Habits we compare: "more" = more is better, "less" = less is better, "yes" = yes is better
HABITS = {
    "studytime": "more",
    "absences": "less",
    "goout": "less",
    "Dalc": "less",
    "Walc": "less",
    "failures": "less",
    "higher": "yes",
    "paid": "yes",
    "activities": "yes",
}


def similar_passed(details, reference, typical, k=5):
    """The k students who passed in the same subject and are most like this student.

    Returns their rows from `reference`, closest first, with a `distance` column.
    """
    subject = details.get("subject", typical["subject"])
    passed = reference[(reference["fail"] == 0) & (reference["subject"] == subject)]
    passed = passed.reset_index(drop=True)
    columns = [c for c in passed.columns if c not in _SKIP]

    prep = make_preprocessor(passed[columns]).fit(passed[columns])
    knn = NearestNeighbors(n_neighbors=min(k, len(passed))).fit(prep.transform(passed[columns]))
    distance, index = knn.kneighbors(prep.transform(make_rows(details, columns, typical)))

    neighbours = passed.iloc[index[0]].copy()
    neighbours.insert(0, "distance", distance[0].round(3))
    return neighbours.reset_index(drop=True)


def describe(neighbours, details, typical=None, max_sentences=3, skip=()):
    """2-3 plain sentences about habits where the similar students did better.

    Each sentence completes "Similar students who passed usually ...".
    Answers the teacher did not give are skipped, unless `typical` is passed.
    `skip`: habits (column names) to leave out, e.g. ones already recommended.
    """
    found = []   # (how big the difference is, sentence)
    for col, better in HABITS.items():
        if col in skip:
            continue
        if col in details:
            mine = details[col]
        elif typical is not None and col in typical:
            mine = typical[col]
        else:
            continue
        values = neighbours[col]

        if better == "yes":
            share = (values == "yes").mean()
            if str(mine).strip().lower() == "no" and share > 0.5:
                # A clear yes/no difference counts more than a 1-point gap
                found.append((1.5 * share, _yes_sentence(col, int((values == "yes").sum()), len(values))))
            continue

        theirs = float(values.median())
        mine = float(mine)
        gap = theirs - mine if better == "more" else mine - theirs
        if gap <= 0:
            continue
        scale = 1.0 if col in ("studytime", "goout", "Dalc", "Walc", "failures") else 5.0
        found.append((gap / scale, _number_sentence(col, theirs, mine)))

    found.sort(key=lambda item: item[0], reverse=True)
    return [sentence for _, sentence in found[:max_sentences]]


def _yes_sentence(col, count, total):
    text = {
        "higher": "plan to go to university",
        "paid": "take paid extra classes",
        "activities": "do after-school activities",
    }[col]
    return f"{text} ({count} of {total})"


def _number_sentence(col, theirs, mine):
    theirs_text = value_words(col, round(theirs))
    mine_text = value_words(col, round(mine))
    if col == "studytime":
        return f"study {theirs_text} a week (this student: {mine_text})"
    if col == "absences":
        return f"miss fewer classes: about {theirs_text} absences (this student: {mine_text})"
    if col == "goout":
        return f"go out with friends less: {theirs_text} out of 5 (this student: {mine_text})"
    if col == "Dalc":
        return f"drink less alcohol on school days: {theirs_text} out of 5 (this student: {mine_text})"
    if col == "Walc":
        return f"drink less alcohol at weekends: {theirs_text} out of 5 (this student: {mine_text})"
    return f"have fewer past failed classes: {theirs_text} (this student: {mine_text})"
