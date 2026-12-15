"""T20 · Main risk factors for one student.

For Logistic Regression, the push of one input on the risk is
    weight x (student's value - average student's value)
both measured after preprocessing. A positive push raises the risk compared with
an average student. One-hot columns (like Mjob_teacher, Mjob_health) are added
back together, so every question appears only once.
"""
import pandas as pd

from src.features.common import LABELS, answer_text, make_rows, model_steps, original_column

# Push (in log-odds) from which we call a factor "strong": the odds of failing
# go up about 1.6 times or more
STRONG_PUSH = 0.5


def all_pushes(details, passfail_model, reference, typical):
    """Push of every original question for this student (positive = more risk)."""
    columns = list(passfail_model.feature_names_in_)
    prep, clf = model_steps(passfail_model)
    student = prep.transform(make_rows(details, columns, typical))
    average = prep.transform(make_rows(reference, columns, typical))
    student = pd.Series(_dense(student)[0], index=prep.get_feature_names_out())
    average = pd.Series(_dense(average).mean(axis=0), index=student.index)
    push = clf.coef_[0] * (student - average)
    by_column = push.groupby([original_column(name, columns) for name in push.index]).sum()
    return by_column.sort_values(ascending=False)


def top_factors(details, passfail_model, reference, typical, n=4):
    """The n questions that push this student's risk up the most.

    Returns a table with: column, label, answer (the student's own answer in
    plain words), push, strength ("strong" / "medium"), share (0-1, for the bar
    length) and given (False when the answer was filled with the typical value).
    """
    push = all_pushes(details, passfail_model, reference, typical)
    push = push[push > 0].head(n)
    row = make_rows(details, push.index, typical).iloc[0]
    biggest = push.max() if len(push) else 1.0
    return pd.DataFrame({
        "column": push.index,
        "label": [LABELS.get(c, c) for c in push.index],
        "answer": [answer_text(c, row[c]) for c in push.index],
        "push": push.values.round(3),
        "strength": ["strong" if p >= STRONG_PUSH else "medium" for p in push.values],
        "share": (push.values / biggest).round(3),
        "given": [c in details for c in push.index],
    })


def _dense(matrix):
    return matrix.toarray() if hasattr(matrix, "toarray") else matrix
