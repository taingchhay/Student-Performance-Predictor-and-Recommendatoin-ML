"""Ready-made Streamlit boxes for the smart features (Part 5, W5 + W6).

The screens only need to call these functions:
- Check one student (app/app.py, W6):  show_smart_boxes(...)
  or the 3 boxes one by one: risk_factors_box, recommendations_box, similar_students_box
- Class overview (app/pages/class_overview.py, W5):  ranking_table
"""
import html

import streamlit as st

from src.features.explain import top_factors
from src.features.recommend import CHANGES, what_if
from src.features.similar import describe, similar_passed

NOT_PROMISES = "These are links in the data, not promises."

# What the boxes leave out, so a teacher only sees things they can talk about
HIDDEN_FACTORS = {"subject"}   # true (Math is harder) but nobody can change it
MIN_DROP = 0.03                # changes that lower the risk by less than 3 points are hidden

# Semi-transparent colours, so they work in light and dark theme
_COLOURS = {"strong": "rgba(220, 53, 69, 0.85)", "medium": "rgba(255, 153, 0, 0.85)"}
_GREEN = "rgba(25, 135, 84, 0.95)"
_RISK_ICONS = {"high": "🔴 High", "medium": "🟠 Medium", "low": "🟢 Low"}

_ROW_STYLE = ("display:flex; justify-content:space-between; align-items:baseline; gap:12px;"
              "padding:6px 0; border-bottom:1px solid rgba(128,128,128,0.2)")
_TAG_STYLE = ("display:inline-block; margin:0 6px 6px 0; padding:4px 10px; border-radius:999px;"
              "background:rgba(40, 167, 69, 0.15); border:1px solid rgba(40, 167, 69, 0.5);")


def risk_factors_box(factors):
    """'Why: main risk factors': one line per factor, with a strong/medium label and a bar."""
    with st.container(border=True):
        st.markdown("**Why: main risk factors**")
        if factors.empty:
            st.write("Nothing stands out: none of the answers raises the risk "
                     "above an average student.")
            return
        st.caption("The answers that raise this student's risk the most, "
                   "compared with an average student.")
        for f in factors.itertuples():
            colour = _COLOURS[f.strength]
            width = max(int(f.share * 100), 5)
            st.markdown(
                f"<div style='margin-bottom:10px'>"
                f"<div style='display:flex; justify-content:space-between; gap:8px'>"
                f"<span>{html.escape(f.answer)}</span>"
                f"<span style='color:{colour}; font-weight:600'>{f.strength.capitalize()}</span></div>"
                f"<div style='background:rgba(128,128,128,0.2); border-radius:4px; height:8px'>"
                f"<div style='width:{width}%; background:{colour}; height:8px; border-radius:4px'>"
                f"</div></div></div>",
                unsafe_allow_html=True)


def recommendations_box(changes):
    """'Recommendations': 'If this changes | Risk 68% → 49%', one row per change."""
    with st.container(border=True):
        st.markdown("**Recommendations**")
        if changes.empty:
            st.write("No single change in habits lowers the risk by much. "
                     "This student may need direct support from the teacher.")
        else:
            rows = [
                f"<div style='{_ROW_STYLE}; font-size:0.85em; opacity:0.7'>"
                f"<span>If this changes</span><span>Risk</span></div>"
            ]
            for c in changes.itertuples():
                rows.append(
                    f"<div style='{_ROW_STYLE}'>"
                    f"<span><b>{html.escape(c.label)}</b>: {html.escape(c.now)} → "
                    f"{html.escape(c.change_to)}</span>"
                    f"<span style='white-space:nowrap; color:{_GREEN}; font-weight:600'>"
                    f"{_risk_change(c.risk_before, c.risk_after)}</span></div>")
            st.markdown("".join(rows), unsafe_allow_html=True)
        st.caption(NOT_PROMISES)


def _risk_change(before, after):
    """'68% → 49%', with one decimal when whole numbers would look the same."""
    if f"{before:.0%}" == f"{after:.0%}":
        return f"{before:.1%} → {after:.1%}"
    return f"{before:.0%} → {after:.0%}"


def similar_students_box(sentences):
    """'Similar students who passed usually…' as tags."""
    with st.container(border=True):
        st.markdown("**Similar students who passed usually…**")
        if not sentences:
            st.write("…have habits close to this student's. The difference may be elsewhere.")
        else:
            tags = "".join(f"<span style='{_TAG_STYLE}'>{html.escape(s)}</span>" for s in sentences)
            st.markdown(tags, unsafe_allow_html=True)
        st.caption(NOT_PROMISES)


def show_smart_boxes(details, passfail_model, reference, typical):
    """All 3 boxes for one student, one under the other. One call for W6.

    Only shows what a teacher can act on: risk factors from answers the teacher
    gave (not `subject`), and changes that lower the risk by at least MIN_DROP.
    """
    factors = top_factors(details, passfail_model, reference, typical, n=len(typical))
    factors = factors[factors["given"] & ~factors["column"].isin(HIDDEN_FACTORS)].head(4)

    changes = what_if(details, passfail_model, typical, n=len(CHANGES))
    changes = changes[changes["drop"] >= MIN_DROP].head(3)

    neighbours = similar_passed(details, reference, typical)
    # Don't repeat a habit the Recommendations box already shows
    sentences = (describe(neighbours, details, skip=set(changes["column"]))
                 or describe(neighbours, details))

    st.subheader("What may help this student")
    risk_factors_box(factors)
    recommendations_box(changes)
    similar_students_box(sentences)


def ranking_table(ranked):
    """The ranked class table, highest risk first: rank, student, risk, chance, grade."""
    table = ranked.copy()
    table.insert(0, "rank", range(1, len(table) + 1))
    table["risk"] = table["risk"].map(_RISK_ICONS)
    columns = {
        "rank": st.column_config.NumberColumn("#", width="small"),
        "student": st.column_config.TextColumn("Student"),
        "subject": st.column_config.TextColumn("Subject"),
        "risk": st.column_config.TextColumn("Risk"),
        "p_fail": st.column_config.ProgressColumn("Chance of failing", format="percent",
                                                  min_value=0.0, max_value=1.0),
        "grade": st.column_config.NumberColumn("Predicted grade", format="%.1f / 20"),
    }
    # Only the columns a teacher needs; the uploaded answers stay hidden
    order = [c for c in columns if c in table.columns]
    st.dataframe(table, column_config=columns, column_order=order,
                 hide_index=True, width="stretch")
