"""Ready-made Streamlit boxes for the smart features (Part 5, W5 + W6).

The screens only need to call these functions:
- Check one student (app/app.py, W6):  show_smart_boxes(...)
  or the 3 boxes one by one: risk_factors_box, recommendations_box, similar_students_box
- Class overview (app/pages/class_overview.py, W5):  ranking_summary_cards, ranking_table
"""
import html

import streamlit as st

from src.features.explain import top_factors
from src.features.recommend import what_if
from src.features.similar import describe, similar_passed

NOT_PROMISES = "These are links in the data, not promises."

# Semi-transparent colours, so they work in light and dark theme
_COLOURS = {"strong": "rgba(220, 53, 69, 0.85)", "medium": "rgba(255, 153, 0, 0.85)"}
_RISK_ICONS = {"high": "🔴 High", "medium": "🟠 Medium", "low": "🟢 Low"}

_TAG_STYLE = ("display:inline-block; margin:0 6px 6px 0; padding:4px 10px; border-radius:999px;"
              "background:rgba(40, 167, 69, 0.15); border:1px solid rgba(40, 167, 69, 0.5);")


def risk_factors_box(factors):
    """'Why: main risk factors': one line per factor, with a strong/medium label and a bar."""
    with st.container(border=True):
        st.markdown("**Why: main risk factors**")
        if factors.empty:
            st.write("Nothing stands out: no answer raises the risk above an average student.")
            return
        for f in factors.itertuples():
            colour = _COLOURS[f.strength]
            width = max(int(f.share * 100), 5)
            note = "" if f.given else " <i>(not given, typical answer used)</i>"
            st.markdown(
                f"<div style='margin-bottom:10px'>"
                f"<div style='display:flex; justify-content:space-between; gap:8px'>"
                f"<span>{html.escape(f.answer)}{note}</span>"
                f"<span style='color:{colour}; font-weight:600'>{f.strength}</span></div>"
                f"<div style='background:rgba(128,128,128,0.2); border-radius:4px; height:8px'>"
                f"<div style='width:{width}%; background:{colour}; height:8px; border-radius:4px'>"
                f"</div></div></div>",
                unsafe_allow_html=True)


def recommendations_box(changes):
    """'Recommendations': table 'If this changes | Risk 68% → 49%'."""
    with st.container(border=True):
        st.markdown("**Recommendations**")
        if changes.empty:
            st.write("No single change in study habits lowers the risk for this student.")
        else:
            rows = [
                {"If this changes": f"{c.label}: {c.now} → {c.change_to}",
                 "Risk": _risk_change(c.risk_before, c.risk_after)}
                for c in changes.itertuples()
            ]
            st.dataframe(rows, hide_index=True, width="stretch")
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
    """All 3 boxes for one student, side by side. One call for W6."""
    factors = top_factors(details, passfail_model, reference, typical)
    changes = what_if(details, passfail_model, typical)
    sentences = describe(similar_passed(details, reference, typical), details)
    left, middle, right = st.columns(3)
    with left:
        risk_factors_box(factors)
    with middle:
        recommendations_box(changes)
    with right:
        similar_students_box(sentences)


def ranking_summary_cards(ranked):
    """Summary cards for the class overview: students, at risk (high), medium, low."""
    counts = ranked["risk"].value_counts()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Students", len(ranked))
    c2.metric("At risk (high)", int(counts.get("high", 0)))
    c3.metric("Medium risk", int(counts.get("medium", 0)))
    c4.metric("Low risk", int(counts.get("low", 0)))


def ranking_table(ranked):
    """The ranked class table, highest risk first."""
    table = ranked.copy()
    table.insert(0, "rank", range(1, len(table) + 1))
    table["risk"] = table["risk"].map(_RISK_ICONS)
    columns = {
        "rank": st.column_config.NumberColumn("#"),
        "student": st.column_config.TextColumn("Student"),
        "p_fail": st.column_config.ProgressColumn("Chance of failing", format="percent",
                                                  min_value=0.0, max_value=1.0),
        "risk": st.column_config.TextColumn("Risk"),
    }
    if "grade" in table.columns:
        columns["grade"] = st.column_config.NumberColumn("Predicted grade", format="%.1f / 20")
    st.dataframe(table, column_config=columns, hide_index=True, width="stretch")
