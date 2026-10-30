"""Streamlit demo: answer a few questions -> estimated attachment style.

Two modes:
  * Adaptive (recommended): the next question depends on previous answers and the test
    stops when the result is clear (typically 5-12 questions).
  * Fixed: the same 12 pre-selected questions for everybody.
Nothing you answer is stored or sent anywhere.
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from scipy.stats import norm

import cat
from model import CLASSES, ThresholdModel, recode

BASE = Path(__file__).parent
st.set_page_config(page_title="ECR-Lite", page_icon="🧭")

DESCRIPTIONS = {
    "secure": "Comfortable with closeness and with independence; low worry about rejection.",
    "anxious": "Craves closeness and reassurance; tends to worry about the partner's availability.",
    "avoidant": "Values self-reliance; tends to feel uneasy with too much closeness or dependence.",
    "fearful-avoidant": "Wants closeness but fears it; high worry about rejection and high discomfort with intimacy.",
}
LIKERT = {1: "Strongly disagree", 2: "Disagree", 3: "Neutral", 4: "Agree", 5: "Strongly agree"}
PRECISION = {0.8: "Quick (~6 questions)", 0.9: "Balanced (~9 questions)", 0.95: "Precise (~11 questions)"}


@st.cache_resource
def load():
    bundle = json.loads((BASE / "models" / "ecr_lite.json").read_text())
    questions = json.loads((BASE / "data" / "questions.json").read_text())
    model = ThresholdModel.from_dict(bundle["model"])
    c = bundle["cat"]
    params = {"mu": np.array(c["mu"]), "cov": np.array(c["cov"]),
              "med_a": c["med_a"], "med_v": c["med_v"]}
    return bundle, questions, model, params


bundle, questions, model, cat_params = load()


def show_result(anx, avo, proba, cuts, n_questions):
    """anx / avo are (estimate, sd) tuples on the 1-5 scale."""
    best = int(np.argmax(proba))
    st.subheader(f"Most likely style: {CLASSES[best].title()} ({proba[best]:.0%})")
    st.write(DESCRIPTIONS[CLASSES[best]])
    st.caption(f"Based on {n_questions} questions.")

    p_side = min(norm.cdf(abs(anx[0] - cuts[0]) / anx[1]), norm.cdf(abs(avo[0] - cuts[1]) / avo[1]))
    if p_side < 0.8:
        st.warning("You are close to a cut-off on at least one dimension, so this result is "
                   "uncertain - treat it as a position on a continuum rather than a category. "
                   "Adaptive mode with a higher precision setting asks more questions to firm this up.")

    st.bar_chart(pd.Series(proba, index=[c.title() for c in CLASSES]))

    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    ax.axvline(cuts[1], c="gray", ls="--"); ax.axhline(cuts[0], c="gray", ls="--")
    ax.errorbar([avo[0]], [anx[0]], xerr=[avo[1]], yerr=[anx[1]], fmt="o", ms=10, c="crimson",
                capsize=4, zorder=3)
    ax.set_xlim(1, 5); ax.set_ylim(1, 5)
    ax.set_xlabel("Estimated avoidance (1-5)"); ax.set_ylabel("Estimated anxiety (1-5)")
    for (x, y, t) in [(1.1, 1.15, "Secure"), (1.1, 4.8, "Anxious"),
                      (3.4, 1.15, "Avoidant"), (3.4, 4.8, "Fearful-avoidant")]:
        ax.text(x, y, t, color="gray")
    st.pyplot(fig)
    st.caption("Styles are cut-offs on two continuous dimensions; the bars show the uncertainty of "
               "your estimate. Being near a dashed line means the category is uncertain. "
               "Attachment styles can change over time. This is a research demo, not a diagnosis.")


def reset_adaptive():
    for k in list(st.session_state.keys()):
        if k in ("test", "finish") or k.startswith("ans_"):
            del st.session_state[k]


def adaptive_mode():
    ss = st.session_state
    if "test" not in ss:
        st.write("Each next question is chosen from your previous answers, and the test stops "
                 "as soon as the result is clear.")
        conf = st.select_slider("Precision", options=list(PRECISION), value=0.9,
                                format_func=PRECISION.get)
        if st.button("Start"):
            ss.test, ss.finish = cat.AdaptiveTest(cat_params, confidence=conf), False
            st.rerun()
        return

    t = ss.test
    q = None if (t.done or ss.finish) else t.next_item()
    if q is None:
        r = t.result()
        show_result(r["anxiety"], r["avoidance"], r["proba"],
                    (cat_params["med_a"], cat_params["med_v"]), r["n_items"])
        if st.button("Start over"):
            reset_adaptive(); st.rerun()
        return

    n = len(t.asked)
    st.progress(float(t.certainty()), text=f"Certainty so far: {t.certainty():.0%}")
    with st.form(f"form_{n}"):
        st.markdown(f"**Question {n + 1}**")
        val = st.radio(questions[q], list(LIKERT), format_func=LIKERT.get, horizontal=True,
                       index=None, key=f"ans_{q}")
        c1, c2 = st.columns(2)
        nxt = c1.form_submit_button("Next")
        fin = c2.form_submit_button("Finish now") if n >= t.min_items else False
    if nxt or fin:
        if val is not None:
            t.answer(q, val)
        elif nxt:
            st.warning("Please choose an answer."); return
        if fin:
            ss.finish = True
        st.rerun()


def fixed_mode():
    items = sorted(bundle["items"], key=lambda q: int(q[1:]))
    st.write(f"The same {len(items)} statements for everybody.")
    with st.form("quiz"):
        answers = {q: st.radio(questions[q], list(LIKERT), format_func=LIKERT.get, horizontal=True,
                               index=None, key=f"fixed_{q}") for q in items}
        submitted = st.form_submit_button("Estimate my style")
    if submitted:
        if any(v is None for v in answers.values()):
            st.warning("Please answer every statement."); st.stop()
        X = recode(pd.DataFrame([answers])[bundle["items"]])
        a, v = (float(s[0]) for s in model.scores(X))
        show_result((a, model.sa), (v, model.sv), model.predict_proba(X)[0],
                    (model.med_a, model.med_v), len(items))


st.title("🧭 ECR-Lite: attachment style estimator")
st.caption("A research demo, not a diagnosis. Your answers are not stored.")
mode = st.radio("Test type", ["Adaptive (recommended)", f"Fixed ({bundle['k']} questions)"],
                horizontal=True)
adaptive_mode() if mode.startswith("Adaptive") else fixed_mode()
