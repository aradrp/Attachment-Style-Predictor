"""Streamlit demo: answer a few questions -> predicted attachment style."""
import json

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from model import CLASSES, recode  # noqa: F401  (ThresholdModel must be importable to unpickle)

st.set_page_config(page_title="ECR-Lite", page_icon="🧭")

DESCRIPTIONS = {
    "secure": "Comfortable with closeness and with independence; low worry about rejection.",
    "anxious": "Craves closeness and reassurance; tends to worry about the partner's availability.",
    "avoidant": "Values self-reliance; tends to feel uneasy with too much closeness or dependence.",
    "fearful-avoidant": "Wants closeness but fears it; high worry about rejection and high discomfort with intimacy.",
}
LIKERT = {1: "Strongly disagree", 2: "Disagree", 3: "Neutral", 4: "Agree", 5: "Strongly agree"}


@st.cache_resource
def load():
    bundle = joblib.load("models/ecr_lite.joblib")
    questions = json.load(open("data/questions.json"))
    return bundle, questions


bundle, questions = load()
items = sorted(bundle["items"], key=lambda q: int(q[1:]))

st.title("🧭 ECR-Lite: attachment style estimator")
st.caption(f"Answer {len(items)} statements about close romantic relationships. "
           "This is a research demo, not a diagnosis.")

with st.form("quiz"):
    answers = {}
    for q in items:
        answers[q] = st.radio(questions[q], list(LIKERT), format_func=LIKERT.get,
                              horizontal=True, index=None, key=q)
    submitted = st.form_submit_button("Estimate my style")

if submitted:
    if any(v is None for v in answers.values()):
        st.warning("Please answer every statement.")
        st.stop()
    X = recode(pd.DataFrame([answers])[bundle["items"]])
    model = bundle["model"]
    proba = model.predict_proba(X)[0]
    anx, avo = (float(s[0]) for s in model.scores(X))
    best = int(proba.argmax())

    st.subheader(f"Most likely style: {CLASSES[best].title()} ({proba[best]:.0%})")
    st.write(DESCRIPTIONS[CLASSES[best]])
    st.bar_chart(pd.Series(proba, index=[c.title() for c in CLASSES]))

    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    ax.axvline(bundle["med_v"], c="gray", ls="--"); ax.axhline(bundle["med_a"], c="gray", ls="--")
    ax.scatter([avo], [anx], s=120, c="crimson", zorder=3)
    ax.set_xlim(1, 5); ax.set_ylim(1, 5)
    ax.set_xlabel("Estimated avoidance (1-5)"); ax.set_ylabel("Estimated anxiety (1-5)")
    for (x, y, t) in [(1.1, 1.15, "Secure"), (1.1, 4.8, "Anxious"),
                      (3.4, 1.15, "Avoidant"), (3.4, 4.8, "Fearful-avoidant")]:
        ax.text(x, y, t, color="gray")
    st.pyplot(fig)
    st.caption("Styles are cut-offs on two continuous dimensions. Being near a dashed line "
               "means the estimate is uncertain. Attachment styles can change over time.")
