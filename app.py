"""Streamlit demo for fixed and adaptive ECR-Lite and the Persian pilot."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from scipy.special import ndtr

import cat
import irt
from model import CLASSES, ITEMS, ThresholdModel, recode, subscale_scores
from ui_text import DESCRIPTIONS, LIKERT, STYLES, TEXT

BASE = Path(__file__).parent
st.set_page_config(page_title="ECR-Lite", page_icon="🧭")


@st.cache_resource
def load():
    bundle = json.loads((BASE / "models/ecr_lite.json").read_text(encoding="utf-8"))
    questions = [json.loads((BASE / "data" / filename).read_text(encoding="utf-8"))
                 for filename in ("questions.json", "questions.fa.json")]
    ordinal_path = BASE / "models/ecr_irt.json"
    ordinal = irt.ItemBank.load(ordinal_path) if ordinal_path.exists() else None
    return bundle, questions, ThresholdModel.from_dict(bundle["model"]), ordinal


def reset_quiz():
    for key in list(st.session_state):
        if key in {"test", "finish", "pilot_result"} or key.startswith(("ans_", "fixed_", "pilot_")):
            del st.session_state[key]


bundle, question_banks, fixed_model, ordinal = load()
locale = st.sidebar.radio("Language / زبان", ("en", "fa"),
                          format_func={"en": "English", "fa": "فارسی"}.get, on_change=reset_quiz)
language = int(locale == "fa")
questions = question_banks[language]


def t(key, **values):
    return TEXT[key][language].format(**values)


def answer_widget(item, key):
    return st.radio(questions[item], range(1, 6), index=None, key=key,
                    format_func=lambda value: LIKERT[language][value - 1], horizontal=True)


def show_scores(anxiety, avoidance, heading):
    st.markdown(f"**{heading}**")
    col_a, col_v = st.columns(2)
    col_a.metric(t("anxiety"), f"{anxiety:.2f}")
    col_v.metric(t("avoidance"), f"{avoidance:.2f}")


def show_result(anxiety, avoidance, probabilities, cuts, n, certainty):
    if language:
        st.warning(t("preview_warning"))
    labels = [STYLES[style][language] for style in CLASSES]
    best = int(probabilities.argmax())
    st.subheader(t("result", style=labels[best], p=probabilities[best]))
    st.write(DESCRIPTIONS[CLASSES[best]][language])
    st.caption(t("based_on", n=n))
    if certainty < 0.8:
        st.warning(t("uncertain"))
    show_scores(anxiety[0], avoidance[0], t("estimated"))

    if language:
        for label, probability in zip(labels, probabilities):
            st.progress(float(probability), text=f"{label} · {probability:.0%}")
    else:
        st.bar_chart(pd.Series(probabilities, index=labels))
        fig, ax = plt.subplots(figsize=(4.5, 4.5))
        ax.axvline(cuts[1], color="gray", ls="--")
        ax.axhline(cuts[0], color="gray", ls="--")
        ax.errorbar([avoidance[0]], [anxiety[0]], xerr=[avoidance[1]], yerr=[anxiety[1]],
                    fmt="o", color="crimson", capsize=4)
        ax.set(xlim=(1, 5), ylim=(1, 5), xlabel="Estimated avoidance", ylabel="Estimated anxiety")
        st.caption("Dashed lines mark the score cut-offs. Error bars show one standard deviation.")
        st.pyplot(fig)
        plt.close(fig)
    st.caption(t("explanation"))


def adaptive_mode():
    ss = st.session_state
    engines = ("gaussian", "irt") if ordinal is not None else ("gaussian",)
    engine = st.radio(t("engine"), engines, format_func=t, horizontal=True, on_change=reset_quiz)
    if "test" not in ss:
        st.write(t("adaptive_intro"))
        levels = {"80%": 0.8, "90%": 0.9, "95%": 0.95}
        confidence = levels[st.select_slider(t("precision"), options=list(levels), value="90%")]
        if st.button(t("start")):
            ss.test = (irt.AdaptiveTest(ordinal, confidence) if engine == "irt"
                       else cat.AdaptiveTest(bundle["cat"], confidence))
            ss.finish = False
            st.rerun()
        return

    test = ss.test
    if test.done or ss.finish:
        result = test.result()
        cuts = ordinal.cuts if engine == "irt" else (test.cut["a"], test.cut["v"])
        show_result(result["anxiety"], result["avoidance"], result["proba"], cuts,
                    result["n_items"], test.certainty())
        st.button(t("restart"), on_click=reset_quiz)
        return

    item = test.next_item()
    n = len(test.asked)
    certainty = test.certainty()
    st.progress(certainty, text=t("certainty", p=certainty))
    with st.form(f"adaptive_{n}"):
        st.markdown(f"**{t('question', n=n + 1)}**")
        value = answer_widget(item, f"ans_{item}")
        next_col, finish_col = st.columns(2)
        advance = next_col.form_submit_button(t("next"))
        finish = n >= test.min_items and finish_col.form_submit_button(t("finish"))

    if advance or finish:
        if advance and value is None:
            st.warning(t("answer"))
            return
        if value is not None:
            test.answer(item, value)
        ss.finish = finish
        st.rerun()


def fixed_mode():
    items = sorted(bundle["items"], key=lambda item: int(item[1:]))
    st.write(t("fixed_intro", n=len(items)))
    with st.form("fixed_form"):
        answers = {item: answer_widget(item, f"fixed_{item}") for item in items}
        submitted = st.form_submit_button(t("estimate"))
    if submitted:
        if None in answers.values():
            st.warning(t("answer_all"))
            return
        values = recode(pd.DataFrame([answers])[bundle["items"]])
        a, v = (float(score[0]) for score in fixed_model.scores(values))
        cuts = (fixed_model.med_a, fixed_model.med_v)
        sa, sv = fixed_model.sa, fixed_model.sv
        certainty = min(ndtr(abs(a - cuts[0]) / max(sa, 1e-12)), ndtr(abs(v - cuts[1]) / max(sv, 1e-12)))
        show_result((a, sa), (v, sv), fixed_model.predict_proba(values)[0], cuts, len(items), certainty)


def persian_pilot():
    st.write(t("pilot_intro"))
    with st.form("pilot_form"):
        answers = {item: answer_widget(item, f"pilot_{item}") for item in ITEMS}
        submitted = st.form_submit_button(t("score"))
    if submitted:
        if None in answers.values():
            st.session_state.pop("pilot_result", None)
            st.warning(t("answer_all"))
        else:
            st.session_state.pilot_result = pd.DataFrame([answers], columns=ITEMS)
    if "pilot_result" in st.session_state:
        raw = st.session_state.pilot_result
        anxiety, avoidance = (float(value[0]) for value in subscale_scores(recode(raw)))
        show_scores(anxiety, avoidance, t("pilot_scores"))
        st.caption(t("download_note"))
        st.download_button(t("download"), raw.to_csv(index=False), "ecr-fa.local.csv", mime="text/csv")


if language:
    st.markdown("<style>:is([data-testid='stMain'],[data-testid='stAppViewBlockContainer']) "
                "{direction:rtl;text-align:right}"
                ":is([data-testid='stMain'],[data-testid='stAppViewBlockContainer']) :is(h1,h2,h3,p,label,button) "
                "{font-family:Tahoma,'Segoe UI',sans-serif;text-align:right}</style>",
                unsafe_allow_html=True)
st.title(t("title"))
st.caption(t("privacy"))
if language:
    st.warning(t("pilot_warning"))
modes = ("persian_pilot", "adaptive", "fixed") if language else ("adaptive", "fixed")
mode = st.radio(t("type"), modes, format_func=lambda key: t(key, n=bundle["k"]),
                horizontal=True, on_change=reset_quiz)
if mode == "persian_pilot":
    persian_pilot()
elif mode == "adaptive":
    adaptive_mode()
else:
    fixed_mode()
