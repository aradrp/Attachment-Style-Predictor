"""Streamlit demo for fixed and adaptive ECR-Lite, ECR-RS and the Persian pilot."""

import json
from datetime import date
from pathlib import Path

import altair as alt
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from scipy.special import ndtr

import cat
import ecr_rs
import irt
import norms
import quality
import report_card
from model import ANXIETY, CLASSES, ITEMS, REVERSED, ThresholdModel, recode, subscale_scores
from ui_text import DESCRIPTIONS, LIKERT, STYLES, TEXT

BASE = Path(__file__).parent
PRECISE_SD = 0.3  # evaluated in reports/stopping_goals.json
st.set_page_config(page_title="ECR-Lite", page_icon="🧭")


@st.cache_resource
def load():
    bundle = json.loads((BASE / "models/ecr_lite.json").read_text(encoding="utf-8"))
    questions = [json.loads((BASE / "data" / filename).read_text(encoding="utf-8"))
                 for filename in ("questions.json", "questions.fa.json")]
    ordinal_path = BASE / "models/ecr_irt.json"
    ordinal = irt.ItemBank.load(ordinal_path) if ordinal_path.exists() else None
    return bundle, questions, ThresholdModel.from_dict(bundle["model"]), ordinal, norms.load()


def reset_quiz():
    for key in list(st.session_state):
        if key in {"test", "finish", "pilot_result"} or key.startswith(("ans_", "fixed_", "pilot_", "rs_")):
            del st.session_state[key]


bundle, question_banks, fixed_model, ordinal, reference = load()
locale = st.sidebar.radio("Language / زبان", ("en", "fa"),
                          format_func={"en": "English", "fa": "فارسی"}.get, on_change=reset_quiz)
language = int(locale == "fa")
questions = question_banks[language]


def t(key, **values):
    return TEXT[key][language].format(**values)


def answer_widget(statement, key):
    return st.radio(statement, range(1, 6), index=None, key=key,
                    format_func=lambda value: LIKERT[language][value - 1], horizontal=True)


def show_scores(anxiety, avoidance, heading, deviations=None):
    st.markdown(f"**{heading}**")
    for i, (column, dim, score) in enumerate(zip(st.columns(2), ("anxiety", "avoidance"), (anxiety, avoidance))):
        column.metric(t(dim), f"{score:.2f}")
        if deviations and deviations[i] >= 0.05:
            lo, hi = (min(max(score + sign * deviations[i], 1), 5) for sign in (-1, 1))
            column.caption(t("likely_range", lo=f"{lo:.1f}", hi=f"{hi:.1f}"))


def show_percentiles(scores):
    """English only: the reference sample answered the English questionnaire."""
    age = st.number_input(t("age"), 13, 80, value=None, step=1, key="age", help=t("age_help"))
    band = norms.group_for(reference, age)
    group = t("everyone") if band == "all" else t("aged", band=band.replace("-", "–"))
    for dim, (score, deviation) in scores.items():
        p, lo, hi = (norms.percentile(reference, dim, value, age)
                     for value in (score, score - deviation, score + deviation))
        span = t("percentile_span", lo=lo, hi=hi) if hi > lo else ""
        st.markdown(t("percentile", dim=t(dim), p=p, group=group, span=span))


def ecr_dimension(item):
    return "anxiety" if item in ANXIETY else "avoidance"


def careless_note(answers, reversed_items=REVERSED, dimension=ecr_dimension):
    if quality.is_careless(answers, reversed_items, dimension):
        st.info(t("careless"))


def save_and_compare(instrument, scores, names, summary=""):
    card = report_card.create(instrument, locale, scores, date.today())
    with st.expander(t("card_heading")):
        st.write(t("card_intro"))
        page = report_card.render(card, {
            "title": t("card_title"), "headers": ["", t("anxiety"), t("avoidance")], "rows": names,
            "range": t("likely_range", lo="{lo:.1f}", hi="{hi:.1f}"), "summary": summary, "note": t("card_note")})
        st.download_button(t("card_download"), page, f"ecr-lite-{card['date']}.html", mime="text/html")
        upload = st.file_uploader(t("card_upload"), type="html", key="card_upload", max_upload_size=1)
        if upload is None:
            return
        try:
            earlier = report_card.parse(upload.getvalue())
        except ValueError:
            st.error(t("card_bad_file"))
            return
        try:
            rows = report_card.compare(earlier, card)
        except ValueError:
            st.error(t("card_mismatch"))
            return
        st.markdown(f"**{t('card_since', day=earlier['date'])}**")
        several = len(card["scores"]) > 1
        table = pd.DataFrame([{t("score_name"): f"{names[row['key']]} · {t(row['dimension'])}" if several
                               else t(row["dimension"]),
                               t("before"): f"{row['before']:.2f}", t("after"): f"{row['after']:.2f}",
                               t("change"): f"{row['change']:+.2f}"} for row in rows])
        st.dataframe(table, hide_index=True, width="stretch")
        for row in rows:
            if row["beyond_noise"] is not None:
                st.markdown(t("beyond_noise" if row["beyond_noise"] else "within_noise", dim=t(row["dimension"])))
        if rows[0]["beyond_noise"] is None:
            st.caption(t("no_verdict"))


def show_result(anxiety, avoidance, probabilities, cuts, n, certainty, answers):
    if language:
        st.warning(t("preview_warning"))
    careless_note(answers)
    show_scores(anxiety[0], avoidance[0], t("estimated"), (anxiety[1], avoidance[1]))
    if not language:
        show_percentiles({"anxiety": anxiety, "avoidance": avoidance})

    labels = [STYLES[style][language] for style in CLASSES]
    first, second = probabilities.argsort()[::-1][:2]
    if certainty < 0.8:
        summary = t("borderline", first=labels[first], second=labels[second])
        st.subheader(summary)
        st.write(t("uncertain"))
        for i in (first, second):
            st.markdown(f"**{labels[i]}:** {DESCRIPTIONS[CLASSES[i]][language]}")
    else:
        summary = t("result", style=labels[first], p=probabilities[first])
        st.subheader(summary)
        st.write(DESCRIPTIONS[CLASSES[first]][language])
    st.caption(t("based_on", n=n))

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
    save_and_compare("ecr", {"general": {"anxiety": anxiety, "avoidance": avoidance}},
                     {"general": t("card_general")}, summary)


def adaptive_mode():
    ss = st.session_state
    engines = ("gaussian", "irt") if ordinal is not None else ("gaussian",)
    engine = st.radio(t("engine"), engines, format_func=t, horizontal=True, on_change=reset_quiz)
    if "test" not in ss:
        st.write(t("adaptive_intro"))
        goal = st.radio(t("goal"), ("precise", "quick"), format_func=t, horizontal=True)
        st.caption(t(f"{goal}_help"))
        levels = {"80%": 0.8, "90%": 0.9, "95%": 0.95}
        confidence = levels[st.select_slider(t("precision"), options=list(levels), value="90%")]
        if st.button(t("start")):
            max_sd = PRECISE_SD if goal == "precise" else None
            ss.test = (irt.AdaptiveTest(ordinal, confidence, max_sd=max_sd) if engine == "irt"
                       else cat.AdaptiveTest(bundle["cat"], confidence, max_sd=max_sd))
            ss.finish = False
            st.rerun()
        return

    test = ss.test
    if test.done or ss.finish:
        result = test.result()
        cuts = ordinal.cuts if engine == "irt" else (test.cut["a"], test.cut["v"])
        show_result(result["anxiety"], result["avoidance"], result["proba"], cuts,
                    result["n_items"], test.certainty(), [(q, test.answers[q]) for q in test.asked])
        st.button(t("restart"), on_click=reset_quiz)
        return

    item = test.next_item()
    n = len(test.asked)
    certainty = test.certainty()
    if test.max_sd is not None and certainty >= test.confidence:
        narrowing = min(test.max_sd / max(test.deviations()), 1.0)
        st.progress(narrowing, text=t("narrowing", p=narrowing))
    else:
        st.progress(certainty, text=t("certainty", p=certainty))
    with st.form(f"adaptive_{n}"):
        st.markdown(f"**{t('question', n=n + 1)}**")
        value = answer_widget(questions[item], f"ans_{item}")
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
        answers = {item: answer_widget(questions[item], f"fixed_{item}") for item in items}
        submitted = st.form_submit_button(t("estimate"))
    if submitted:
        if None in answers.values():
            st.session_state.pop("fixed_result", None)
            st.warning(t("answer_all"))
        else:
            st.session_state.fixed_result = answers
    if "fixed_result" not in st.session_state:
        return
    answers = st.session_state.fixed_result
    values = recode(pd.DataFrame([answers])[bundle["items"]])
    a, v = (float(score[0]) for score in fixed_model.scores(values))
    cuts = (fixed_model.med_a, fixed_model.med_v)
    sa, sv = fixed_model.sa, fixed_model.sv
    certainty = min(ndtr(abs(a - cuts[0]) / max(sa, 1e-12)), ndtr(abs(v - cuts[1]) / max(sv, 1e-12)))
    show_result((a, sa), (v, sv), fixed_model.predict_proba(values)[0], cuts, len(items), certainty,
                list(answers.items()))


def persian_pilot():
    st.write(t("pilot_intro"))
    with st.form("pilot_form"):
        answers = {item: answer_widget(questions[item], f"pilot_{item}") for item in ITEMS}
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
        careless_note([(item, raw[item].iloc[0]) for item in ITEMS])
        show_scores(anxiety, avoidance, t("pilot_scores"))
        st.caption(t("download_note"))
        st.download_button(t("download"), raw.to_csv(index=False), "ecr-fa.local.csv", mime="text/csv")
        save_and_compare("ecr", {"general": {"anxiety": (anxiety, 0), "avoidance": (avoidance, 0)}},
                         {"general": t("card_general")})


def relationship_chart(table):
    dims = t("avoidance"), t("anxiety")
    # Relationships with equal scores share one point, so their names share one label.
    points = table.groupby(list(dims), as_index=False)[t("rs_target")].agg("، ".join if language else ", ".join)
    axes = [alt.X, alt.Y]
    base = alt.Chart(points).encode(
        *[axis(field=dim, type="quantitative", title=dim, scale=alt.Scale(domain=[0.8, 5.2], nice=False),
               axis=alt.Axis(values=[1, 2, 3, 4, 5], format="d")) for axis, dim in zip(axes, dims)],
        tooltip=[alt.Tooltip(field=t("rs_target"), type="nominal"),
                 *[alt.Tooltip(field=dim, type="quantitative", format=".2f") for dim in dims]])
    # One mid-gray stays readable on both themes, also when the theme changes without a rerun.
    labels = base.mark_text(dy=-16, fontSize=14, fontWeight="bold", color="#7a7a7a").encode(text=alt.Text(field=t("rs_target"), type="nominal"))
    return (base.mark_circle(size=180, opacity=1, color="#2a78d6") + labels).properties(height=420)


def relationship_mode():
    bank = ecr_rs.load_bank(locale)
    names = {target: bank["targets"][target]["name"] for target in ecr_rs.TARGETS}
    st.write(t("rs_intro"))
    chosen = st.multiselect(t("rs_choose"), ecr_rs.TARGETS, format_func=names.get, key="rs_targets",
                            placeholder=t("rs_choose"), on_change=lambda: st.session_state.pop("rs_result", None))
    if not chosen:
        st.info(t("rs_prompt"))
        return
    chosen = [target for target in ecr_rs.TARGETS if target in chosen]
    with st.form("rs_form"):
        answers = {}
        for target in chosen:
            st.markdown(f"#### {names[target]}")
            st.write(bank["targets"][target]["intro"])
            answers[target] = {item: answer_widget(statement, f"rs_{target}_{item}")
                               for item, statement in bank["items"].items()}
        submitted = st.form_submit_button(t("rs_submit"))
    if submitted:
        if any(value is None for given in answers.values() for value in given.values()):
            st.session_state.pop("rs_result", None)
            st.warning(t("answer_all"))
        else:
            st.session_state.rs_result = answers
    if "rs_result" not in st.session_state:
        return
    result = st.session_state.rs_result
    careless_note([pair for given in result.values() for pair in given.items()],
                  ecr_rs.REVERSED, ecr_rs.dimension)
    table = pd.DataFrame([(names[target], *ecr_rs.score(given)) for target, given in result.items()],
                         columns=[t("rs_target"), t("anxiety"), t("avoidance")])
    st.markdown(f"**{t('rs_result')}**")
    st.altair_chart(relationship_chart(table), width="stretch")
    st.dataframe(table, hide_index=True, width="stretch",
                 column_config={t(dim): st.column_config.NumberColumn(format="%.2f")
                                for dim in ("anxiety", "avoidance")})
    st.caption(t("rs_explanation"))
    scores = {target: ecr_rs.score(given) for target, given in result.items()}
    save_and_compare("ecr_rs", {target: {"anxiety": (a, 0), "avoidance": (v, 0)} for target, (a, v) in scores.items()},
                     names)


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
modes = ("persian_pilot", "adaptive", "fixed", "ecr_rs") if language else ("adaptive", "fixed", "ecr_rs")
mode = st.radio(t("type"), modes, format_func=lambda key: t(key, n=bundle["k"]),
                horizontal=True, on_change=reset_quiz)
if mode == "persian_pilot":
    persian_pilot()
elif mode == "adaptive":
    adaptive_mode()
elif mode == "ecr_rs":
    relationship_mode()
else:
    fixed_mode()
