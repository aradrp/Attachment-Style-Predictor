import re
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(not (ROOT / "models" / "ecr_lite.json").exists(),
                                reason="run train.py first")


@pytest.mark.parametrize("engine", ["gaussian", "irt"])
def test_app_loads_and_adaptive_flow_reaches_a_result(engine):
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
    assert not at.exception
    next(r for r in at.radio if r.label == "Adaptive engine").set_value(engine).run()
    next(b for b in at.button if b.label == "Start").click()
    at.run()
    for _ in range(40):                       # answer "Agree" until a result appears
        questions = [r for r in at.radio if r.key and r.key.startswith("ans_")]
        if not questions:
            break
        questions[0].set_value(4)
        next(b for b in at.button if b.label == "Next").click()
        at.run()
        assert not at.exception
    assert any("Most likely style" in s.value for s in at.subheader)
    next(b for b in at.button if b.label == "Start over").click().run()
    assert any(b.label == "Start" for b in at.button)


def test_persian_pilot_scores_and_exports_without_classifying():
    at = AppTest.from_file(str(ROOT / "app.py")).run()
    at.sidebar.radio[0].set_value("fa").run()
    questions = [r for r in at.radio if r.key and r.key.startswith("pilot_Q")]
    assert len(questions) == 36
    for radio in questions:
        radio.set_value(3)
    next(b for b in at.button if b.label == "محاسبهٔ نمره‌ها").click().run()
    assert not at.exception
    assert [metric.value for metric in at.metric] == ["3.00", "3.00"]
    assert at.get("download_button")
    assert not at.subheader
    assert list(at.session_state["pilot_result"].columns) == [f"Q{i}" for i in range(1, 37)]


def test_fixed_form_requires_every_answer_and_reports_scores():
    at = AppTest.from_file(str(ROOT / "app.py")).run()
    next(r for r in at.radio if r.label == "Test type").set_value("fixed").run()
    next(b for b in at.button if b.label == "Estimate my style").click().run()
    assert at.warning[0].value == "Please answer every statement."
    for radio in at.radio:
        if radio.key and radio.key.startswith("fixed_Q"):
            radio.set_value(4)
    next(b for b in at.button if b.label == "Estimate my style").click().run()
    assert not at.exception
    assert any("Most likely style" in s.value for s in at.subheader)


def open_app(language="en", mode=None):
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
    if language == "fa":
        at.sidebar.radio[0].set_value("fa").run()
    if mode:
        next(r for r in at.radio if r.label in ("Test type", "نوع آزمون")).set_value(mode).run()
    return at


def submit_fixed(at, value):
    for radio in at.radio:
        if radio.key and radio.key.startswith("fixed_Q"):
            radio.set_value(value(radio.key.removeprefix("fixed_")))
    next(b for b in at.button if b.label == "Estimate my style").click().run()
    assert not at.exception
    return at


def page_text(at):
    return "\n".join(e.value for kind in ("markdown", "caption", "info") for e in at.get(kind))


def test_result_leads_with_scores_and_percentiles_then_age_refines_them():
    # Agree with every anxiety statement, disagree with avoidance: a clear anxious profile.
    from model import ANXIETY, REVERSED
    at = submit_fixed(open_app(mode="fixed"),
                      lambda q: 5 if (q in ANXIETY) != (q in REVERSED) else 1)
    assert at.subheader[0].value.startswith("Most likely style: Anxious")
    text = page_text(at)
    assert re.search(r"Anxiety:\*\* Higher than about 9\d% of people who took this questionnaire online", text)
    assert "same answer" not in text
    at.number_input[0].set_value(60).run()          # the result survives the rerun
    assert at.subheader[0].value.startswith("Most likely style: Anxious")
    assert "people aged 50–80 who took" in page_text(at)


def test_near_cutoff_result_is_borderline_and_careless_answers_get_a_note():
    at = submit_fixed(open_app(mode="fixed"), lambda q: 3)
    assert at.subheader[0].value.startswith("Borderline: ")
    assert " or " in at.subheader[0].value
    assert "same answer" in page_text(at)


def test_persian_estimate_has_no_percentile():
    at = open_app("fa", "fixed")
    for radio in at.radio:
        if radio.key and radio.key.startswith("fixed_Q"):
            radio.set_value(4)
    next(b for b in at.button if b.label == "برآورد سبک دلبستگی").click().run()
    assert not at.exception
    assert at.subheader
    assert not at.number_input
    assert "شرکت‌کننده" not in page_text(at)


@pytest.mark.parametrize("language, button", [("en", "Show my map"), ("fa", "نمایش نقشه")])
def test_ecr_rs_scores_each_chosen_relationship_without_a_style(language, button):
    at = open_app(language, "ecr_rs")
    assert not [r for r in at.radio if r.key and r.key.startswith("rs_")]   # nothing chosen yet
    assert at.info
    at.multiselect[0].set_value(["father", "friend"]).run()
    radios = [r for r in at.radio if r.key and r.key.startswith("rs_")]
    assert len(radios) == 18
    next(b for b in at.button if b.label == button).click().run()
    assert at.warning[-1].value in ("Please answer every statement.", "لطفاً به همهٔ گزاره‌ها پاسخ دهید.")
    assert not at.dataframe
    for radio in [r for r in at.radio if r.key and r.key.startswith("rs_")]:
        _, target, item = radio.key.split("_")
        agree = item in ("RS1", "RS2", "RS3", "RS4")
        radio.set_value((5 if agree else 1) if target == "friend" else (1 if agree else 5))
    next(b for b in at.button if b.label == button).click().run()
    assert not at.exception
    assert at.dataframe[0].value.iloc[:, -2:].to_numpy().tolist() == [[5.0, 5.0], [1.0, 1.0]]
    assert not at.subheader and not at.number_input
    at.multiselect[0].set_value(["friend"]).run()   # a changed selection clears the old map
    assert not at.dataframe
