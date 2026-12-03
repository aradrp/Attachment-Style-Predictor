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
