from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(not (ROOT / "models" / "ecr_lite.json").exists(),
                                reason="run train.py first")


def test_app_loads_and_adaptive_flow_reaches_a_result():
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
    assert not at.exception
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
