import json
from datetime import date
from pathlib import Path

import pytest

import report_card as rc

ROOT = Path(__file__).resolve().parents[1]
COPY = {"title": "My <result>", "headers": ["", "Anxiety", "Avoidance"], "rows": {"general": "ECR"},
        "range": "likely range {lo:.1f} to {hi:.1f}", "summary": "Borderline", "note": "Not a diagnosis."}


def card(anxiety=3.0, avoidance=2.0, sd=0.2, instrument="ecr", language="en", key="general", day=date(2026, 12, 1)):
    return rc.create(instrument, language, {key: {"anxiety": (anxiety, sd), "avoidance": (avoidance, sd)}}, day)


def test_file_is_readable_and_reads_back_unchanged():
    original = card(language="fa")
    page = rc.render(original, COPY)
    assert "3.00" in page and "likely range 2.8 to 3.2" in page and 'dir="rtl"' in page
    assert "My &lt;result&gt;" in page and "<result>" not in page
    assert rc.parse(page.encode("utf-8")) == original


def test_file_holds_scores_but_no_answers():
    assert set(card()) == {"format", "version", "date", "instrument", "language", "scores"}


@pytest.mark.parametrize("change", [
    {"version": 2}, {"instrument": "other"}, {"language": "xx"}, {"date": "yesterday"}, {"scores": {}},
    {"scores": {"general": {"anxiety": [9, 0.1], "avoidance": [2, 0.1]}}},
    {"scores": {"general": {"anxiety": [3, -1], "avoidance": [2, 0.1]}}},
    {"scores": {"general": {"anxiety": ["3", 0.1], "avoidance": [2, 0.1]}}},
    {"scores": {"general": {"anxiety": [float("nan"), 0.1], "avoidance": [2, 0.1]}}},
    {"scores": {"general": {"anxiety": [10 ** 400, 0.1], "avoidance": [2, 0.1]}}},
    {"scores": {"general": {"anxiety": [True, 0.1], "avoidance": [2, 0.1]}}},
    {"scores": {"mother": {"anxiety": [3, 0.1], "avoidance": [2, 0.1]}}}, {"scores": [1]}])
def test_damaged_files_are_rejected(change):
    page = f'<script type="application/json" id="{rc.FORMAT}">{json.dumps({**card(), **change})}</script>'
    with pytest.raises(ValueError):
        rc.parse(page.encode())


@pytest.mark.parametrize("data", [b"", b"hello", b"\xff\xfe\x00", b"x" * (rc.MAX_BYTES + 1),
                                  f'<script type="application/json" id="{rc.FORMAT}">[</script>'.encode(),
                                  f'<script type="application/json" id="{rc.FORMAT}">[]</script>'.encode(),
                                  f'<script type="application/json" id="{rc.FORMAT}">{"[" * 99999}</script>'.encode()])
def test_other_files_are_rejected(data):
    with pytest.raises(ValueError):
        rc.parse(data)


def test_small_changes_count_as_noise_and_large_ones_do_not():
    rows = rc.compare(card(3.0, 2.0), card(3.4, 4.0))
    assert [(r["dimension"], round(r["change"], 2), r["beyond_noise"]) for r in rows] == [
        ("anxiety", 0.4, False), ("avoidance", 2.0, True)]


def test_wider_ranges_need_a_larger_change():
    assert rc.compare(card(2.0, sd=0.0), card(2.8, sd=0.0))[0]["beyond_noise"]
    assert not rc.compare(card(2.0, sd=0.4), card(2.8, sd=0.4))[0]["beyond_noise"]


def test_no_verdict_without_a_validated_error_estimate():
    persian = rc.compare(card(1, language="fa"), card(5, language="fa"))
    relationship = rc.compare(card(1, instrument="ecr_rs", key="mother"), card(5, instrument="ecr_rs", key="mother"))
    assert persian[0]["beyond_noise"] is None and relationship[0]["beyond_noise"] is None


def test_only_matching_tests_are_compared():
    with pytest.raises(ValueError):
        rc.compare(card(), card(language="fa"))
    with pytest.raises(ValueError):
        rc.compare(card(instrument="ecr_rs", key="mother"), card(instrument="ecr_rs", key="father"))


def test_measurement_error_matches_the_reliability_report():
    report = json.loads((ROOT / "reports/reliability.json").read_text(encoding="utf-8"))
    published = report["split_half"]["standard_error_of_measurement"]
    assert rc.MEASUREMENT_ERROR == pytest.approx(published, abs=0.005)


def test_published_false_alarm_rate_is_near_five_percent():
    report = json.loads((ROOT / "reports/reliability.json").read_text(encoding="utf-8"))
    unchanged = report["change_rule"]["flagged_by_trait_shift"]["0.0"]
    assert all(0.03 < rate < 0.07 for form in unchanged.values() for rate in form.values())
