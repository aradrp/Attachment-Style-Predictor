import json
from pathlib import Path

import numpy as np
import pytest

import norms

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def table():
    # Young people score 2, older people score 4 on anxiety. Avoidance is 3 for everybody.
    age = np.array([15] * 100 + [60] * 100)
    return norms.build(age, np.where(age < 18, 2.0, 4.0), np.full(200, 3.0))


@pytest.mark.parametrize("age, band", [(13, "13-17"), (17, "13-17"), (18, "18-24"), (34, "25-34"),
                                       (49, "35-49"), (80, "50-80"), (None, "all"), (12, "all"), (81, "all")])
def test_age_band_edges_and_fallback(age, band):
    assert norms.band_for(age) == band


def test_percentile_uses_mid_ranks_and_the_age_band(table):
    assert norms.percentile(table, "anxiety", 2.0) == 25
    assert norms.percentile(table, "anxiety", 4.0) == 75
    assert norms.percentile(table, "anxiety", 2.0, age=15) == 50
    assert norms.percentile(table, "avoidance", 3.0, age=60) == 50


def test_percentile_stays_between_1_and_99_for_extreme_estimates(table):
    assert norms.percentile(table, "anxiety", 0.4) == 1
    assert norms.percentile(table, "anxiety", 5.7) == 99


def test_empty_band_is_omitted_and_falls_back_to_everybody(table):
    assert "25-34" not in table
    assert norms.percentile(table, "anxiety", 2.0, age=30) == 25


def test_shipped_norms_cover_every_band_and_rise_with_the_score():
    shipped = json.loads((ROOT / "models/norms.json").read_text(encoding="utf-8"))
    assert shipped["all"]["n"] == 46409
    assert sum(v["n"] for k, v in shipped.items() if k != "all") == 46409
    for band in shipped.values():
        for dim in ("anxiety", "avoidance"):
            assert np.all(np.diff(band[dim]) >= 0)
    # Attachment anxiety falls with age, so the same score ranks higher among older people.
    assert norms.percentile(shipped, "anxiety", 3.0, 60) > norms.percentile(shipped, "anxiety", 3.0, 15) + 15
