import numpy as np
import pytest

import cat
from model import ITEMS, REVERSED, to_label


@pytest.fixture(scope="module")
def params(synthetic):
    d = synthetic
    return cat.fit_params(d["recoded"].values, d["med_a"], d["med_v"])


def test_answering_everything_recovers_the_true_scores(synthetic, params):
    d = synthetic
    t = cat.AdaptiveTest(params, confidence=1.0)
    for q in ITEMS:
        t.answer(q, int(d["raw"][0, ITEMS.index(q)]))
    post = t.posterior()
    assert post["a"][0] == pytest.approx(d["anx"][0], abs=1e-6)
    assert post["v"][0] == pytest.approx(d["avo"][0], abs=1e-6)
    assert post["a"][1] < 1e-3 and post["v"][1] < 1e-3


def test_reverse_keyed_answers_are_recoded(params):
    q = sorted(REVERSED)[0]
    t = cat.AdaptiveTest(params)
    t.answer(q, 5)
    assert t.mu[ITEMS.index(q)] == 1          # raw 5 on a reversed item -> 1


def test_never_repeats_items_and_stops(synthetic, params):
    d = synthetic
    t = cat.AdaptiveTest(params, confidence=0.95)
    while not t.done:
        q = t.next_item()
        assert q is not None and q not in t.asked
        t.answer(q, int(d["raw"][1, ITEMS.index(q)]))
    assert 4 <= len(t.asked) <= 36
    assert t.result()["proba"].sum() == pytest.approx(1)


def test_extreme_respondents_need_fewer_questions(synthetic, params):
    d = synthetic
    order = np.argsort(np.abs(d["anx"] - d["med_a"]) + np.abs(d["avo"] - d["med_v"]))
    near, far = d["raw"][order[:100]], d["raw"][order[-100:]]
    n_near = cat.simulate(params, near, 0.95)[1].mean()
    n_far = cat.simulate(params, far, 0.95)[1].mean()
    assert n_far < n_near


def test_adaptive_beats_chance_and_is_shorter_than_full_test(synthetic, params):
    d = synthetic
    y = to_label(d["anx"], d["avo"], d["med_a"], d["med_v"])
    sel = slice(0, 400)
    pred, used, proba = cat.simulate(params, d["raw"][sel], 0.9)
    assert (pred == y[sel]).mean() > 0.85
    assert used.mean() < 20
    assert np.allclose(proba.sum(1), 1)
