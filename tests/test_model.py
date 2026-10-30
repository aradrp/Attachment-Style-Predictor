import numpy as np
import pandas as pd

from model import ANXIETY, AVOID, ITEMS, REVERSED, ThresholdModel, recode, to_label


def test_item_partition():
    assert len(ITEMS) == 36 and len(ANXIETY) == 18 and len(AVOID) == 18
    assert set(ANXIETY).isdisjoint(AVOID) and set(ANXIETY) | set(AVOID) == set(ITEMS)


def test_recode_flips_only_reversed_items():
    X = pd.DataFrame([[1] * 36], columns=ITEMS)
    R = recode(X)
    for q in ITEMS:
        assert R[q].iloc[0] == (5 if q in REVERSED else 1)
    assert (X.values == 1).all()  # input is not mutated


def test_to_label_quadrants():
    # (anxiety, avoidance) vs cut-offs (3, 3): secure, anxious, avoidant, fearful
    y = to_label([2, 4, 2, 4], [2, 2, 4, 4], 3, 3)
    assert y.tolist() == [0, 1, 2, 3]


def test_threshold_model_roundtrip_and_probabilities(synthetic):
    d = synthetic
    items = ITEMS[:12]
    m = ThresholdModel(d["med_a"], d["med_v"]).fit(d["recoded"][items], d["anx"], d["avo"])
    m2 = ThresholdModel.from_dict(m.to_dict())
    p1, p2 = m.predict_proba(d["recoded"][items]), m2.predict_proba(d["recoded"][items])
    assert np.allclose(p1, p2)
    assert np.allclose(p1.sum(1), 1)
    assert ((p1 >= 0) & (p1 <= 1)).all()
