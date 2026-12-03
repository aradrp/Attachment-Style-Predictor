import numpy as np
import pytest

import cat
import irt
from evaluate import ECR_S, read_responses
from model import ANXIETY, AVOID, ITEMS, REVERSED


@pytest.fixture(scope="module")
def bank(synthetic):
    cuts = synthetic["med_a"], synthetic["med_v"]
    return irt.ItemBank(irt.fit(synthetic["recoded"], cuts))


def test_fitted_category_distributions_and_full_score_recovery(synthetic, bank):
    assert np.all(bank.prob >= 0)
    assert np.allclose(bank.prob.sum(axis=2), 1)
    assert np.all(np.diff(bank.mean, axis=1) >= -1e-12)
    test = irt.AdaptiveTest(bank)
    for item, value in zip(ITEMS, synthetic["raw"][0]):
        test.answer(item, int(value))
    result = test.result()
    assert result["anxiety"][0] == pytest.approx(synthetic["anx"][0])
    assert result["avoidance"][0] == pytest.approx(synthetic["avo"][0])
    assert result["anxiety"][1] == pytest.approx(0, abs=1e-7)
    assert result["certainty"] == 1
    assert result["proba"].sum() == pytest.approx(1)


def test_cat_engines_respect_the_validated_item_overlap(synthetic, bank):
    available = {"Q1", "Q2", "Q3", "Q4"}
    c = cat.fit_params(synthetic["recoded"].values, *bank.cuts)
    for test in (irt.AdaptiveTest(bank, available_items=available),
                 cat.AdaptiveTest(c, available_items=available)):
        while not test.done:
            item = test.next_item()
            assert item in available and item not in test.asked
            test.answer(item, 3)
        assert set(test.asked) == available


def test_ecr_s_mapping_has_six_items_per_scale_and_published_reverse_keys():
    assert len(set(ECR_S) & set(ANXIETY)) == 6
    assert len(set(ECR_S) & set(AVOID)) == 6
    assert set(ECR_S) & REVERSED == {"Q22", "Q27", "Q33", "Q35"}


def test_external_input_preserves_seven_point_responses_and_filters_invalid(tmp_path, synthetic):
    valid = synthetic["recoded"].iloc[:2].copy()
    valid.loc[valid.index[0], "Q1"] = 7
    valid.loc[valid.index[1], "Q2"] = 8
    path = tmp_path / "sample.csv"
    valid.to_csv(path, index=False)
    loaded, excluded = read_responses(path, 7)
    assert excluded == 1
    assert loaded.iloc[0]["Q1"] == 7
