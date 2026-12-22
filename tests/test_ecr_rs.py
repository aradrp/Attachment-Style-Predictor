import pytest

import ecr_rs


def test_scoring_follows_the_published_key():
    secure = dict(zip(ecr_rs.ITEMS, (5, 5, 5, 5, 1, 1, 1, 1, 1)))
    insecure = dict(zip(ecr_rs.ITEMS, (1, 1, 1, 1, 5, 5, 5, 5, 5)))
    mixed = dict(zip(ecr_rs.ITEMS, (4, 5, 3, 2, 2, 1, 5, 4, 3)))
    assert ecr_rs.score(secure) == (1, 1)
    assert ecr_rs.score(insecure) == (5, 5)
    # Avoidance: (2 + 1 + 3 + 4 + 2 + 1) / 6. Anxiety: (5 + 4 + 3) / 3.
    assert ecr_rs.score(mixed) == pytest.approx((4, 13 / 6))


def test_seven_point_scoring_for_external_data():
    answers = dict(zip(ecr_rs.ITEMS, (7, 7, 7, 7, 1, 1, 1, 1, 1)))
    assert ecr_rs.score(answers, categories=7) == (1, 1)


def test_incomplete_answers_are_rejected():
    with pytest.raises(ValueError, match="RS9"):
        ecr_rs.score({item: 3 for item in ecr_rs.ITEMS[:-1]})
    with pytest.raises(ValueError, match="RS1"):
        ecr_rs.score({**{item: 3 for item in ecr_rs.ITEMS}, "RS1": None})


@pytest.mark.parametrize("language", ["en", "fa"])
def test_question_banks_are_complete(language):
    bank = ecr_rs.load_bank(language)
    assert tuple(bank["items"]) == ecr_rs.ITEMS
    assert tuple(bank["targets"]) == ecr_rs.TARGETS
    assert all(target["name"] and target["intro"] for target in bank["targets"].values())
    assert len(set(bank["items"].values())) == 9
