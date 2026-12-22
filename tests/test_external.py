import numpy as np
import pandas as pd
import pytest

import validate_external as ext


def test_missing_files_are_named_and_nothing_is_written(tmp_path):
    output = tmp_path / "report.json"
    with pytest.raises(SystemExit, match="shiota.sav"):
        ext.main(["--data", str(tmp_path), "--output", str(output)])
    assert not output.exists()


def test_shiota_scoring_reverses_the_published_items():
    frame = pd.DataFrame([{**{name: 7 for name in ext.SHIOTA_ITEMS},
                           **{f"dass{i}_w1": 4 for i in range(1, 22)},
                           **{f"lone{i}_w1": 4 for i in range(1, 21)}}])
    scored = ext.score_shiota(frame)
    # Anxiety has one reversed item of six (7 becomes 1). Avoidance has three.
    assert scored.anxiety[0] == pytest.approx((5 * 7 + 1) / 6)
    assert scored.avoidance[0] == pytest.approx((3 * 7 + 3 * 1) / 6)
    assert scored.distress[0] == 4
    assert scored.loneliness[0] == pytest.approx((11 * 4 + 9 * 1) / 20)


def test_missing_answers_stay_missing():
    frame = pd.DataFrame([{**{name: 7. for name in ext.SHIOTA_ITEMS},
                           **{f"dass{i}_w1": 4. for i in range(1, 22)},
                           **{f"lone{i}_w1": 4. for i in range(1, 21)}}])
    frame.loc[0, [ext.SHIOTA_ITEMS[6], "dass3_w1"]] = np.nan
    scored = ext.score_shiota(frame)
    assert np.isnan(scored.avoidance[0]) and np.isnan(scored.distress[0])
    assert not np.isnan(scored.anxiety[0])


def test_bath_scores_come_from_the_ecr_rs_answers_not_the_archived_totals():
    secure = [7, 7, 7, 7, 1, 1, 1, 1, 1]
    disorganised_low = [7, 7, 7, 7, 1, 1, 1, 1, 1]  # items 1-4 are stored already reversed
    frame = pd.DataFrame([{**{f"Q10_{i + 1}": v for i, v in enumerate(secure)},
                           **{f"Q41_{i + 1}": v for i, v in enumerate(disorganised_low)},
                           "Avoidance ": 30, "Anxiety": 3, "Total Agression": 58}])
    scored = ext.score_bath(frame)
    assert (scored.anxiety[0], scored.avoidance[0], scored.disorganised[0]) == (1, 1, 1)
    assert scored.aggression[0] == 2


def test_explained_variance_prefers_scores_when_the_truth_is_linear():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(400, 2))
    y = x.sum(axis=1) + rng.normal(size=400)
    r2 = ext.cross_validated_r2(x, y, repeats=5)
    assert 0.55 < r2["scores"] < 0.75
    assert r2["styles"] < r2["scores"]


def test_explained_variance_is_near_zero_for_noise():
    rng = np.random.default_rng(1)
    r2 = ext.cross_validated_r2(rng.normal(size=(400, 2)), rng.normal(size=400), repeats=5)
    assert max(r2.values()) < 0.03
